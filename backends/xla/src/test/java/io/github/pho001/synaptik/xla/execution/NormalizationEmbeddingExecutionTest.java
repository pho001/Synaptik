package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class NormalizationEmbeddingExecutionTest {
    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void layerNormUsesTheWholeTrailingDomainAndAnalyticAffineGradients(PrecisionPolicy policy) {
        normalization(policy, false);
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void rmsNormUsesUncenteredMomentsAndAnalyticScaleGradients(PrecisionPolicy policy) {
        normalization(policy, true);
    }

    private static void normalization(PrecisionPolicy policy, boolean rms) {
        var builder = Model.builder().input(policy.parameterType(), 2, 2, 2, 3).precision(policy);
        Model model = (rms ? builder.rmsNorm(Shape.of(2, 3), 1) : builder.layerNorm(Shape.of(2, 3), 1)).build();
        Tensor input = Tensor.input(model.inputDescriptor());
        // An enclosing, conflicting autocast scope must not turn mixed sensitive operations low.
        ForwardResult training = Autocast.to(policy.computeType() == DataType.FLOAT16 ? DataType.BFLOAT16 : DataType.FLOAT16)
                .call(() -> model.forward(input, ForwardMode.TRAINING));
        ForwardResult inference = model.forward(input, ForwardMode.INFERENCE);
        Tensor upstream = Tensor.input(training.output().descriptor());
        Tensor scale = model.stateInputs().get("layers/0/scale");
        var targets = new ArrayList<>(List.of(input, scale));
        if (!rms) targets.add(model.stateInputs().get("layers/0/bias"));
        var graph = capture(model, List.of(input, upstream), training,
                CaptureRequest.withGradients(List.of(training.output(), inference.output()),
                        training.output().mul(upstream).sum(), targets));
        DataType type = policy.parameterType();
        byte[] scaleBytes = values(type, .5, -1, 1.5, 2, -.75, .25);
        byte[] biasBytes = values(type, .125, -.5, .75, -.25, .375, -1);
        StateSnapshot initial = model.initialState(rms ? Map.of("layers/0/scale", scaleBytes)
                : Map.of("layers/0/scale", scaleBytes, "layers/0/bias", biasBytes));
        byte[] inputBytes = values(type,
                -.8751, .2503, 1.1257, 2.0003, -1.7507, .5001,
                3.1251, 1.0003, 2.7507, -.5003, 4.2507, 1.5001,
                -3.0001, -.2503, -1.5007, .7503, -2.2507, -4.0001,
                .1251, 2.2503, -.7507, 1.5003, 3.7507, -1.2501);
        byte[] upstreamBytes = values(type,
                1, -2, .5, 3, -.75, .25,
                -.5, 1.25, 2, -1, .75, -2.5,
                2.25, .5, -1.5, .25, -3, 1,
                -.25, 2.5, -.75, 1.5, .5, -1.25);
        // Host arithmetic uses only the uploaded numbers, not Tensor expressions or autodiff.
        NormOracle expected = normOracle(rms, numbers(type, inputBytes), numbers(type, upstreamBytes),
                numbers(type, scaleBytes), numbers(type, biasBytes));
        try (var runtime = XlaBackend.open();
             var function = runtime.compile(StableHloLowering.lower(graph));
             var state = runtime.uploadState(initial);
             var data = runtime.upload(input.descriptor(), inputBytes);
             var cotangent = runtime.upload(upstream.descriptor(), upstreamBytes);
             var result = function.execute(state, List.of(data, cotangent))) {
            for (var output : result.outputs()) {
                assertEquals(type, output.descriptor().dataType(), policy.name());
                assertClose(expected.output(), numbers(output), policy, "forward");
            }
            assertEquals(type, result.gradient(0, 0).descriptor().dataType(), policy.name());
            assertEquals(type, result.gradient(0, 1).descriptor().dataType(), policy.name());
            assertClose(expected.inputGradient(), numbers(result.gradient(0, 0)), policy, "input gradient");
            assertClose(expected.scaleGradient(), numbers(result.gradient(0, 1)), policy, "scale gradient");
            if (!rms) assertClose(expected.biasGradient(), numbers(result.gradient(0, 2)), policy, "bias gradient");
            assertSnapshot(initial, state.snapshot());
            assertSnapshot(initial, result.nextState().snapshot());
            assertArrayEquals(inputBytes, data.toHost());
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void embeddingAccumulatesUnequalRepeatedIdGradientsAndRejectsBoundsWithoutPoisoningState(PrecisionPolicy policy) {
        DataType indexType = switch (policy) {
            case FLOAT32, FLOAT16, MIXED_FLOAT16 -> DataType.INT32;
            case FLOAT64, BFLOAT16, MIXED_BFLOAT16 -> DataType.INT64;
        };
        var builder = Model.builder().input(indexType, 2, 3);
        // The FLOAT32 case also numerically exercises the default policy for integer input.
        if (policy != PrecisionPolicy.FLOAT32) builder.precision(policy);
        Model model = builder.embedding(5, 3).build();
        Tensor input = Tensor.input(model.inputDescriptor());
        ForwardResult forward = model.forward(input, ForwardMode.TRAINING);
        Tensor upstream = Tensor.input(forward.output().descriptor());
        Tensor weight = model.stateInputs().get("layers/0/weight");
        var graph = capture(model, List.of(input, upstream), forward,
                CaptureRequest.withGradients(forward.outputs(), forward.output().mul(upstream).sum(), List.of(weight)));
        DataType type = policy.parameterType();
        // Non-low-representable entries make an accidental mixed-policy lookup cast observable.
        byte[] tableBytes = values(type,
                .1001, -.2003, .3007, 1.0003, -1.2507, .7501,
                2.1251, -2.5003, .6257, -.8751, 1.7503, -3.1257,
                .0627, -.3753, 4.0007);
        StateSnapshot initial = model.initialState(Map.of("layers/0/weight", tableBytes));
        long[] ids = {3, 1, 3, 0, 1, 3};
        byte[] inputBytes = indices(indexType, ids);
        double[] dy = {1, -.5, 2, .25, 3, -1, -2, 1.5, .75, .5, -1.25, 2.5, 4, -.75, .25, .125, 2.25, -3};
        byte[] upstreamBytes = values(type, dy);
        double[] table = numbers(type, tableBytes);
        double[] expectedOutput = new double[18];
        double[] expectedGradient = new double[15];
        for (int position = 0; position < ids.length; position++) {
            for (int feature = 0; feature < 3; feature++) {
                int outputIndex = 3 * position + feature;
                int weightIndex = 3 * (int) ids[position] + feature;
                expectedOutput[outputIndex] = table[weightIndex];
                expectedGradient[weightIndex] += dy[outputIndex];
            }
        }
        try (var runtime = XlaBackend.open();
             var function = runtime.compile(StableHloLowering.lower(graph));
             var state = runtime.uploadState(initial);
             var data = runtime.upload(input.descriptor(), inputBytes);
             var cotangent = runtime.upload(upstream.descriptor(), upstreamBytes)) {
            // For INT64, the huge index would become a *valid* row if truncated to INT32.
            long huge = indexType == DataType.INT64 ? (1L << 32) + 1 : Integer.MAX_VALUE;
            for (long invalid : new long[]{-1, 5, huge}) {
                byte[] invalidBytes = indices(indexType, 3, 1, 3, 0, invalid, 3);
                try (var bad = runtime.upload(input.descriptor(), invalidBytes)) {
                    assertThrows(IllegalArgumentException.class, () -> {
                        try (var rejected = function.execute(state, List.of(bad, cotangent))) {
                            fail("Invalid embedding index was published: " + invalid);
                        }
                    }, policy.name());
                    assertArrayEquals(invalidBytes, bad.toHost());
                }
                assertSnapshot(initial, state.snapshot());
                try (var result = function.execute(state, List.of(data, cotangent))) {
                    assertEquals(type, result.outputs().getFirst().descriptor().dataType(), policy.name());
                    assertEquals(type, result.gradient(0, 0).descriptor().dataType(), policy.name());
                    assertArrayEquals(expectedOutput, numbers(result.outputs().getFirst()), 0, policy.name());
                    // Includes exact zero gradients for both untouched rows (2 and 4).
                    assertArrayEquals(expectedGradient, numbers(result.gradient(0, 0)), 0, policy.name());
                    assertSnapshot(initial, result.nextState().snapshot());
                }
                assertSnapshot(initial, state.snapshot());
                assertArrayEquals(inputBytes, data.toHost());
                assertArrayEquals(upstreamBytes, cotangent.toHost());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void integerModelBoundaryPreservesExtremeInt64ValuesInEveryPrecisionPolicy(PrecisionPolicy policy) {
        Model model = Model.builder().input(DataType.INT64, 6).precision(policy).then(value -> value).build();
        Tensor input = Tensor.input(model.inputDescriptor());
        ForwardResult forward = Autocast.to(DataType.BFLOAT16)
                .call(() -> model.forward(input, ForwardMode.INFERENCE));
        var graph = capture(model, List.of(input), forward, CaptureRequest.forward(forward.outputs()));
        long[] expected = {Long.MIN_VALUE, Long.MAX_VALUE, (1L << 53) + 1, -(1L << 53) - 3,
                (1L << 24) + 1, -(1L << 24) - 1};
        byte[] bytes = indices(DataType.INT64, expected);
        try (var runtime = XlaBackend.open();
             var function = runtime.compile(StableHloLowering.lower(graph));
             var state = runtime.uploadState(model.initialState());
             var data = runtime.upload(input.descriptor(), bytes);
             var result = function.execute(state, List.of(data))) {
            var output = result.outputs().getFirst();
            assertEquals(DataType.INT64, output.descriptor().dataType(), policy.name());
            var actual = ByteBuffer.wrap(output.toHost()).order(ByteOrder.nativeOrder()).asLongBuffer();
            long[] numbers = new long[actual.remaining()];
            actual.get(numbers);
            assertArrayEquals(expected, numbers, policy.name());
            assertArrayEquals(bytes, data.toHost());
        }
    }

    private static NormOracle normOracle(boolean rms, double[] x, double[] dy, double[] scale, double[] bias) {
        double[] output = new double[x.length];
        double[] dx = new double[x.length];
        double[] dScale = new double[6];
        double[] dBias = new double[6];
        // Four independent six-element domains, each spanning the last two axes [2, 3].
        for (int start = 0; start < x.length; start += 6) {
            double mean = 0;
            if (!rms) {
                for (int feature = 0; feature < 6; feature++) mean += x[start + feature] / 6;
            }
            double moment = 0;
            for (int feature = 0; feature < 6; feature++) {
                double centered = x[start + feature] - mean;
                moment += centered * centered / 6;
            }
            double inverse = 1 / Math.sqrt(moment + 1);
            double sumG = 0;
            double sumGCentered = 0;
            for (int feature = 0; feature < 6; feature++) {
                int index = start + feature;
                double centered = x[index] - mean;
                double normalized = centered * inverse;
                double g = dy[index] * scale[feature];
                output[index] = normalized * scale[feature] + (rms ? 0 : bias[feature]);
                sumG += g;
                sumGCentered += g * centered;
                dScale[feature] += dy[index] * normalized;
                dBias[feature] += dy[index];
            }
            for (int feature = 0; feature < 6; feature++) {
                int index = start + feature;
                dx[index] = inverse * (dy[index] * scale[feature] - (rms ? 0 : sumG / 6)
                        - (x[index] - mean) * inverse * inverse * sumGCentered / 6);
            }
        }
        return new NormOracle(output, dx, dScale, dBias);
    }

    private static StatefulGraph capture(Model model, List<Tensor> inputs, ForwardResult forward, CaptureRequest request) {
        var declared = new ArrayList<>(inputs);
        for (var entry : model.schema().entries()) declared.add(model.stateInputs().get(entry.name()));
        return StateCapture.capture(request.withInputs(declared), model.schema(), model.stateInputs(), forward.updates());
    }

    private static void assertClose(double[] expected, double[] actual, PrecisionPolicy policy, String quantity) {
        assertEquals(expected.length, actual.length);
        double tolerance = switch (policy) {
            case FLOAT64 -> 2e-12;
            case FLOAT16 -> .005;
            case BFLOAT16 -> .04;
            default -> 3e-6;
        };
        for (int index = 0; index < expected.length; index++) {
            assertEquals(expected[index], actual[index], tolerance * (1 + Math.abs(expected[index])),
                    policy + " " + quantity + "[" + index + "]");
        }
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE), actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
        }
    }

    private static byte[] indices(DataType type, long... values) {
        var bytes = ByteBuffer.allocate(values.length * (type == DataType.INT64 ? 8 : 4)).order(ByteOrder.nativeOrder());
        for (long value : values) {
            if (type == DataType.INT64) bytes.putLong(value);
            else bytes.putInt(Math.toIntExact(value));
        }
        return bytes.array();
    }

    private static byte[] values(DataType type, double... values) {
        int width = switch (type) {
            case FLOAT64 -> 8;
            case FLOAT32 -> 4;
            case FLOAT16, BFLOAT16 -> 2;
            default -> throw new IllegalArgumentException("Unexpected floating dtype: " + type);
        };
        var bytes = ByteBuffer.allocate(values.length * width).order(ByteOrder.nativeOrder());
        for (double value : values) {
            switch (type) {
                case FLOAT64 -> bytes.putDouble(value);
                case FLOAT32 -> bytes.putFloat((float) value);
                case FLOAT16 -> bytes.putShort(Float16Bits.fromFloat((float) value));
                case BFLOAT16 -> bytes.putShort(BFloat16Bits.fromFloat((float) value));
                default -> throw new IllegalArgumentException("Unexpected floating dtype: " + type);
            }
        }
        return bytes.array();
    }

    private static double[] numbers(DeviceBuffer buffer) {
        return numbers(buffer.descriptor().dataType(), buffer.toHost());
    }

    private static double[] numbers(DataType type, byte[] bytes) {
        var data = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        int width = switch (type) {
            case FLOAT64 -> 8;
            case FLOAT32 -> 4;
            case FLOAT16, BFLOAT16 -> 2;
            default -> throw new IllegalArgumentException("Unexpected floating dtype: " + type);
        };
        double[] result = new double[bytes.length / width];
        for (int index = 0; index < result.length; index++) {
            result[index] = switch (type) {
                case FLOAT64 -> data.getDouble();
                case FLOAT32 -> data.getFloat();
                case FLOAT16 -> Float16Bits.toFloat(data.getShort());
                case BFLOAT16 -> BFloat16Bits.toFloat(data.getShort());
                default -> throw new IllegalArgumentException("Unexpected floating dtype: " + type);
            };
        }
        return result;
    }

    private record NormOracle(double[] output, double[] inputGradient, double[] scaleGradient, double[] biasGradient) {}
}
