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
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class ModelModeExecutionTest {
    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void batchNormModesUseCheckedStatisticsAndAnalyticGradients(PrecisionPolicy policy) {
        Model model = Model.builder().input(policy.parameterType(), 3, 2)
                .precision(policy).batchNorm(-1, .25, 1).build();
        Tensor input = Tensor.input(model.inputDescriptor());
        ForwardResult training = Autocast.to(policy.computeType() == DataType.FLOAT16 ? DataType.BFLOAT16 : DataType.FLOAT16)
                .call(() -> model.forward(input, ForwardMode.TRAINING));
        ForwardResult inference = model.forward(input, ForwardMode.INFERENCE);
        Tensor upstream = Tensor.input(training.output().descriptor());
        Tensor scale = model.stateInputs().get("layers/0/scale");
        Tensor bias = model.stateInputs().get("layers/0/bias");
        var trainGraph = capture(model, List.of(input, upstream), training,
                CaptureRequest.withGradients(training.outputs(), training.output().mul(upstream).sum(), List.of(input, scale, bias)));
        var inferGraph = capture(model, List.of(input), inference, CaptureRequest.forward(inference.outputs()));
        StateSnapshot initial = model.initialState();
        double[] x = {-2, 1, 0, 3, 2, 5};
        double[] dy = {1, -2, 3, .5, -1, 4};
        double inverse = 1 / Math.sqrt(8.0 / 3 + 1);
        double[] expectedOutput = new double[6];
        double[] expectedDx = new double[6];
        double[] expectedOldInference = new double[6];
        double[] expectedNewInference = new double[6];
        double[] sums = {3, 2.5};
        double[] centeredSums = {-4, 12};
        for (int index = 0; index < x.length; index++) {
            int channel = index % 2;
            double centered = x[index] - (channel == 0 ? 0 : 3);
            expectedOutput[index] = centered * inverse;
            expectedDx[index] = inverse * (dy[index] - sums[channel] / 3
                    - centered * inverse * inverse * centeredSums[channel] / 3);
            expectedOldInference[index] = x[index] / Math.sqrt(2);
            expectedNewInference[index] = (x[index] - (channel == 0 ? 0 : .75)) / Math.sqrt(2.75);
        }
        double tolerance = tolerance(policy);
        try (var runtime = XlaBackend.open();
             var train = runtime.compile(StableHloLowering.lower(trainGraph));
             var infer = runtime.compile(StableHloLowering.lower(inferGraph));
             var state = runtime.uploadState(initial);
             var data = runtime.upload(input.descriptor(), values(input.descriptor().dataType(), x));
             var cotangent = runtime.upload(upstream.descriptor(), values(upstream.descriptor().dataType(), dy));
             var result = train.execute(state, List.of(data, cotangent))) {
            assertArrayEquals(expectedOutput, numbers(result.outputs().getFirst()), tolerance, policy.name());
            assertArrayEquals(expectedDx, numbers(result.gradient(0, 0)), tolerance, policy.name());
            assertArrayEquals(new double[]{-4 * inverse, 12 * inverse}, numbers(result.gradient(0, 1)), tolerance, policy.name());
            assertArrayEquals(sums, numbers(result.gradient(0, 2)), tolerance, policy.name());
            StateSnapshot updated = result.nextState().snapshot();
            assertArrayEquals(new double[]{0, .75}, numbers(updated, "layers/0/runningMean"), tolerance);
            assertArrayEquals(new double[]{1.75, 1.75}, numbers(updated, "layers/0/runningVariance"), tolerance);
            assertSnapshot(initial, state.snapshot());
            try (var oldPrediction = infer.execute(state, List.of(data));
                 var newPrediction = infer.execute(result.nextState(), List.of(data))) {
                assertArrayEquals(expectedOldInference, numbers(oldPrediction.outputs().getFirst()), tolerance);
                assertArrayEquals(expectedNewInference, numbers(newPrediction.outputs().getFirst()), tolerance);
                assertSnapshot(updated, newPrediction.nextState().snapshot());
            }
            assertSnapshot(updated, result.nextState().snapshot());
        }
        assertSnapshot(initial, model.initialState());
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void dropoutModesPreserveDeterministicMaskGradientsAndIndependentStreams(PrecisionPolicy policy) {
        Model model = Model.builder().input(policy.parameterType(), 2, 4).precision(policy)
                .seed(17).dropout(.5).dropout(0).build().then(Tensor::neg);
        Tensor input = Tensor.input(model.inputDescriptor());
        ForwardResult training = model.forward(input, ForwardMode.TRAINING);
        ForwardResult inference = model.forward(input, ForwardMode.INFERENCE);
        var trainGraph = capture(model, List.of(input), training,
                CaptureRequest.withGradients(training.outputs(), training.output().sum(), List.of(input)));
        var inferGraph = capture(model, List.of(input), inference, CaptureRequest.forward(inference.outputs()));
        StateSnapshot initial = model.initialState();
        double[] x = {1, 2, 3, 4, 5, 6, 7, 8};
        // Fixed SplitMix64 key=17, counters=0..7, p=.5, followed by p=0 and a pure negation.
        double[] expectedGradient = {-2, 0, 0, 0, 0, 0, 0, -2};
        double[] expectedOutput = {-2, 0, 0, 0, 0, 0, 0, -16};
        double[] expectedInference = {-1, -2, -3, -4, -5, -6, -7, -8};
        try (var runtime = XlaBackend.open();
             var train = runtime.compile(StableHloLowering.lower(trainGraph));
             var infer = runtime.compile(StableHloLowering.lower(inferGraph));
             var state = runtime.uploadState(initial);
             var data = runtime.upload(input.descriptor(), values(input.descriptor().dataType(), x));
             var result = train.execute(state, List.of(data))) {
            assertArrayEquals(expectedOutput, numbers(result.outputs().getFirst()), 0);
            assertArrayEquals(expectedGradient, numbers(result.gradient(0, 0)), 0);
            StateSnapshot updated = result.nextState().snapshot();
            assertArrayEquals(new long[]{17, 8}, longs(updated, "layers/0/rng"));
            assertArrayEquals(new long[]{17 + 0x9E3779B97F4A7C15L, 8}, longs(updated, "layers/1/rng"));
            assertSnapshot(initial, state.snapshot());
            try (var prediction = infer.execute(result.nextState(), List.of(data))) {
                assertArrayEquals(expectedInference, numbers(prediction.outputs().getFirst()), 0);
                assertSnapshot(updated, prediction.nextState().snapshot());
            }
            assertSnapshot(updated, result.nextState().snapshot());
        }
        assertSnapshot(initial, model.initialState());
    }

    private static StatefulGraph capture(Model model, List<Tensor> inputs, ForwardResult forward, CaptureRequest request) {
        var declared = new ArrayList<>(inputs);
        for (var entry : model.schema().entries()) declared.add(model.stateInputs().get(entry.name()));
        return StateCapture.capture(request.withInputs(declared), model.schema(), model.stateInputs(), forward.updates());
    }

    private static double tolerance(PrecisionPolicy policy) {
        return switch (policy) {
            case FLOAT64 -> 1e-12;
            case FLOAT16 -> .015;
            case BFLOAT16 -> .1;
            default -> 1e-5;
        };
    }

    private static byte[] values(DataType type, double... values) {
        int width = switch (type) {
            case FLOAT64 -> 8;
            case FLOAT32 -> 4;
            case FLOAT16, BFLOAT16 -> 2;
            default -> throw new IllegalArgumentException("Unexpected floating dtype: " + type);
        };
        var bytes = ByteBuffer.allocate(Math.multiplyExact(values.length, width)).order(ByteOrder.nativeOrder());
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

    private static double[] numbers(StateSnapshot snapshot, String name) {
        return numbers(snapshot.schema().entry(name).descriptor().dataType(), snapshot.data(name).toArray(JAVA_BYTE));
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

    private static long[] longs(StateSnapshot snapshot, String name) {
        var bytes = ByteBuffer.wrap(snapshot.data(name).toArray(JAVA_BYTE)).order(ByteOrder.nativeOrder());
        return new long[]{bytes.getLong(), bytes.getLong()};
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE), actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
        }
    }
}
