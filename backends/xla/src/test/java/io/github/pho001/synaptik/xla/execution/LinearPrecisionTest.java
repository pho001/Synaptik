package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.Linear;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.*;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class LinearPrecisionTest {
    @TempDir Path directory;

    @Test
    void affineOrientationOutputsAndGradientsMatchIndependentArithmeticInEveryPolicy() {
        for (var policy : PrecisionPolicy.values()) {
            var layer = new Linear("affine", 3, 2, true, policy);
            Tensor input = Tensor.input(policy.parameterType(), Shape.of(2, 3));
            Tensor output = layer.forward(input);
            Tensor loss = output.cast(lossType(policy)).sum();
            var declared = new ArrayList<Tensor>();
            declared.add(input);
            for (var entry : layer.schema().entries()) declared.add(layer.stateInputs().get(entry.name()));
            var captured = StateCapture.capture(CaptureRequest.withGradients(List.of(output), loss,
                    List.of(layer.weight(), layer.bias().orElseThrow())).withInputs(declared),
                    layer.schema(), layer.stateInputs(), Map.of());
            var initial = StateSnapshot.of(layer.schema(), Map.of(
                    "affine/weight", pack(policy.parameterType(), .5, -1, 2, 1, .25, -.5),
                    "affine/bias", pack(policy.parameterType(), .125, -.25)));
            try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(captured));
                 var state = runtime.uploadState(initial);
                 var data = runtime.upload(input.descriptor(), pack(policy.parameterType(), 1, 2, 3, -2, 0, .5));
                 var result = function.execute(state, List.of(data))) {
                assertEquals(policy.computeType(), result.outputs().getFirst().descriptor().dataType());
                assertArrayEquals(new double[]{4.625, -.25, .125, -2.5}, unpack(result.outputs().getFirst()), 0, policy.name());
                assertArrayEquals(new double[]{-1, 2, 3.5, -1, 2, 3.5}, unpack(result.gradient(0, 0)), 0, policy.name());
                assertArrayEquals(new double[]{2, 2}, unpack(result.gradient(0, 1)), 0, policy.name());
                assertEquals(policy.parameterType(), result.gradient(0, 0).descriptor().dataType());
            }
        }
    }

    @Test
    void fullFloat64ProjectionRetainsBitsThatFloat32CannotRepresent() {
        var layer = new Linear("precise", 1, 1, false, PrecisionPolicy.FLOAT64);
        Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(1, 1));
        Tensor output = layer.forward(input);
        double precise = 1 + 0x1.0p-40;
        var capture = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of(input, layer.weight())),
                layer.schema(), layer.stateInputs(), Map.of());
        try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(capture));
             var state = runtime.uploadState(StateSnapshot.of(layer.schema(), Map.of("precise/weight", pack(DataType.FLOAT64, precise))));
             var data = runtime.upload(input.descriptor(), pack(DataType.FLOAT64, 1));
             var result = function.execute(state, List.of(data))) {
            assertArrayEquals(pack(DataType.FLOAT64, precise), result.outputs().getFirst().toHost());
            assertNotEquals((double) (float) precise, unpack(result.outputs().getFirst())[0]);
        }
    }

    @Test
    void linearRegressionConvergesAndResumesExactlyInEveryPolicy() throws Exception {
        for (var policy : PrecisionPolicy.values()) {
            Problem problem = regression(policy);
            var events = new ArrayList<TraceEvent>();
            var trace = TraceContext.of(events::add);
            var module = StableHloLowering.lower(problem.step().graph(), trace);
            Run baseline;
            try (var runtime = XlaBackend.open(trace); var function = runtime.compile(module);
                 var data = runtime.upload(problem.input().descriptor(), pack(policy.parameterType(), -2, -1, 0, 1, 2));
                 var targets = runtime.upload(problem.target().descriptor(), pack(lossType(policy), -3, -1, 1, 3, 5))) {
                baseline = train(runtime, function, problem.initial(), List.of(data, targets), 96, 31, events);
                assertEquals(1, count(events, TracePhase.COMPILE));
            }
            double loss = unpack(lossType(policy), baseline.loss())[0];
            double tolerance = switch (policy.computeType()) {
                case BFLOAT16 -> .04;
                case FLOAT16 -> .004;
                default -> 1e-5;
            };
            assertTrue(Double.isFinite(loss) && loss < tolerance * tolerance, policy + " loss=" + loss);
            assertEquals(2, number(baseline.finalState(), "reg/weight"), tolerance, policy.name());
            assertEquals(1, number(baseline.finalState(), "reg/bias"), tolerance, policy.name());
            assertEquals(96, baseline.finalState().data("optimizer/sgd/step").get(java.lang.foreign.ValueLayout.JAVA_LONG_UNALIGNED, 0));
            Path file = directory.resolve(policy.name() + ".state");
            Checkpoint.save(file, baseline.checkpoint());
            Problem rebuilt = regression(policy);
            try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(rebuilt.step().graph()));
                 var data = runtime.upload(rebuilt.input().descriptor(), pack(policy.parameterType(), -2, -1, 0, 1, 2));
                 var targets = runtime.upload(rebuilt.target().descriptor(), pack(lossType(policy), -3, -1, 1, 3, 5))) {
                Run resumed = train(runtime, function, Checkpoint.load(file, rebuilt.step().schema()), List.of(data, targets), 65, 0, null);
                assertSnapshot(baseline.finalState(), resumed.finalState());
                assertArrayEquals(baseline.loss(), resumed.loss(), policy.name());
            }
        }
    }

    private static DataType lossType(PrecisionPolicy policy) {
        return policy.parameterType();
    }

    private static Problem regression(PrecisionPolicy policy) {
        var layer = new Linear("reg", 1, 1, true, policy);
        Tensor input = Tensor.input(policy.parameterType(), Shape.of(5, 1));
        Tensor target = Tensor.input(lossType(policy), Shape.of(5, 1));
        Tensor error = layer.forward(input).cast(lossType(policy)).sub(target);
        ScalarValue reciprocal = switch (lossType(policy)) {
            case FLOAT64 -> ScalarValue.float64(.2);
            case FLOAT32 -> ScalarValue.float32(.2f);
            case FLOAT16 -> ScalarValue.float16(.2f);
            case BFLOAT16 -> ScalarValue.bfloat16(.2f);
            default -> throw new IllegalArgumentException("Unsupported loss dtype");
        };
        var request = new TrainingRequest(error.mul(error).sum().mul(reciprocal), List.of(input, target), layer.schema(),
                layer.stateInputs(), layer.parameters());
        if (policy == PrecisionPolicy.MIXED_FLOAT16) {
            request = request.withLossScaling(new LossScaling(128, 7, 2, .5f, 1, 128));
        }
        var step = TrainingStep.capture(request, new Sgd(.125, .5, 0));
        var initial = step.initialState(StateSnapshot.of(layer.schema(), Map.of(
                "reg/weight", pack(policy.parameterType(), 0), "reg/bias", pack(policy.parameterType(), 0))));
        return new Problem(step, input, target, initial);
    }

    private static Run train(DeviceRuntime runtime, StatefulFunction function, StateSnapshot initial,
                             List<DeviceBuffer> data, int iterations, int checkpointAt, List<TraceEvent> events) {
        DeviceState current = runtime.uploadState(initial);
        DeviceBuffer lastLoss = null;
        StateSnapshot checkpoint = null;
        try {
            for (int i = 0; i < iterations; i++) {
                long readbacks = events == null ? 0 : count(events, TracePhase.DEVICE_TO_HOST);
                try (var result = function.execute(current, data)) {
                    if (i == iterations - 1) lastLoss = result.outputs().getFirst().retain();
                    DeviceState next = result.takeState();
                    current.close();
                    current = next;
                }
                if (events != null) assertEquals(readbacks, count(events, TracePhase.DEVICE_TO_HOST), "No numerical readback during device-only steps");
                if (i + 1 == checkpointAt) checkpoint = current.snapshot();
            }
            return new Run(checkpoint, current.snapshot(), lastLoss.toHost());
        } finally {
            if (lastLoss != null) lastLoss.close();
            current.close();
        }
    }

    private static long count(List<TraceEvent> events, TracePhase phase) {
        return events.stream().filter(event -> event.phase() == phase).count();
    }
    private static double number(StateSnapshot state, String name) {
        var entry = state.schema().entry(name);
        return unpack(entry.descriptor().dataType(), state.data(name).toArray(JAVA_BYTE))[0];
    }
    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(expected.data(entry.name()).toArray(JAVA_BYTE), actual.data(entry.name()).toArray(JAVA_BYTE), entry.name());
    }
    private static double[] unpack(DeviceBuffer buffer) { return unpack(buffer.descriptor().dataType(), buffer.toHost()); }
    private static double[] unpack(DataType type, byte[] values) {
        var bytes = ByteBuffer.wrap(values).order(ByteOrder.nativeOrder());
        var result = new double[values.length / (type.bitWidth() / 8)];
        for (int i = 0; i < result.length; i++) result[i] = switch (type) {
            case FLOAT64 -> bytes.getDouble();
            case FLOAT32 -> bytes.getFloat();
            case FLOAT16 -> Float.float16ToFloat(bytes.getShort());
            case BFLOAT16 -> Float.intBitsToFloat(Short.toUnsignedInt(bytes.getShort()) << 16);
            default -> throw new IllegalArgumentException("Unsupported test dtype " + type);
        };
        return result;
    }
    private static byte[] pack(DataType type, double... values) {
        var bytes = ByteBuffer.allocate(values.length * (type.bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (double value : values) {
            switch (type) {
                case FLOAT64 -> bytes.putDouble(value);
                case FLOAT32 -> bytes.putFloat((float) value);
                case FLOAT16 -> bytes.putShort(Float.floatToFloat16((float) value));
                case BFLOAT16 -> bytes.putShort(BFloat16Bits.fromFloat((float) value));
                default -> throw new IllegalArgumentException("Unsupported test dtype " + type);
            }
        }
        return bytes.array();
    }
    private record Problem(TrainingStep step, Tensor input, Tensor target, StateSnapshot initial) {}
    private record Run(StateSnapshot checkpoint, StateSnapshot finalState, byte[] loss) {}
}
