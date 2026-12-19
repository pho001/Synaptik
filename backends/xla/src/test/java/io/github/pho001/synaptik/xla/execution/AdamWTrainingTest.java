package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.Linear;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class AdamWTrainingTest {
    private static final String PARAMETER = "model/weight";
    private static final String FIRST = "optimizer/adamw/first/" + PARAMETER;
    private static final String SECOND = "optimizer/adamw/second/" + PARAMETER;
    private static final String STEP = "optimizer/adamw/step";

    @TempDir Path directory;

    @Test
    void float64VectorsMatchIndependentMomentsBiasCorrectionEpsilonAndDecoupledDecay() {
        var optimizer = new AdamW(.125, .5, .75, .2, .3);
        var problem = linear(DataType.FLOAT64, Shape.of(3), optimizer);
        var oracle = new DoubleOracle(new double[]{.5, -1, 2}, optimizer);
        double[][] gradients = {{2, -.5, .25}, {-1, .25, 2}, {.5, 1, -.5}, {0, -2, 1}, {.25, .5, 0}};
        var initial = initial(problem.step(), doubles(oracle.parameter));
        try (var runtime = XlaBackend.open();
             var function = runtime.compile(StableHloLowering.lower(problem.step().graph()))) {
            DeviceState current = runtime.uploadState(initial);
            try {
                for (double[] gradient : gradients) {
                    oracle.advance(gradient);
                    try (var input = runtime.upload(problem.gradient(), doubles(gradient))) {
                        current = advance(function, current, List.of(input));
                    }
                    var actual = current.snapshot();
                    assertDoubles(oracle.parameter, bytes(actual, PARAMETER));
                    assertDoubles(oracle.first, bytes(actual, FIRST));
                    assertDoubles(oracle.second, bytes(actual, SECOND));
                    assertArrayEquals(longs(oracle.step), bytes(actual, STEP));
                }
            } finally {
                current.close();
            }
        }
    }

    @Test
    void float32VectorsMatchIndependentMomentsBiasCorrectionAndDecay() {
        var optimizer = new AdamW(.073, .81, .93, .037, .19);
        var problem = linear(DataType.FLOAT32, Shape.of(3), optimizer);
        var oracle = new DoubleOracle(new double[]{.7f, -1.3f, 2.1f}, optimizer);
        float[][] gradients = {{2.3f, -.7f, .13f}, {-1.1f, .27f, 2.7f}, {.51f, 1.3f, -.53f},
                {0, -2.1f, 1.7f}, {.23f, .57f, 0}, {-.17f, .31f, -.91f}};
        try (var runtime = XlaBackend.open();
             var function = runtime.compile(StableHloLowering.lower(problem.step().graph()))) {
            DeviceState current = runtime.uploadState(initial(problem.step(), floats(.7f, -1.3f, 2.1f)));
            try {
                for (float[] gradient : gradients) {
                    oracle.advance(new double[]{gradient[0], gradient[1], gradient[2]});
                    try (var input = runtime.upload(problem.gradient(), floats(gradient))) {
                        current = advance(function, current, List.of(input));
                    }
                    var actual = current.snapshot();
                    assertFloats(oracle.parameter, bytes(actual, PARAMETER));
                    assertFloats(oracle.first, bytes(actual, FIRST));
                    assertFloats(oracle.second, bytes(actual, SECOND));
                    assertArrayEquals(longs(oracle.step), bytes(actual, STEP));
                }
            } finally {
                current.close();
            }
        }
    }

    @Test
    void disabledBetasIgnoreNonfiniteHistoryAndDisabledDecayPreservesInfiniteParameters() {
        for (var optimizer : List.of(new AdamW(.5, 0, 0, .25, 0),
                new AdamW(.5, Double.MIN_VALUE, Double.MIN_VALUE, .25, Double.MIN_VALUE))) {
            var problem = linear(DataType.FLOAT32, Shape.of(3), optimizer);
            var initial = initial(problem.step(), floats(Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 1));
            initial = replacing(initial, FIRST, floats(Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY));
            initial = replacing(initial, SECOND, floats(Float.NaN, Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY));
            initial = replacing(initial, STEP, longs(7));
            try (var runtime = XlaBackend.open();
                 var function = runtime.compile(StableHloLowering.lower(problem.step().graph()));
                 var state = runtime.uploadState(initial);
                 var input = runtime.upload(problem.gradient(), floats(2, -2, 0));
                 var result = function.execute(state, List.of(input))) {
                var actual = result.nextState().snapshot();
                assertArrayEquals(floats(2, -2, 0), bytes(actual, FIRST));
                assertArrayEquals(floats(4, 4, 0), bytes(actual, SECOND));
                assertArrayEquals(floats(Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, 1), bytes(actual, PARAMETER));
                assertArrayEquals(longs(8), bytes(actual, STEP));
            }
        }
    }

    @Test
    void secondMomentScalesTheGradientBeforeSquaringToAvoidUnnecessaryOverflow() {
        float gradient = 1e20f;
        float beta2 = Math.nextDown(1.0f);
        float expectedSecond = (gradient * (1.0f - beta2)) * gradient;
        assertTrue(Float.isInfinite(gradient * gradient), "The fixture must overflow if squared first");
        assertTrue(Float.isFinite(expectedSecond));
        var problem = linear(DataType.FLOAT32, Shape.scalar(), new AdamW(.5, 0, beta2, .25, 0));
        try (var runtime = XlaBackend.open();
             var function = runtime.compile(StableHloLowering.lower(problem.step().graph()));
             var state = runtime.uploadState(initial(problem.step(), floats(1)));
             var input = runtime.upload(problem.gradient(), floats(gradient));
             var result = function.execute(state, List.of(input))) {
            var actual = result.nextState().snapshot();
            assertArrayEquals(floats(gradient), bytes(actual, FIRST));
            assertArrayEquals(floats(expectedSecond), bytes(actual, SECOND));
            // Bias-correcting this finite moment overflows normally; the resulting adaptive update is zero.
            assertArrayEquals(floats(1), bytes(actual, PARAMETER));
            assertArrayEquals(longs(1), bytes(actual, STEP));
        }
    }

    @Test
    void int64CounterKeepsAdvancingBeyondFloat32IntegerPrecision() {
        var optimizer = new AdamW(.25, .5, .75, .125, .2);
        var problem = linear(DataType.FLOAT32, Shape.scalar(), optimizer);
        var initial = initial(problem.step(), floats(2));
        initial = replacing(initial, FIRST, floats(.3f));
        initial = replacing(initial, SECOND, floats(.7f));
        initial = replacing(initial, STEP, longs(1L << 24));
        try (var runtime = XlaBackend.open();
             var function = runtime.compile(StableHloLowering.lower(problem.step().graph()));
             var state = runtime.uploadState(initial);
             var input = runtime.upload(problem.gradient(), floats(.75f));
             var first = advance(function, state, List.of(input))) {
            assertArrayEquals(longs((1L << 24) + 1), bytes(first.snapshot(), STEP));
            try (var second = advance(function, first, List.of(input))) {
                assertArrayEquals(longs((1L << 24) + 2), bytes(second.snapshot(), STEP));
                assertTrue(Float.isFinite(nativeBytes(bytes(second.snapshot(), PARAMETER)).getFloat()));
            }
        }
    }

    @Test
    void weightsAndMomentsFollowCanonicalPrecisionAndResumeExactly() throws Exception {
        for (var policy : List.of(PrecisionPolicy.FLOAT16, PrecisionPolicy.BFLOAT16,
                PrecisionPolicy.MIXED_FLOAT16, PrecisionPolicy.MIXED_BFLOAT16)) {
            var layer = new Linear("model", 1, 1, false, policy);
            Tensor input = Tensor.input(policy.computeType(), Shape.of(1, 1));
            var optimizer = new AdamW(.125, .5, .25, .25, 0);
            var step = TrainingStep.capture(new TrainingRequest(layer.forward(input).sum(), List.of(input),
                    layer.schema(), layer.stateInputs(), layer.parameters()), optimizer);
            var module = StableHloLowering.lower(step.graph());
            StateSnapshot checkpoint;
            StateSnapshot expected;
            boolean mixed = policy.parameterType() == DataType.FLOAT32;
            try (var runtime = XlaBackend.open(); var function = runtime.compile(module);
                 var inputBuffer = runtime.upload(input.descriptor(), pack(policy.computeType(), 1))) {
                DeviceState current = runtime.uploadState(initial(step, pack(policy.parameterType(), 1)));
                try {
                    current = advance(function, current, List.of(inputBuffer));
                    checkpoint = current.snapshot();
                    double tolerance = switch (policy.parameterType()) {
                        case BFLOAT16 -> .008;
                        case FLOAT16 -> .002;
                        default -> 1e-6;
                    };
                    assertEquals(.9, number(checkpoint, PARAMETER), tolerance, policy.name());
                    assertEquals(policy.parameterType(), checkpoint.schema().entry(FIRST).descriptor().dataType());
                    assertEquals(policy.parameterType(), checkpoint.schema().entry(SECOND).descriptor().dataType());
                    assertEquals(.5, number(checkpoint, FIRST), 0);
                    assertEquals(.75, number(checkpoint, SECOND), 0);
                    assertArrayEquals(longs(1), bytes(checkpoint, STEP));
                    for (int iteration = 1; iteration < 8; iteration++) {
                        current = advance(function, current, List.of(inputBuffer));
                    }
                    expected = current.snapshot();
                    assertEquals(.2, number(expected, PARAMETER), tolerance, policy.name());
                    assertEquals(1 - Math.pow(.5, 8), number(expected, FIRST), 1e-7);
                    assertEquals(mixed ? 1 - Math.pow(.25, 8) : 1, number(expected, SECOND), 1e-7);
                    assertArrayEquals(longs(8), bytes(expected, STEP));
                } finally {
                    current.close();
                }
            }
            Path file = directory.resolve(policy.name() + "-adamw-precision.state");
            Checkpoint.save(file, checkpoint);
            try (var runtime = XlaBackend.open(); var function = runtime.compile(module);
                 var inputBuffer = runtime.upload(input.descriptor(), pack(policy.computeType(), 1))) {
                DeviceState current = runtime.uploadState(Checkpoint.load(file, step.schema()));
                try {
                    for (int iteration = 1; iteration < 8; iteration++) {
                        current = advance(function, current, List.of(inputBuffer));
                    }
                    assertSnapshot(expected, current.snapshot());
                } finally {
                    current.close();
                }
            }
        }
    }

    @Test
    void regressionConvergesWithDeviceOnlyStepsOneCompilationAndRawIdenticalNewRuntimeResume() throws Exception {
        var problem = regression();
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        var initial = problem.step().initialState(StateSnapshot.of(problem.step().modelSchema(),
                Map.of(PARAMETER, floats(0), "model/bias", floats(0))));
        Run baseline;
        try (var runtime = XlaBackend.open(trace);
             var function = runtime.compile(StableHloLowering.lower(problem.step().graph(), trace));
             var x = runtime.upload(problem.x(), floats(-2, -1, 0, 1, 2));
             var y = runtime.upload(problem.y(), floats(-3, -1, 1, 3, 5))) {
            baseline = train(runtime, function, initial, List.of(x, y), 500, 173, events);
            assertEquals(1, count(events, TracePhase.COMPILE));
            assertEquals(500, count(events, TracePhase.EXECUTE));
        }
        float loss = nativeBytes(baseline.loss()).getFloat();
        assertTrue(Float.isFinite(loss) && loss < 1e-8f, "Final regression loss: " + loss);
        assertEquals(2, nativeBytes(bytes(baseline.state(), PARAMETER)).getFloat(), 1e-4f);
        assertEquals(1, nativeBytes(bytes(baseline.state(), "model/bias")).getFloat(), 1e-4f);
        assertArrayEquals(longs(173), bytes(baseline.checkpoint(), STEP));
        assertArrayEquals(longs(500), bytes(baseline.state(), STEP));
        Path file = directory.resolve("adamw-regression.state");
        Checkpoint.save(file, baseline.checkpoint());
        // Values alone are checkpointed; rebuild using the same explicit optimizer policy.
        var rebuilt = regression();
        var restored = Checkpoint.load(file, rebuilt.step().schema());
        assertSnapshot(baseline.checkpoint(), restored);
        var resumedEvents = new ArrayList<TraceEvent>();
        var resumedTrace = TraceContext.of(resumedEvents::add);
        try (var runtime = XlaBackend.open(resumedTrace);
             var function = runtime.compile(StableHloLowering.lower(rebuilt.step().graph(), resumedTrace));
             var x = runtime.upload(rebuilt.x(), floats(-2, -1, 0, 1, 2));
             var y = runtime.upload(rebuilt.y(), floats(-3, -1, 1, 3, 5))) {
            var resumed = train(runtime, function, restored, List.of(x, y), 500 - 173, 0, resumedEvents);
            assertSnapshot(baseline.state(), resumed.state());
            assertArrayEquals(baseline.loss(), resumed.loss());
            assertEquals(1, count(resumedEvents, TracePhase.COMPILE));
            assertEquals(500 - 173, count(resumedEvents, TracePhase.EXECUTE));
        }
    }

    private static LinearProblem linear(DataType type, Shape shape, AdamW optimizer) {
        Tensor parameter = Tensor.input(type, shape);
        Tensor gradient = Tensor.input(parameter.descriptor());
        var model = new StateSchema(List.of(new StateEntry(PARAMETER, StateRole.PARAMETER, parameter.descriptor())));
        var step = TrainingStep.capture(new TrainingRequest(parameter.mul(gradient).sum(), List.of(gradient), model,
                Map.of(PARAMETER, parameter), List.of(PARAMETER)), optimizer);
        return new LinearProblem(step, gradient.descriptor());
    }

    private static RegressionProblem regression() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(5));
        Tensor y = Tensor.input(x.descriptor());
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor bias = Tensor.input(weight.descriptor());
        Tensor error = x.mul(weight).add(bias).sub(y);
        var model = new StateSchema(List.of(new StateEntry(PARAMETER, StateRole.PARAMETER, weight.descriptor()),
                new StateEntry("model/bias", StateRole.PARAMETER, bias.descriptor())));
        var step = TrainingStep.capture(new TrainingRequest(error.mul(error).mean(), List.of(x, y), model,
                        Map.of(PARAMETER, weight, "model/bias", bias), List.of(PARAMETER, "model/bias")),
                new AdamW(.05, .9, .999, 1e-6, 0));
        return new RegressionProblem(step, x.descriptor(), y.descriptor());
    }

    private static Run train(DeviceRuntime runtime, StatefulFunction function, StateSnapshot initial,
                             List<DeviceBuffer> inputs, int iterations, int checkpointAt, List<TraceEvent> events) {
        DeviceState current = runtime.uploadState(initial);
        DeviceBuffer lastLoss = null;
        StateSnapshot checkpoint = null;
        try {
            for (int iteration = 0; iteration < iterations; iteration++) {
                long readbacks = count(events, TracePhase.DEVICE_TO_HOST);
                try (var result = function.execute(current, inputs)) {
                    if (iteration == iterations - 1) {
                        assertEquals(1, result.outputs().size(), "Only loss is public, not gradients or optimizer state");
                        lastLoss = result.outputs().getFirst().retain();
                    }
                    DeviceState next = result.takeState();
                    current.close();
                    current = next;
                }
                assertEquals(readbacks, count(events, TracePhase.DEVICE_TO_HOST),
                        "An execute must not download loss, gradients, or numerical state");
                if (iteration + 1 == checkpointAt) checkpoint = current.snapshot();
            }
            return new Run(checkpoint, current.snapshot(), lastLoss.toHost());
        } finally {
            if (lastLoss != null) lastLoss.close();
            current.close();
        }
    }

    private static DeviceState advance(StatefulFunction function, DeviceState previous, List<DeviceBuffer> inputs) {
        try (var result = function.execute(previous, inputs)) {
            DeviceState next = result.takeState();
            previous.close();
            return next;
        }
    }

    private record LinearProblem(TrainingStep step, TensorDescriptor gradient) {}
    private record RegressionProblem(TrainingStep step, TensorDescriptor x, TensorDescriptor y) {}
    private record Run(StateSnapshot checkpoint, StateSnapshot state, byte[] loss) {}

    // Independent host oracle: no Tensor operations or implementation helpers.
    private static final class DoubleOracle {
        final double[] parameter;
        final double[] first;
        final double[] second;
        final AdamW optimizer;
        long step;

        DoubleOracle(double[] initial, AdamW optimizer) {
            parameter = initial.clone();
            first = new double[initial.length];
            second = new double[initial.length];
            this.optimizer = optimizer;
        }

        void advance(double[] gradient) {
            step++;
            double b1 = optimizer.beta1();
            double b2 = optimizer.beta2();
            double c1 = 1 - Math.pow(b1, step);
            double c2 = 1 - Math.pow(b2, step);
            for (int lane = 0; lane < parameter.length; lane++) {
                double g = gradient[lane];
                first[lane] = b1 == 0 ? g : first[lane] * b1 + g * (1 - b1);
                second[lane] = b2 == 0 ? g * g : second[lane] * b2 + (g * (1 - b2)) * g;
                double m = first[lane] / c1;
                double v = second[lane] / c2;
                double base = optimizer.weightDecay() == 0 ? parameter[lane]
                        : parameter[lane] * (1 - optimizer.learningRate() * optimizer.weightDecay());
                parameter[lane] = base - (m * optimizer.learningRate()) / (Math.sqrt(v) + optimizer.epsilon());
            }
        }
    }

    private static StateSnapshot initial(TrainingStep step, byte[] parameter) {
        return step.initialState(StateSnapshot.of(step.modelSchema(), Map.of(PARAMETER, parameter)));
    }

    private static StateSnapshot replacing(StateSnapshot snapshot, String name, byte[] value) {
        var values = new HashMap<String, byte[]>();
        for (var entry : snapshot.schema().entries()) values.put(entry.name(), bytes(snapshot, entry.name()));
        values.put(name, value);
        return StateSnapshot.of(snapshot.schema(), values);
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertArrayEquals(bytes(expected, entry.name()), bytes(actual, entry.name()), entry.name());
        }
    }

    private static void assertDoubles(double[] expected, byte[] actual) {
        assertEquals(expected.length * Double.BYTES, actual.length);
        var values = nativeBytes(actual);
        for (int lane = 0; lane < expected.length; lane++) {
            assertEquals(expected[lane], values.getDouble(), Math.max(2e-13, 32 * Math.ulp(expected[lane])), "lane " + lane);
        }
    }

    private static void assertFloats(double[] expected, byte[] actual) {
        assertEquals(expected.length * Float.BYTES, actual.length);
        var values = nativeBytes(actual);
        for (int lane = 0; lane < expected.length; lane++) {
            assertEquals(expected[lane], values.getFloat(), Math.max(2e-6, 32 * Math.ulp((float) expected[lane])), "lane " + lane);
        }
    }

    private static long count(List<TraceEvent> events, TracePhase phase) {
        return events.stream().filter(event -> event.phase() == phase).count();
    }

    private static byte[] bytes(StateSnapshot snapshot, String name) {
        return snapshot.data(name).toArray(JAVA_BYTE);
    }

    private static ByteBuffer nativeBytes(byte[] bytes) {
        return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
    }

    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }

    private static byte[] doubles(double... values) {
        var bytes = ByteBuffer.allocate(values.length * Double.BYTES).order(ByteOrder.nativeOrder());
        for (double value : values) bytes.putDouble(value);
        return bytes.array();
    }

    private static byte[] pack(DataType type, double value) {
        return switch (type) {
            case FLOAT32 -> floats((float) value);
            case FLOAT16 -> ByteBuffer.allocate(2).order(ByteOrder.nativeOrder())
                    .putShort(Float.floatToFloat16((float) value)).array();
            case BFLOAT16 -> ByteBuffer.allocate(2).order(ByteOrder.nativeOrder())
                    .putShort(BFloat16Bits.fromFloat((float) value)).array();
            default -> throw new IllegalArgumentException("Unsupported test dtype " + type);
        };
    }

    private static double number(StateSnapshot state, String name) {
        var values = nativeBytes(bytes(state, name));
        return switch (state.schema().entry(name).descriptor().dataType()) {
            case FLOAT32 -> values.getFloat();
            case FLOAT16 -> Float.float16ToFloat(values.getShort());
            case BFLOAT16 -> BFloat16Bits.toFloat(values.getShort());
            default -> throw new IllegalArgumentException("Unsupported test dtype");
        };
    }

    private static byte[] longs(long... values) {
        var bytes = ByteBuffer.allocate(values.length * Long.BYTES).order(ByteOrder.nativeOrder());
        for (long value : values) bytes.putLong(value);
        return bytes.array();
    }
}
