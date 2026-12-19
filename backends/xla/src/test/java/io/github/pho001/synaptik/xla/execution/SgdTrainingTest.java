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
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Sgd;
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
import java.util.Optional;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class SgdTrainingTest {
    private static final String PARAMETER = "model/weight";
    private static final String MOMENTUM = "optimizer/sgd/momentum/" + PARAMETER;
    private static final String STEP = "optimizer/sgd/step";

    @TempDir Path directory;

    @Test
    void momentumAndCoupledDecayMatchAMultiStepPrimitiveOracle() {
        Tensor parameter = Tensor.input(DataType.FLOAT64, Shape.of(3));
        Tensor gradient = Tensor.input(parameter.descriptor());
        var model = new StateSchema(List.of(new StateEntry(PARAMETER, StateRole.PARAMETER, parameter.descriptor())));
        var optimizer = new Sgd(.125, .5, .25);
        var step = TrainingStep.capture(new TrainingRequest(parameter.mul(gradient).sum(), List.of(gradient),
                model, Map.of(PARAMETER, parameter), List.of(PARAMETER)), optimizer);
        double[] expectedParameter = {.5, -1, 2};
        double[] expectedMomentum = new double[3];
        double[][] gradients = {{2, -.5, .25}, {-1, .25, 2}, {.5, 1, -.5}, {0, -2, 1}, {.25, .5, 0}};
        var initial = step.initialState(StateSnapshot.of(model, Map.of(PARAMETER, doubles(expectedParameter))));
        // At step zero an old buffer is irrelevant, even if its values are nonfinite.
        initial = replacing(initial, MOMENTUM, doubles(Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY));
        try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(step.graph()))) {
            DeviceState current = runtime.uploadState(initial);
            try {
                for (int iteration = 0; iteration < gradients.length; iteration++) {
                    double[] incoming = gradients[iteration];
                    for (int lane = 0; lane < expectedParameter.length; lane++) {
                        double decay = expectedParameter[lane] * optimizer.weightDecay();
                        double direction = incoming[lane] + decay;
                        expectedMomentum[lane] = iteration == 0 ? direction
                                : expectedMomentum[lane] * optimizer.momentum() + direction;
                        expectedParameter[lane] = expectedParameter[lane]
                                - expectedMomentum[lane] * optimizer.learningRate();
                    }
                    try (var input = runtime.upload(gradient.descriptor(), doubles(incoming));
                         var result = function.execute(current, List.of(input))) {
                        DeviceState next = result.takeState();
                        current.close();
                        current = next;
                    }
                    var actual = current.snapshot();
                    assertArrayEquals(doubles(expectedParameter), bytes(actual, PARAMETER), "parameter at step " + (iteration + 1));
                    assertArrayEquals(doubles(expectedMomentum), bytes(actual, MOMENTUM), "momentum at step " + (iteration + 1));
                    assertArrayEquals(longs(iteration + 1), bytes(actual, STEP));
                }
            } finally {
                current.close();
            }
        }
    }

    @Test
    void disabledCoefficientsDoNotMultiplyNonfiniteValuesEvenWhenTheyNarrowToZero() {
        Tensor parameter = Tensor.input(DataType.FLOAT32, Shape.of(3));
        Tensor gradient = Tensor.input(parameter.descriptor());
        var model = new StateSchema(List.of(new StateEntry(PARAMETER, StateRole.PARAMETER, parameter.descriptor())));
        var request = new TrainingRequest(parameter.mul(gradient).sum(), List.of(gradient), model,
                Map.of(PARAMETER, parameter), List.of(PARAMETER));
        for (var optimizer : List.of(new Sgd(.25), new Sgd(.25, Double.MIN_VALUE, Double.MIN_VALUE))) {
            var step = TrainingStep.capture(request, optimizer);
            var initial = step.initialState(StateSnapshot.of(model, Map.of(PARAMETER, floats(1, -1, -0.0f))));
            try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(step.graph()));
                 var state = runtime.uploadState(initial);
                 var nonfinite = runtime.upload(gradient.descriptor(), floats(Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, -0.0f));
                 var finite = runtime.upload(gradient.descriptor(), floats(2, -2, -0.0f));
                 var first = advance(function, state, List.of(nonfinite));
                 var second = advance(function, first, List.of(finite))) {
                assertArrayEquals(floats(Float.NEGATIVE_INFINITY, Float.POSITIVE_INFINITY, 0.0f),
                        bytes(second.snapshot(), PARAMETER));
                assertArrayEquals(longs(2), bytes(second.snapshot(), STEP));
            }
        }
    }

    @Test
    void firstMomentumBufferPreservesNegativeZeroInsteadOfAddingTheInitialZero() {
        Tensor parameter = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor gradient = Tensor.input(parameter.descriptor());
        var model = new StateSchema(List.of(new StateEntry(PARAMETER, StateRole.PARAMETER, parameter.descriptor())));
        var step = TrainingStep.capture(new TrainingRequest(parameter.mul(gradient), List.of(gradient), model,
                Map.of(PARAMETER, parameter), List.of(PARAMETER)), new Sgd(.5, .5, 0));
        var initial = step.initialState(StateSnapshot.of(model, Map.of(PARAMETER, floats(-0.0f))));
        try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(step.graph()));
             var state = runtime.uploadState(initial); var input = runtime.upload(gradient.descriptor(), floats(-0.0f));
             var result = function.execute(state, List.of(input))) {
            var actual = result.nextState().snapshot();
            assertArrayEquals(floats(-0.0f), bytes(actual, MOMENTUM));
            assertArrayEquals(floats(0.0f), bytes(actual, PARAMETER));
            assertArrayEquals(longs(1), bytes(actual, STEP));
        }
    }

    @Test
    void mixedWeightsAccumulateSmallUpdatesWhilePureLowWeightsLoseThemAndBothResume() throws Exception {
        for (var policy : List.of(PrecisionPolicy.FLOAT16, PrecisionPolicy.BFLOAT16,
                PrecisionPolicy.MIXED_FLOAT16, PrecisionPolicy.MIXED_BFLOAT16)) {
            var layer = new Linear("model", 1, 1, false, policy);
            Tensor input = Tensor.input(policy.computeType(), Shape.of(1, 1));
            double rate = policy.computeType() == DataType.FLOAT16 ? .0002 : .001;
            var step = TrainingStep.capture(new TrainingRequest(layer.forward(input).sum(), List.of(input),
                    layer.schema(), layer.stateInputs(), layer.parameters()), new Sgd(rate));
            var module = StableHloLowering.lower(step.graph());
            var initial = step.initialState(StateSnapshot.of(layer.schema(), Map.of(PARAMETER, pack(policy.parameterType(), 1))));
            StateSnapshot checkpoint;
            StateSnapshot expected;
            boolean mixed = policy.parameterType() == DataType.FLOAT32;
            try (var runtime = XlaBackend.open(); var function = runtime.compile(module);
                 var inputBuffer = runtime.upload(input.descriptor(), pack(policy.computeType(), 1))) {
                DeviceState current = runtime.uploadState(initial);
                try {
                    current = advance(function, current, List.of(inputBuffer));
                    checkpoint = current.snapshot();
                    assertEquals(mixed ? 1 - rate : 1, number(checkpoint, PARAMETER), 2e-7, policy.name());
                    for (int iteration = 1; iteration < 8; iteration++) {
                        current = advance(function, current, List.of(inputBuffer));
                    }
                    expected = current.snapshot();
                    assertEquals(mixed ? 1 - 8 * rate : 1, number(expected, PARAMETER), 1e-6, policy.name());
                    if (mixed) {
                        assertFalse(java.util.Arrays.equals(pack(policy.computeType(), 1),
                                pack(policy.computeType(), number(expected, PARAMETER))),
                                "Accumulated authoritative updates must cross the compute dtype rounding boundary");
                    } else {
                        assertArrayEquals(pack(policy.parameterType(), 1), bytes(expected, PARAMETER));
                    }
                    assertArrayEquals(longs(8), bytes(expected, STEP));
                } finally {
                    current.close();
                }
            }
            Path file = directory.resolve(policy.name() + "-sgd-small-updates.state");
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
    void linearRegressionConvergesDeviceOnlyAndContinuesExactlyOnANewRuntime() throws Exception {
        Problem problem = regression();
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        var module = StableHloLowering.lower(problem.step().graph(), trace);
        var initial = problem.step().initialState(StateSnapshot.of(problem.step().modelSchema(),
                Map.of(PARAMETER, floats(0), "model/bias", floats(0))));
        Run baseline;
        try (var runtime = XlaBackend.open(trace); var function = runtime.compile(module);
             var x = runtime.upload(problem.x(), floats(-2, -1, 0, 1, 2));
             var y = runtime.upload(problem.y(), floats(-3, -1, 1, 3, 5))) {
            baseline = train(runtime, function, initial, List.of(x, y), 64, 17, events);
            assertEquals(1, count(events, TracePhase.COMPILE), "All training steps share one native executable");
            assertEquals(64, count(events, TracePhase.EXECUTE));
        }
        float loss = nativeBytes(baseline.loss()).getFloat();
        assertTrue(Float.isFinite(loss) && loss < 1e-9f, "Final loss: " + loss);
        assertEquals(2.0f, nativeBytes(bytes(baseline.state(), PARAMETER)).getFloat(), 1e-4f);
        assertEquals(1.0f, nativeBytes(bytes(baseline.state(), "model/bias")).getFloat(), 1e-4f);
        assertArrayEquals(longs(17), bytes(baseline.checkpoint(), STEP));
        assertArrayEquals(longs(64), bytes(baseline.state(), STEP));

        Path file = directory.resolve("linear-regression.state");
        Checkpoint.save(file, baseline.checkpoint());
        // Rebuild the graph with the same algorithm: the checkpoint stores values, not the Sgd config.
        Problem rebuilt = regression();
        var restored = Checkpoint.load(file, rebuilt.step().schema());
        assertSnapshot(baseline.checkpoint(), restored);
        var resumedEvents = new ArrayList<TraceEvent>();
        var resumedTrace = TraceContext.of(resumedEvents::add);
        try (var runtime = XlaBackend.open(resumedTrace);
             var function = runtime.compile(StableHloLowering.lower(rebuilt.step().graph(), resumedTrace));
             var x = runtime.upload(rebuilt.x(), floats(-2, -1, 0, 1, 2));
             var y = runtime.upload(rebuilt.y(), floats(-3, -1, 1, 3, 5))) {
            var resumed = train(runtime, function, restored, List.of(x, y), 64 - 17, 0, resumedEvents);
            assertSnapshot(baseline.state(), resumed.state());
            assertArrayEquals(baseline.loss(), resumed.loss());
            assertEquals(1, count(resumedEvents, TracePhase.COMPILE));
            assertEquals(64 - 17, count(resumedEvents, TracePhase.EXECUTE));
        }
    }

    @Test
    void selectedParametersComposeWithCallerUpdatesAndPreserveUnselectedParameters() {
        Tensor selected = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor frozen = Tensor.input(selected.descriptor());
        Tensor running = Tensor.input(selected.descriptor());
        Tensor rng = Tensor.input(DataType.INT64, Shape.scalar());
        Tensor data = Tensor.input(selected.descriptor());
        var model = new StateSchema(List.of(
                new StateEntry("stats/running", StateRole.BUFFER, running.descriptor()),
                new StateEntry("model/frozen", StateRole.PARAMETER, frozen.descriptor()),
                new StateEntry("rng/counter", StateRole.RNG, rng.descriptor()),
                new StateEntry(PARAMETER, StateRole.PARAMETER, selected.descriptor())));
        var step = TrainingStep.capture(new TrainingRequest(selected.mul(frozen).mul(data), List.of(data), model,
                Map.of(PARAMETER, selected, "model/frozen", frozen, "stats/running", running, "rng/counter", rng),
                List.of(PARAMETER), Map.of("stats/running", running.add(data),
                        "rng/counter", rng.add(ScalarValue.int64(1))),
                Optional.empty(), Map.of(), Optional.empty(), List.of(), false), new Sgd(.25));
        var initial = step.initialState(StateSnapshot.of(model, Map.of(PARAMETER, floats(2),
                "model/frozen", floats(3), "stats/running", floats(1), "rng/counter", longs(9))));
        try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(step.graph()));
             var state = runtime.uploadState(initial); var input = runtime.upload(data.descriptor(), floats(4));
             var first = advance(function, state, List.of(input));
             var second = advance(function, first, List.of(input))) {
            var actual = second.snapshot();
            assertArrayEquals(floats(-4), bytes(actual, PARAMETER));
            assertArrayEquals(floats(3), bytes(actual, "model/frozen"), "A nonzero gradient does not select a parameter for SGD");
            assertArrayEquals(floats(9), bytes(actual, "stats/running"));
            assertArrayEquals(longs(11), bytes(actual, "rng/counter"));
            assertArrayEquals(longs(2), bytes(actual, STEP));
        }
    }

    private static DeviceState advance(StatefulFunction function, DeviceState previous, List<DeviceBuffer> inputs) {
        try (var result = function.execute(previous, inputs)) {
            DeviceState next = result.takeState();
            previous.close();
            return next;
        }
    }

    private static Problem regression() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(5));
        Tensor y = Tensor.input(x.descriptor());
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor bias = Tensor.input(weight.descriptor());
        Tensor error = x.mul(weight).add(bias).sub(y);
        var model = new StateSchema(List.of(new StateEntry(PARAMETER, StateRole.PARAMETER, weight.descriptor()),
                new StateEntry("model/bias", StateRole.PARAMETER, bias.descriptor())));
        var step = TrainingStep.capture(new TrainingRequest(error.mul(error).mean(), List.of(x, y), model,
                Map.of(PARAMETER, weight, "model/bias", bias), List.of(PARAMETER, "model/bias")), new Sgd(.125, .5, 0));
        return new Problem(step, x.descriptor(), y.descriptor());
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
                        assertEquals(1, result.outputs().size(), "Loss is the only public output; gradients remain on device");
                        lastLoss = result.outputs().getFirst().retain();
                    }
                    DeviceState next = result.takeState();
                    current.close();
                    current = next;
                }
                assertEquals(readbacks, count(events, TracePhase.DEVICE_TO_HOST),
                        "Executing a training step must not download gradients, loss, or numerical state");
                if (iteration + 1 == checkpointAt) checkpoint = current.snapshot();
            }
            return new Run(checkpoint, current.snapshot(), lastLoss.toHost());
        } finally {
            if (lastLoss != null) lastLoss.close();
            current.close();
        }
    }

    private record Problem(TrainingStep step, TensorDescriptor x, TensorDescriptor y) {}
    private record Run(StateSnapshot checkpoint, StateSnapshot state, byte[] loss) {}

    private static long count(List<TraceEvent> events, TracePhase phase) {
        return events.stream().filter(event -> event.phase() == phase).count();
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
