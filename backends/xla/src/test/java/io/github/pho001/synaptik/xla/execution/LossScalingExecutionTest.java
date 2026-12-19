package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.runtime.StatefulFunction;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.Linear;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.*;
import io.github.pho001.synaptik.training.optimizer.AdamW;
import io.github.pho001.synaptik.training.optimizer.Optimizer;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static java.lang.foreign.ValueLayout.*;
import static org.junit.jupiter.api.Assertions.*;

class LossScalingExecutionTest {
    private static final String SCALE = "training/loss_scale/scale";
    private static final String FINITE = "training/loss_scale/finite_steps";
    @TempDir Path directory;

    @Test
    void mixedFloat16ScalingRescuesAGradientThatOtherwiseRoundsToZero() {
        var layer = new Linear("tiny", 1, 1, false, PrecisionPolicy.MIXED_FLOAT16);
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
        Tensor prediction = layer.forward(input).cast(DataType.FLOAT32);
        var request = new TrainingRequest(prediction.mul(prediction).sum(), List.of(input), layer.schema(),
                layer.stateInputs(), layer.parameters());
        StateSnapshot model = StateSnapshot.of(layer.schema(), Map.of("tiny/weight", floats(1)));
        var plain = TrainingStep.capture(request, new Sgd(1_000_000));
        var scaled = TrainingStep.capture(request.withLossScaling(new LossScaling(128, 100, 2, .5f, 1, 128)), new Sgd(1_000_000));
        try (var runtime = XlaBackend.open(); var unscaledFunction = runtime.compile(StableHloLowering.lower(plain.graph()));
             var scaledFunction = runtime.compile(StableHloLowering.lower(scaled.graph()));
             var plainState = runtime.uploadState(plain.initialState(model)); var scaledState = runtime.uploadState(scaled.initialState(model));
             var data = runtime.upload(input.descriptor(), floats(0x1.0p-14f));
             var lost = unscaledFunction.execute(plainState, List.of(data)); var recovered = scaledFunction.execute(scaledState, List.of(data))) {
            assertArrayEquals(floats(1), bytes(lost.nextState().snapshot(), "tiny/weight"));
            float trueGradient = 0x1.0p-27f;
            assertArrayEquals(floats(1 - trueGradient * 1_000_000f), bytes(recovered.nextState().snapshot(), "tiny/weight"));
            assertArrayEquals(floats(0x1.0p-28f), recovered.outputs().getFirst().toHost(), "Published loss must remain unscaled");
            assertArrayEquals(floats(1), bytes(scaledState.snapshot(), "tiny/weight"), "Previous state remains immutable");
        }
    }

    @Test
    void overflowFreezesAllOptimizerValuesButAdvancesForwardStateAndResumesExactly() throws Exception {
        for (Optimizer optimizer : List.of(new Sgd(.1, .5, .1), new AdamW(.1, .5, .75, .25, .1))) {
            Problem problem = overflowProblem(optimizer);
            var module = StableHloLowering.lower(problem.step().graph());
            StateSnapshot warm, expected;
            byte[] expectedLoss;
            try (var runtime = XlaBackend.open(); var function = runtime.compile(module);
                 var good = runtime.upload(problem.input().descriptor(), floats(.25f));
                 var bad = runtime.upload(problem.input().descriptor(), floats(2048))) {
                DeviceState current = runtime.uploadState(problem.initial());
                try {
                    try (var result = function.execute(current, List.of(good))) {
                        assertArrayEquals(floats(.75f), result.outputs().getFirst().toHost());
                        var next = result.takeState();
                        current.close();
                        current = next;
                    }
                    warm = current.snapshot();
                    assertEquals(1, integer(warm, "optimizer/" + name(optimizer) + "/step"));
                    assertEquals(1, integer(warm, FINITE));
                    assertEquals(DataType.FLOAT32, warm.schema().entry(SCALE).descriptor().dataType(),
                            "Optional scaler state remains independent of parameter precision");
                    for (var entry : warm.schema().entries()) {
                        if (entry.name().startsWith("optimizer/") && entry.name().endsWith("/p")) {
                            assertEquals(DataType.FLOAT16, entry.descriptor().dataType(), entry.name());
                        }
                    }
                    double lowWeight = Float.float16ToFloat(ByteBuffer.wrap(bytes(warm, "p"))
                            .order(ByteOrder.nativeOrder()).getShort());
                    assertEquals(optimizer instanceof Sgd ? .965 : .94, lowWeight, .002);
                    assertEquals(optimizer instanceof Sgd ? 1.955 : 1.93, number(warm, "q"), 2e-6);
                    current = advance(function, current, bad);
                    StateSnapshot skipped = current.snapshot();
                    assertOptimizerUnchanged(warm, skipped);
                    assertArrayEquals(bytes(warm, "p"), bytes(skipped, "p"));
                    assertArrayEquals(bytes(warm, "q"), bytes(skipped, "q"), "A finite-gradient parameter must also be skipped globally");
                    assertEquals(64, number(skipped, SCALE));
                    assertEquals(0, integer(skipped, FINITE));
                    assertEquals(2, number(skipped, "stats"));
                    assertEquals(7, integer(skipped, "rng"));
                    current = advance(function, current, good);
                    try (var result = function.execute(current, List.of(good))) {
                        expectedLoss = result.outputs().getFirst().toHost();
                        var next = result.takeState();
                        current.close();
                        current = next;
                    }
                    expected = current.snapshot();
                    assertEquals(3, integer(expected, "optimizer/" + name(optimizer) + "/step"));
                    assertEquals(128, number(expected, SCALE));
                    assertEquals(0, integer(expected, FINITE));
                    assertEquals(4, number(expected, "stats"));
                    assertEquals(9, integer(expected, "rng"));
                } finally { current.close(); }
            }
            Path file = directory.resolve(name(optimizer) + ".state");
            Checkpoint.save(file, warm);
            Problem rebuilt = overflowProblem(optimizer);
            try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(rebuilt.step().graph()));
                 var good = runtime.upload(rebuilt.input().descriptor(), floats(.25f));
                 var bad = runtime.upload(rebuilt.input().descriptor(), floats(2048))) {
                DeviceState current = runtime.uploadState(Checkpoint.load(file, rebuilt.step().schema()));
                try {
                    current = advance(function, current, bad);
                    current = advance(function, current, good);
                    try (var result = function.execute(current, List.of(good))) {
                        assertArrayEquals(expectedLoss, result.outputs().getFirst().toHost());
                        assertSnapshot(expected, result.nextState().snapshot());
                    }
                } finally { current.close(); }
            }
        }
    }

    @Test
    void finiteGrowthAndRepeatedOverflowRespectScaleBoundsWithoutAdvancingOptimizerOnSkips() {
        Tensor parameter = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor gradient = Tensor.input(parameter.descriptor());
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, parameter.descriptor())));
        var request = new TrainingRequest(parameter.mul(gradient), List.of(gradient), schema, Map.of("p", parameter), List.of("p"))
                .withLossScaling(new LossScaling(4, 2, 2, .5f, 1, 8));
        var step = TrainingStep.capture(request, new Sgd(.125, .5, 0));
        try (var runtime = XlaBackend.open(); var function = runtime.compile(StableHloLowering.lower(step.graph()));
             var good = runtime.upload(gradient.descriptor(), floats(1));
             var bad = runtime.upload(gradient.descriptor(), floats(Float.POSITIVE_INFINITY))) {
            DeviceState current = runtime.uploadState(step.initialState(StateSnapshot.of(schema, Map.of("p", floats(1)))));
            try {
                current = advance(function, current, good);
                assertEquals(4, number(current.snapshot(), SCALE));
                assertEquals(1, integer(current.snapshot(), FINITE));
                current = advance(function, current, good);
                assertEquals(8, number(current.snapshot(), SCALE));
                assertEquals(0, integer(current.snapshot(), FINITE));
                current = advance(function, current, good);
                current = advance(function, current, good);
                StateSnapshot beforeOverflow = current.snapshot();
                assertEquals(8, number(beforeOverflow, SCALE));
                assertEquals(4, integer(beforeOverflow, "optimizer/sgd/step"));
                for (float scale : new float[]{4, 2, 1, 1}) {
                    current = advance(function, current, bad);
                    StateSnapshot actual = current.snapshot();
                    assertEquals(scale, number(actual, SCALE));
                    assertEquals(0, integer(actual, FINITE));
                    assertOptimizerUnchanged(beforeOverflow, actual);
                    assertArrayEquals(bytes(beforeOverflow, "p"), bytes(actual, "p"));
                }
            } finally { current.close(); }
        }
    }

    private static Problem overflowProblem(Optimizer optimizer) {
        Tensor p = Tensor.input(DataType.FLOAT16, Shape.scalar());
        Tensor q = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor stats = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor rng = Tensor.input(DataType.INT64, Shape.scalar());
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, p.descriptor()),
                new StateEntry("q", StateRole.PARAMETER, q.descriptor()), new StateEntry("stats", StateRole.BUFFER, stats.descriptor()),
                new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        Tensor loss = p.cast(DataType.FLOAT32).mul(input).add(q.mul(ScalarValue.float32(.25f)));
        var request = new TrainingRequest(loss, List.of(input), schema, Map.of("p", p, "q", q, "stats", stats, "rng", rng),
                List.of("p", "q"), Map.of("stats", stats.add(ScalarValue.float32(1)), "rng", rng.add(ScalarValue.int64(1))),
                Optional.of(new LossScaling(128, 2, 2, .5f, 1, 512)), Map.of(), Optional.empty(), List.of(), false);
        var step = TrainingStep.capture(request, optimizer);
        var initial = step.initialState(StateSnapshot.of(schema, Map.of("p", halves(1), "q", floats(2), "stats", floats(0), "rng", longs(5))));
        return new Problem(step, input, initial);
    }
    private static String name(Optimizer optimizer) { return optimizer instanceof Sgd ? "sgd" : "adamw"; }
    private static DeviceState advance(StatefulFunction function, DeviceState current, DeviceBuffer input) {
        try (var result = function.execute(current, List.of(input))) {
            var next = result.takeState();
            current.close();
            return next;
        }
    }
    private static void assertOptimizerUnchanged(StateSnapshot before, StateSnapshot after) {
        for (var entry : before.schema().entries()) {
            if (entry.name().startsWith("optimizer/")) assertArrayEquals(bytes(before, entry.name()), bytes(after, entry.name()), entry.name());
        }
    }
    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(bytes(expected, entry.name()), bytes(actual, entry.name()), entry.name());
    }
    private static long integer(StateSnapshot state, String name) { return state.data(name).get(JAVA_LONG_UNALIGNED, 0); }
    private static double number(StateSnapshot state, String name) { return state.data(name).get(JAVA_FLOAT_UNALIGNED, 0); }
    private static byte[] bytes(StateSnapshot state, String name) { return state.data(name).toArray(JAVA_BYTE); }
    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(values.length * 4).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }
    private static byte[] halves(float... values) {
        var bytes = ByteBuffer.allocate(values.length * 2).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putShort(Float.floatToFloat16(value));
        return bytes.array();
    }
    private static byte[] longs(long... values) {
        var bytes = ByteBuffer.allocate(values.length * 8).order(ByteOrder.nativeOrder());
        for (long value : values) bytes.putLong(value);
        return bytes.array();
    }
    private record Problem(TrainingStep step, Tensor input, StateSnapshot initial) {}
}
