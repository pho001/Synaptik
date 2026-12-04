package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class DynamicDropoutExecutionTest {
    @Test void originalGradientUsesForwardMasksAndChangedPointReplayDoesNotCommit() {
        var scalar = Shape.scalar();
        int lanes = 32;
        var shape = Shape.of(lanes);
        var data = Tensor.input(DataType.FLOAT64, shape);
        var ratio = Tensor.input(DataType.FLOAT64, scalar);
        var enableFirst = Tensor.input(DataType.BOOL, scalar);
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var rngState = GraphRngState.fromTensor(rng);
        var first = RandomOps.dropoutWithMode(data, Tensor.scalar(ScalarValue.float64(.5)), enableFirst,
                rngState, Optional.empty());
        var second = RandomOps.dropoutWithMode(first.output(), ratio, Tensor.scalar(ScalarValue.bool(true)),
                first.nextState(), Optional.empty());
        var y = second.output();
        var dx = y.mul(y).sum().backward().get(data);
        var inputs = List.of(data, ratio, enableFirst, rng);
        var outputs = List.of(y, first.mask(), second.mask(), dx, second.nextState().tensor());
        var captured = GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs));
        var schema = new StateSchema(List.of(new StateEntry("rng", StateRole.RNG, rng.descriptor())));
        var graph = new StatefulGraph(captured, schema, List.of(new StateBinding(3, OptionalInt.of(4))), 4);
        long key = Long.MIN_VALUE + 97, counter = (1L << 54) + 13;
        var start = HostValue.longs(rng.descriptor().shape(), key, counter);
        var initial = StateSnapshot.of(schema, Map.of("rng", start.toByteArray()));
        var artifact = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), initial);
        double[] originalData = new double[lanes], changedData = new double[lanes];
        for (int i = 0; i < lanes; i++) {
            originalData[i] = i + 1;
            changedData[i] = 2 * i + 3;
        }
        var on = HostValue.copyOf(enableFirst.descriptor(), new byte[]{1});
        var off = HostValue.copyOf(enableFirst.descriptor(), new byte[]{0});
        var half = HostValue.doubles(scalar, .5);
        var invalid = HostValue.doubles(scalar, Double.NaN);
        var original = HostValue.doubles(shape, originalData);
        var changed = HostValue.doubles(shape, changedData);

        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                var execution = Execution.on(runtime);
                try (var session = execution.load(artifact).polymorphic().compileInference()) {
                    // Bind the saved starting words to the ordinary input of a stateless function;
                    // its successor is a value, not an update to the inference session.
                    var startingWords = HostValue.copyOf(rng.descriptor(), session.snapshot().data("rng"));
                    var forward = session.run(List.of(original, half, on));
                    assertDropout(forward, originalData, 2, 2);
                    var committed = session.snapshot();
                    assertState(key, counter + 2 * lanes, rng, committed);

                    var passthrough = session.run(List.of(original, HostValue.doubles(scalar, -0.0), off));
                    assertDropout(passthrough, originalData, 1, 1);
                    assertState(key, counter + 2 * lanes, rng, session.snapshot());
                    assertThrows(IllegalArgumentException.class, () -> session.run(List.of(original, invalid, on)));
                    assertState(key, counter + 2 * lanes, rng, session.snapshot());

                    var replayOutputs = new ArrayList<>(outputs);
                    replayOutputs.add(RandomOps.dropout(data, 0, rngState).nextState().tensor());
                    try (var replay = execution.function(replayOutputs).inputs(data, ratio, enableFirst, rng)
                            .compilePolymorphic(1)) {
                        var arguments = List.of(changed, half, off, startingWords);
                        var once = replay.run(arguments);
                        assertDropout(once, changedData, 1, 2);
                        // With the first draw disabled at the changed point, the second draw
                        // uses exactly the starting positions that produced the first original mask.
                        assertArrayEquals(forward.get(1).toByteArray(), once.get(2).toByteArray());
                        assertFalse(Arrays.equals(forward.get(2).toByteArray(), once.get(2).toByteArray()));
                        assertArrayEquals(new long[]{key, counter + lanes}, once.get(4).toLongArray());
                        assertArrayEquals(new long[]{key, counter + lanes}, once.get(5).toLongArray(),
                                "fixed-probability dropout consumes positions even at zero probability");
                        var twice = replay.run(arguments);
                        for (int i = 0; i < once.size(); i++)
                            assertArrayEquals(once.get(i).toByteArray(), twice.get(i).toByteArray());
                        assertState(key, counter + 2 * lanes, rng, session.snapshot());
                        assertThrows(IllegalArgumentException.class,
                                () -> replay.run(List.of(changed, invalid, off, startingWords)));
                        assertState(key, counter + 2 * lanes, rng, session.snapshot());
                    }
                }
            }
        }
    }

    private static void assertDropout(List<HostValue> values, double[] x, int firstScale, int secondScale) {
        var y = values.get(0).toDoubleArray();
        var first = values.get(1).toByteArray();
        var second = values.get(2).toByteArray();
        var dx = values.get(3).toDoubleArray();
        assertEquals(DataType.BOOL, values.get(1).descriptor().dataType());
        assertEquals(DataType.BOOL, values.get(2).descriptor().dataType());
        for (int i = 0; i < x.length; i++) {
            if (firstScale == 1) assertEquals(1, first[i]);
            if (secondScale == 1) assertEquals(1, second[i]);
            int multiplier = firstScale * first[i] * secondScale * second[i];
            assertEquals(x[i] * multiplier, y[i], 0);
            assertEquals(2 * x[i] * multiplier * multiplier, dx[i], 0);
        }
    }

    private static void assertState(long key, long counter, Tensor rng, StateSnapshot snapshot) {
        assertArrayEquals(new long[]{key, counter}, HostValue.copyOf(rng.descriptor(), snapshot.data("rng")).toLongArray());
    }
}
