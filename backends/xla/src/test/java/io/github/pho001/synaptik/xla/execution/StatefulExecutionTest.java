package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceState;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.concurrent.Executors;

import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class StatefulExecutionTest {
    @TempDir Path directory;

    @Test
    void checkpointResumesParametersStatisticsRngAndGradientsOnANewRuntime() throws Exception {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(8));
        Tensor weight = Tensor.input(x.descriptor());
        Tensor running = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor rng = Tensor.input(DataType.INT64, Shape.of(2));
        var dropout = x.mul(weight).add(running).dropout(.5, GraphRngState.fromTensor(rng));
        Tensor loss = dropout.output().sum();
        var schema = new StateSchema(List.of(
                new StateEntry("stats/running", StateRole.BUFFER, running.descriptor()),
                new StateEntry("rng/dropout", StateRole.RNG, rng.descriptor()),
                new StateEntry("model/weight", StateRole.PARAMETER, weight.descriptor())));
        var events = new ArrayList<TraceEvent>();
        var trace = TraceContext.of(events::add);
        var captured = StateCapture.capture(CaptureRequest.withGradients(List.of(dropout.output()), loss, List.of(weight))
                        .withInputs(List.of(weight, rng, x, running)), schema,
                Map.of("model/weight", weight, "stats/running", running, "rng/dropout", rng),
                Map.of("model/weight", weight.add(ScalarValue.float32(1)),
                        "stats/running", running.add(x.mean()), "rng/dropout", dropout.nextState().tensor()), trace);
        var module = StableHloLowering.lower(captured, trace);
        var initial = StateSnapshot.of(schema, Map.of("model/weight", floats(1, 2, 3, 4, 5, 6, 7, 8),
                "stats/running", floats(3), "rng/dropout", longs(Long.MIN_VALUE, 13)));
        byte[] sample = floats(1, 2, 3, 4, 5, 6, 7, 8);
        StateSnapshot checkpoint, expectedState;
        byte[] expectedOutput, expectedGradient;
        try (var runtime = XlaBackend.open(trace); var function = runtime.compile(module);
             var state = runtime.uploadState(initial); var input = runtime.upload(x.descriptor(), sample)) {
            DeviceState next;
            try (var result = function.execute(state, List.of(input))) {
                assertEquals(0, events.stream().filter(e -> e.phase() == TracePhase.DEVICE_TO_HOST).count(),
                        "State transitions must not read numerical values back automatically");
                next = result.takeState();
            }
            try (next) {
                checkpoint = next.snapshot();
                assertArrayEquals(longs(Long.MIN_VALUE, 21), bytes(checkpoint, "rng/dropout"));
                assertArrayEquals(floats(7.5f), bytes(checkpoint, "stats/running"));
                try (var result = function.execute(next, List.of(input))) {
                    assertEquals(1, result.outputs().size(), "Internal state updates are not user outputs");
                    expectedOutput = result.outputs().getFirst().toHost();
                    expectedGradient = result.gradient(0, 0).toHost();
                    expectedState = result.nextState().snapshot();
                }
            }
            assertArrayEquals(longs(Long.MIN_VALUE, 13), bytes(state.snapshot(), "rng/dropout"));
            assertEquals(1, events.stream().filter(e -> e.phase() == TracePhase.COMPILE).count());
        }
        // Both snapshots remain valid after the entire producing native runtime closes.
        Path file = directory.resolve("model.state");
        Checkpoint.save(file, checkpoint);
        var reordered = new ArrayList<>(schema.entries());
        Collections.reverse(reordered);
        StateSnapshot loaded = Checkpoint.load(file, new StateSchema(reordered));
        assertSnapshot(checkpoint, loaded);
        try (var runtime = XlaBackend.open(); var function = runtime.compile(module);
             var state = runtime.uploadState(loaded); var input = runtime.upload(x.descriptor(), sample);
             var result = function.execute(state, List.of(input))) {
            assertArrayEquals(expectedOutput, result.outputs().getFirst().toHost());
            assertArrayEquals(expectedGradient, result.gradient(0, 0).toHost());
            assertSnapshot(expectedState, result.nextState().snapshot());
            assertArrayEquals(longs(Long.MIN_VALUE, 29), bytes(result.nextState().snapshot(), "rng/dropout"));
            assertArrayEquals(floats(12), bytes(expectedState, "stats/running"));
        }
    }

    @Test
    void aliasedUpdatesAndRetainedOutputsOutliveResultFunctionAndPreviousState() {
        Tensor a = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Tensor b = Tensor.input(a.descriptor()), keep = Tensor.input(a.descriptor());
        Tensor sum = a.add(b);
        var schema = new StateSchema(List.of(new StateEntry("a", StateRole.PARAMETER, a.descriptor()),
                new StateEntry("b", StateRole.PARAMETER, b.descriptor()), new StateEntry("keep", StateRole.BUFFER, keep.descriptor())));
        var module = StableHloLowering.lower(StateCapture.capture(CaptureRequest.forward(List.of(sum, sum))
                        .withInputs(List.of(keep, b, a)), schema, Map.of("a", a, "b", b, "keep", keep), Map.of("a", sum, "b", sum)));
        assertEquals(List.of(sum.descriptor()), module.module().outputs());
        assertEquals(List.of(0, 0, 0, 0), module.module().forwardResults());
        assertEquals(0, module.bindings().get(0).resultIndex().orElseThrow());
        assertEquals(0, module.bindings().get(1).resultIndex().orElseThrow());
        assertTrue(module.bindings().get(2).resultIndex().isEmpty());
        byte[] retainedBits = ints(0x7f812345, 0x80000000);
        try (var runtime = XlaBackend.open(); var function = runtime.compile(module);
             var state = runtime.uploadState(StateSnapshot.of(schema, Map.of("a", floats(1, 2), "b", floats(3, 4), "keep", retainedBits)))) {
            DeviceState next;
            DeviceBuffer output;
            try (var result = function.execute(state, List.of())) {
                assertEquals(2, result.outputs().size());
                assertSame(result.outputs().getFirst(), result.outputs().getLast());
                output = result.outputs().getFirst().retain();
                next = result.takeState();
                assertThrows(IllegalStateException.class, result::takeState);
                state.close();
                function.close();
            }
            try (next; output; var aLease = next.retain("a"); var bLease = next.retain("b"); var kept = next.retain("keep")) {
                assertArrayEquals(floats(4, 6), output.toHost());
                aLease.close();
                assertArrayEquals(floats(4, 6), bLease.toHost());
                next.close();
                assertArrayEquals(floats(4, 6), bLease.toHost());
                assertArrayEquals(floats(4, 6), output.toHost());
                assertArrayEquals(retainedBits, kept.toHost());
                assertThrows(IllegalStateException.class, () -> next.retain("keep"));
            }
        }
    }

    @Test
    void rejectedExecutionCannotPublishNewStateAndLaterValidCallsRecover() {
        Tensor value = Tensor.input(DataType.FLOAT32, Shape.of(3));
        Tensor count = Tensor.input(DataType.INT64, Shape.scalar());
        Tensor index = Tensor.input(DataType.INT32, Shape.of(1));
        var schema = new StateSchema(List.of(new StateEntry("value", StateRole.PARAMETER, value.descriptor()),
                new StateEntry("count", StateRole.BUFFER, count.descriptor())));
        var module = StableHloLowering.lower(StateCapture.capture(CaptureRequest.forward(List.of(value.gather(index, 0)))
                        .withInputs(List.of(count, index, value)), schema, Map.of("value", value, "count", count),
                Map.of("value", value.neg(), "count", count.add(ScalarValue.int64(1)))));
        var snapshot = StateSnapshot.of(schema, Map.of("value", floats(2, 5, 7), "count", longs(7)));
        try (var runtime = XlaBackend.open(); var other = XlaBackend.open(); var function = runtime.compile(module);
             var state = runtime.uploadState(snapshot); var foreign = other.uploadState(snapshot);
             var bad = runtime.upload(index.descriptor(), ints(-1)); var good = runtime.upload(index.descriptor(), ints(1))) {
            assertThrows(IllegalArgumentException.class, () -> function.execute(state, List.of(bad)));
            assertSnapshot(snapshot, state.snapshot());
            assertThrows(IllegalArgumentException.class, () -> function.execute(foreign, List.of(good)));
            var wrongSchema = new StateSchema(List.of(new StateEntry("value", StateRole.BUFFER, value.descriptor()),
                    new StateEntry("count", StateRole.BUFFER, count.descriptor())));
            try (var wrong = runtime.uploadState(StateSnapshot.of(wrongSchema,
                    Map.of("value", floats(2, 5, 7), "count", longs(7))))) {
                assertThrows(IllegalArgumentException.class, () -> function.execute(wrong, List.of(good)));
            }
            try (var result = function.execute(state, List.of(good))) {
                assertArrayEquals(floats(5), result.outputs().getFirst().toHost());
                assertArrayEquals(floats(-2, -5, -7), bytes(result.nextState().snapshot(), "value"));
                assertArrayEquals(longs(8), bytes(result.nextState().snapshot(), "count"));
            }
            assertSnapshot(snapshot, state.snapshot());
        }
    }

    @Test
    void symbolicBatchSpecializationPreservesStateBindingsAndGradientRoles() {
        var batch = new DynamicDimension("batch");
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch));
        Tensor scale = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor y = x.mul(scale);
        var schema = new StateSchema(List.of(new StateEntry("scale", StateRole.PARAMETER, scale.descriptor())));
        var graph = StateCapture.capture(CaptureRequest.withGradients(List.of(y), y.sum(), List.of(scale))
                .withInputs(List.of(scale, x)), schema, Map.of("scale", scale), Map.of("scale", scale.add(ScalarValue.float32(1))));
        var module = StableHloLowering.lower(graph, new ShapeBindings(Map.of(batch, 3L)));
        try (var runtime = XlaBackend.open(); var function = runtime.compile(module);
             var state = runtime.uploadState(schema, Map.of("scale", MemorySegment.ofArray(new float[]{3})));
             var data = runtime.upload(module.module().inputs().get(1), floats(1, 2, 3));
             var result = function.execute(state, List.of(data))) {
            assertArrayEquals(floats(3, 6, 9), result.outputs().getFirst().toHost());
            assertArrayEquals(floats(6), result.gradient(0, 0).toHost());
            assertArrayEquals(floats(4), bytes(result.nextState().snapshot(), "scale"));
            assertArrayEquals(floats(3), bytes(state.snapshot(), "scale"));
        }
    }

    @Test
    void unclaimedStateIsClosedWithResultAndRuntimeCloseInvalidatesClaimedState() throws Exception {
        Tensor value = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("value", StateRole.PARAMETER, value.descriptor())));
        var module = StableHloLowering.lower(StateCapture.capture(CaptureRequest.forward(List.of(value)).withInputs(List.of(value)),
                schema, Map.of("value", value), Map.of()));
        var runtime = XlaBackend.open();
        try (runtime; var function = runtime.compile(module);
             var previous = runtime.uploadState(StateSnapshot.of(schema, Map.of("value", floats(-0.0f))));
             var worker = Executors.newSingleThreadExecutor()) {
            DeviceState abandoned;
            try (var result = worker.submit(() -> function.execute(previous, List.of())).get()) {
                abandoned = result.nextState();
                assertArrayEquals(floats(-0.0f), bytes(abandoned.snapshot(), "value"));
            }
            assertTrue(abandoned.isClosed());
            assertFalse(previous.isClosed());
            try (var result = function.execute(previous, List.of()); var claimed = result.takeState()) {
                runtime.close();
                assertTrue(claimed.isClosed());
                assertTrue(result.isClosed());
                assertTrue(function.isClosed());
                assertThrows(IllegalStateException.class, claimed::snapshot);
                assertThrows(IllegalStateException.class, result::outputs);
                assertThrows(IllegalStateException.class, () -> function.execute(previous, List.of()));
            }
        }
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertArrayEquals(bytes(expected, entry.name()), bytes(actual, entry.name()), entry.name());
    }

    private static byte[] bytes(StateSnapshot snapshot, String name) { return snapshot.data(name).toArray(JAVA_BYTE); }
    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }
    private static byte[] ints(int... values) {
        var bytes = ByteBuffer.allocate(values.length * Integer.BYTES).order(ByteOrder.nativeOrder());
        for (int value : values) bytes.putInt(value);
        return bytes.array();
    }
    private static byte[] longs(long... values) {
        var bytes = ByteBuffer.allocate(values.length * Long.BYTES).order(ByteOrder.nativeOrder());
        for (long value : values) bytes.putLong(value);
        return bytes.array();
    }
}
