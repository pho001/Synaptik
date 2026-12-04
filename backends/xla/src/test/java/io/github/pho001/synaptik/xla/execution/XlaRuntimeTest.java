package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.CompiledFunction;
import io.github.pho001.synaptik.runtime.Program;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.*;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import org.junit.jupiter.api.Test;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.jupiter.api.Assertions.*;

class XlaRuntimeTest {
    @Test
    void liveLeasesShareCodeWhileResidentResultsSurviveFunctionClose() {
        var events = new ArrayList<TraceEvent>();
        StableHloModule module = negation();
        try (var runtime = XlaBackend.open(TraceContext.of(events::add));
             var first = runtime.compile(module);
             var second = runtime.compile(new StableHloModule(module.text(), module.inputs(), module.outputs(),
                     module.forwardResults(), module.gradients(), module.errorResult(), module.runtimeChecks()));
             var input = runtime.upload(module.inputs().getFirst(), floats(2, -3))) {
            assertNotSame(first, second);
            assertArrayEquals(floats(-7, 4), first.run(List.of(floats(7, -4))).getFirst());
            try (var a = first.execute(List.of(input))) {
                first.close();
                try (var b = second.execute(a.outputs())) {
                    assertArrayEquals(floats(2, -3), b.forwardOutputs().getFirst().toHost());
                }
                second.close();
                assertArrayEquals(floats(-2, 3), a.outputs().getFirst().toHost());
                assertArrayEquals(floats(2, -3), input.toHost(), "Execution must not donate inputs");
            }
            try (var third = runtime.compile(module)) {
                assertArrayEquals(floats(-5, -6), third.run(List.of(floats(5, 6))).getFirst());
            }
        }
        var compilations = events.stream().filter(e -> e.phase() == TracePhase.COMPILE)
                .map(e -> (TracePayload.Compilation) e.payload().orElseThrow()).toList();
        assertEquals(List.of(TraceCacheStatus.MISS, TraceCacheStatus.HIT, TraceCacheStatus.MISS),
                compilations.stream().map(TracePayload.Compilation::cacheStatus).toList());
        assertEquals(compilations.get(0).executableId(), compilations.get(1).executableId());
        assertNotEquals(compilations.get(0).executableId(), compilations.get(2).executableId());
        assertEquals(1, compilations.stream().map(TracePayload.Compilation::runtimeId).distinct().count());
    }

    @Test
    void checkedGradientsStayResidentAndRejectedCallsDoNotPoisonLaterRuns() {
        var events = new ArrayList<TraceEvent>();
        TraceContext trace = TraceContext.of(events::add);
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(3));
        Tensor indices = Tensor.input(DataType.INT32, Shape.of(2));
        Tensor selected = x.gather(indices, 0);
        var captured = GraphCapture.capture(CaptureRequest.withGradients(List.of(selected), selected.sum(), List.of(x))
                .withInputs(List.of(x, indices)), trace);
        StableHloModule module = StableHloLowering.lower(captured, trace);
        assertTrue(module.errorResult().isPresent());
        try (var runtime = XlaBackend.open(trace);
             var function = runtime.compile(module);
             var input = runtime.upload(x.descriptor(), floats(2, 5, 7));
             var good = runtime.upload(indices.descriptor(), ints(0, 2));
             var bad = runtime.upload(indices.descriptor(), ints(-1, 2))) {
            assertThrows(IllegalArgumentException.class, () -> function.execute(List.of(input, bad)));
            try (var result = function.execute(List.of(input, good));
                 var next = function.execute(List.of(result.gradient(0, 0), good))) {
                assertEquals(module.outputs().size() - 1, result.outputs().size());
                var transfers = events.stream().filter(e -> e.phase() == TracePhase.DEVICE_TO_HOST).toList();
                assertEquals(3, transfers.size(), "No numerical output may be read back by execute");
                for (var transfer : transfers) {
                    assertEquals(4, ((TracePayload.Transfer) transfer.payload().orElseThrow()).byteCount());
                    assertTrue(transfer.parentOperationId() > 0);
                    var execution = events.stream().filter(e -> e.operationId() == transfer.parentOperationId())
                            .findFirst().orElseThrow();
                    assertEquals(TracePhase.EXECUTE, execution.phase());
                    assertEquals(execution.traceId(), transfer.traceId());
                }
                assertArrayEquals(floats(2, 7), result.forwardOutputs().getFirst().toHost());
                assertArrayEquals(floats(1, 0, 1), result.gradient(0, 0).toHost());
                assertArrayEquals(floats(1, 1), next.forwardOutputs().getFirst().toHost());
                assertArrayEquals(floats(2, 5, 7), input.toHost());
            }
        }
        assertEquals(List.of(TraceOutcome.REJECTED, TraceOutcome.SUCCESS, TraceOutcome.SUCCESS),
                events.stream().filter(e -> e.phase() == TracePhase.EXECUTE).map(TraceEvent::outcome).toList());
        assertEquals(1, events.stream().filter(e -> e.phase() == TracePhase.COMPILE).count());
        assertEquals(1, events.stream().map(TraceEvent::traceId).distinct().count());
    }

    @Test
    void publicationAliasesShareOwnershipAndGradientLookupDoesNotRequireSortedMetadata() {
        StableHloModule base = negation();
        var descriptor = base.outputs().getFirst();
        var module = new StableHloModule(base.text(), base.inputs(), base.outputs(), List.of(0, 0),
                List.of(new Program.GradientResult(7, 8, 0, descriptor),
                        new Program.GradientResult(1, 2, 0, descriptor)),
                base.errorResult(), base.runtimeChecks());
        try (var runtime = XlaBackend.open(); var function = runtime.compile(module);
             var input = runtime.upload(base.inputs().getFirst(), floats(3, 4))) {
            DeviceBuffer borrowed;
            try (var result = function.execute(List.of(input))) {
                borrowed = result.gradient(7, 8);
                assertSame(borrowed, result.gradient(1, 2));
                assertSame(borrowed, result.forwardOutputs().get(0));
                assertSame(borrowed, result.forwardOutputs().get(1));
                assertThrows(IllegalArgumentException.class, () -> result.gradient(0, 0));
                assertArrayEquals(floats(-3, -4), borrowed.toHost());
            }
            assertTrue(borrowed.isClosed());
            assertThrows(IllegalStateException.class, borrowed::toHost);
            borrowed.close();
            assertArrayEquals(floats(3, 4), input.toHost());
        }
    }

    @Test
    void rejectsForeignClosedAndWrongSignatureInputsWithoutBreakingTheExecutable() {
        StableHloModule module = negation();
        try (var runtime = XlaBackend.open(); var other = XlaBackend.open();
             var function = runtime.compile(module);
             var input = runtime.upload(module.inputs().getFirst(), floats(2, 3));
             var foreign = other.upload(module.inputs().getFirst(), floats(4, 5));
             var wrong = runtime.upload(Tensor.input(DataType.INT32, Shape.of(2)).descriptor(), ints(1, 2))) {
            assertThrows(IllegalArgumentException.class, () -> function.execute(List.of(foreign)));
            assertThrows(IllegalArgumentException.class, () -> function.execute(List.of(wrong)));
            assertThrows(IllegalArgumentException.class, () -> function.execute(List.of()));
            foreign.close();
            assertThrows(IllegalStateException.class, foreign::toHost);
            try (var result = function.execute(List.of(input))) {
                assertArrayEquals(floats(-2, -3), result.outputs().getFirst().toHost());
            }
            input.close();
            assertThrows(IllegalStateException.class, () -> function.execute(List.of(input)));
            assertArrayEquals(floats(-8, -9), function.run(List.of(floats(8, 9))).getFirst());
        }
    }

    @Test
    void runtimeCloseInvalidatesUnreleasedChildrenAndEveryCloseRemainsIdempotent() {
        StableHloModule module = negation();
        var runtime = XlaBackend.open();
        var function = runtime.compile(module);
        var input = runtime.upload(module.inputs().getFirst(), floats(1, 2));
        var result = function.execute(List.of(input));
        var output = result.outputs().getFirst();
        runtime.close();
        assertTrue(runtime.isClosed());
        assertTrue(function.isClosed());
        assertTrue(input.isClosed());
        assertTrue(result.isClosed());
        assertTrue(output.isClosed());
        assertThrows(IllegalStateException.class, () -> runtime.compile(module));
        assertThrows(IllegalStateException.class, () -> function.run(List.of(floats(1, 2))));
        assertThrows(IllegalStateException.class, result::outputs);
        assertThrows(IllegalStateException.class, output::toHost);
        assertEquals(module.outputs().getFirst(), output.descriptor());
        result.close();
        input.close();
        function.close();
        runtime.close();
    }

    @Test
    void publicTransfersSupportNativeMemoryAndExecutionFromAnotherJavaThread() throws Exception {
        StableHloModule module = negation();
        try (var runtime = XlaBackend.open(); var function = runtime.compile(module);
             var arena = Arena.ofShared()) {
            MemorySegment host = arena.allocate(8);
            MemorySegment.copy(MemorySegment.ofArray(floats(1, -2)), 0, host, 0, 8);
            try (var input = runtime.upload(module.inputs().getFirst(), host.asReadOnly())) {
                // A completed upload no longer borrows the source bytes.
                host.fill((byte) 0);
                try (var executor = java.util.concurrent.Executors.newSingleThreadExecutor()) {
                    executor.submit(() -> {
                        try (var result = function.execute(List.of(input))) {
                            result.outputs().getFirst().copyTo(host);
                        }
                    }).get();
                }
                assertArrayEquals(floats(-1, 2), host.toArray(java.lang.foreign.ValueLayout.JAVA_BYTE));
                assertArrayEquals(floats(1, -2), input.toHost());
            }
        }
    }

    @Test
    void statusObserversCannotReenterOrCloseTheRuntimeAndChangeCheckedPublication() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(3));
        Tensor indices = Tensor.input(DataType.INT32, Shape.of(2));
        var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(List.of(x.gather(indices, 0)))
                .withInputs(List.of(x, indices))));
        var functionRef = new AtomicReference<CompiledFunction>();
        var runtimeRef = new AtomicReference<DeviceRuntime>();
        var validRef = new AtomicReference<List<DeviceBuffer>>();
        var attempted = new AtomicBoolean();
        var guarded = new AtomicBoolean();
        TraceContext trace = TraceContext.of(event -> {
            if (event.phase() == TracePhase.DEVICE_TO_HOST && event.parentOperationId() > 0
                    && attempted.compareAndSet(false, true)) {
                try (var nested = functionRef.get().execute(validRef.get())) {
                    fail("A callback must not be able to overwrite the shared status scratch");
                } catch (IllegalStateException expected) {
                    guarded.set(true);
                }
                runtimeRef.get().close(); // Rejected and isolated as an observer RuntimeException.
            }
        }, Set.of(TracePhase.EXECUTE, TracePhase.DEVICE_TO_HOST));
        try (var runtime = XlaBackend.open(trace); var function = runtime.compile(module);
             var input = runtime.upload(x.descriptor(), floats(1, 2, 3));
             var good = runtime.upload(indices.descriptor(), ints(0, 2));
             var bad = runtime.upload(indices.descriptor(), ints(-1, 2))) {
            runtimeRef.set(runtime);
            functionRef.set(function);
            validRef.set(List.of(input, good));
            assertThrows(IllegalArgumentException.class, () -> function.execute(List.of(input, bad)));
            assertTrue(attempted.get());
            assertTrue(guarded.get());
            assertFalse(runtime.isClosed());
            try (var result = function.execute(validRef.get())) {
                assertArrayEquals(floats(1, 3), result.outputs().getFirst().toHost());
            }
        }
    }

    private static StableHloModule negation() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(2));
        return StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(List.of(x.neg())).withInputs(List.of(x))));
    }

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
}
