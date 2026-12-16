package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GradientRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceCacheStatus;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class StableHloPhysicalProgramTest {
    private static final long RETAINED = 9_007_199_254_740_993L;

    @Test void coldLoweringSharesForwardAndUpdateSlotsButNotTheErrorStatus() {
        var graph = transition();
        var stateful = StableHloLowering.lower(graph);
        var module = stateful.module();
        assertEquals(StableHloTarget.PORTABLE, module.target());
        assertEquals(3, stateful.forwardOutputCount());
        var publications = module.forwardResults();
        assertEquals(4, publications.size());
        assertEquals(publications.getFirst(), publications.get(2));
        assertEquals(publications.getFirst(), publications.get(3));
        assertNotEquals(publications.getFirst(), publications.get(1));
        int update = stateful.bindings().get(graph.schema().indexOf("previous")).resultIndex().orElseThrow();
        assertEquals(publications.getFirst().intValue(), update);
        assertTrue(stateful.bindings().get(graph.schema().indexOf("retained")).resultIndex().isEmpty());
        int error = module.errorResult().orElseThrow();
        assertEquals(5, error, "two forward values, three gradients, then the private status");
        assertEquals(6, module.outputs().size());
        assertFalse(publications.contains(error));
        assertTrue(module.gradients().stream().noneMatch(gradient -> gradient.resultIndex() == error));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void compatibleLiveLeasesReuseCodeAndCheckedFailureLeavesThePriorStateUsable(String provider) {
        var graph = transition();
        var start = StateSnapshot.copyOf(graph.schema(), Map.of("previous", HostValue.floats(Shape.scalar(), 2).data(),
                "retained", HostValue.longs(Shape.scalar(), RETAINED).data()));
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider), TraceContext.of(events::add))) {
            var program = StableHloLowering.lower(graph, ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled());
            // Compile detached equal code rather than the same Java object twice.
            var equivalent = StableHloLowering.lower(graph, ShapeBindings.empty(), runtime.device().target(), TraceContext.disabled());
            try (var function = runtime.compile(program); var duplicate = runtime.compile(equivalent);
                 var previous = runtime.uploadState(start);
                 var x = upload(runtime, HostValue.floats(Shape.scalar(), 3));
                 var table = upload(runtime, HostValue.floats(Shape.of(2), 3, 7));
                 var bad = upload(runtime, HostValue.longs(Shape.of(1), 2));
                 var good = upload(runtime, HostValue.longs(Shape.of(1), 1))) {
                var compilations = events.stream().filter(event -> event.phase() == TracePhase.COMPILE)
                        .map(event -> event.payload().orElseThrow()).map(TracePayload.Compilation.class::cast).toList();
                assertEquals(List.of(TraceCacheStatus.MISS, TraceCacheStatus.HIT), compilations.stream()
                        .map(TracePayload.Compilation::cacheStatus).toList());
                assertEquals(compilations.getFirst().executableId(), compilations.getLast().executableId());

                assertThrows(IllegalArgumentException.class, () -> function.execute(previous, List.of(x, table, bad)));
                assertUnchanged(start, previous.snapshot());
                try (var result = duplicate.execute(previous, List.of(x, table, good))) {
                    var outputs = result.outputs();
                    assertEquals(3, outputs.size());
                    assertArrayEquals(new float[]{24}, floatValues(outputs.getFirst()));
                    assertArrayEquals(new long[]{RETAINED}, HostValue.copyOf(outputs.get(1).descriptor(), outputs.get(1).toHost()).toLongArray());
                    assertArrayEquals(new float[]{24}, floatValues(outputs.getLast()));
                    assertArrayEquals(new float[]{5}, floatValues(result.gradient(0, 0)));
                    assertArrayEquals(new float[]{1}, floatValues(result.gradient(0, 1)));
                    assertArrayEquals(new float[]{48}, floatValues(result.gradient(1, 0)));
                    var next = result.nextState().snapshot();
                    assertEquals(-1L, next.data("previous").mismatch(HostValue.floats(Shape.scalar(), 24).data()));
                    assertEquals(-1L, next.data("retained").mismatch(start.data("retained")));
                }
                assertUnchanged(start, previous.snapshot());
            }
        }
    }

    private static StatefulGraph transition() {
        var x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var table = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var index = Tensor.input(DataType.INT64, Shape.of(1));
        var previous = Tensor.input(x.descriptor());
        var retained = Tensor.input(DataType.INT64, Shape.scalar());
        var next = previous.add(x.mul(Tensor.scalar(ScalarValue.float32(5)))).add(table.gather(index, 0).sum());
        var gradientRequests = List.<GradientRequest>of(new GradientRequest.Automatic(next, List.of(x, previous)),
                new GradientRequest.Automatic(next.mul(next), List.of(previous)));
        var request = new CaptureRequest(List.of(next, retained, next), gradientRequests,
                Optional.of(List.of(x, table, index, previous, retained)));
        var schema = new StateSchema(List.of(new StateEntry("previous", StateRole.BUFFER, previous.descriptor()),
                new StateEntry("retained", StateRole.BUFFER, retained.descriptor())));
        return StateCapture.capture(request, schema, Map.of("previous", previous, "retained", retained), Map.of("previous", next));
    }

    private static DeviceBuffer upload(DeviceRuntime runtime, HostValue value) {
        return runtime.upload(value.descriptor(), value.data());
    }

    private static void assertUnchanged(StateSnapshot expected, StateSnapshot actual) {
        for (var entry : expected.schema().entries()) {
            assertEquals(-1L, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
        }
    }

    private static float[] floatValues(DeviceBuffer value) {
        return HostValue.copyOf(value.descriptor(), value.toHost()).toFloatArray();
    }
}
