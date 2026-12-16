package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.specialization.ShapeBindings;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TraceFailure;
import io.github.pho001.synaptik.trace.TraceOutcome;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class LoweringTraceTest {
    @Test
    void oneExplicitContextCorrelatesCaptureSpecializationAndLoweringWithoutChangingAbi() {
        var batch = new DynamicDimension("B");
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(batch));
        CaptureRequest request = CaptureRequest.forward(List.of(x.mul(x))).withInputs(List.of(x));
        var events = new ArrayList<TraceEvent>();
        TraceContext context = TraceContext.of(events::add);
        CapturedGraph captured = GraphCapture.capture(request, context);
        ShapeBindings bindings = new ShapeBindings(Map.of(batch, 3L));
        StableHloModule module = StableHloLowering.lower(captured, bindings, context);
        assertEquals(StableHloLowering.lower(captured, bindings), module);
        assertEquals(Shape.of(3), module.inputs().getFirst().shape());
        assertEquals(module.inputs(), module.outputs());
        assertEquals(List.of(TracePhase.CAPTURE, TracePhase.SPECIALIZE, TracePhase.LOWER),
                events.stream().map(TraceEvent::phase).toList());
        long traceId = events.getFirst().traceId();
        for (int i = 0; i < events.size(); i++) {
            TraceEvent event = events.get(i);
            assertEquals(traceId, event.traceId());
            assertEquals(i + 1L, event.operationId());
            assertEquals(TraceOutcome.SUCCESS, event.outcome());
            assertEquals(new TracePayload.Graph(1, 1, 1), event.payload().orElseThrow());
            assertTrue(event.failure().isEmpty());
            assertTrue(event.elapsedNanos() >= 0);
            if (i > 0) {
                TraceEvent previous = events.get(i - 1);
                assertTrue(event.startedNanos() - previous.startedNanos() >= previous.elapsedNanos());
            }
        }
        assertSame(batch, captured.graph().value(captured.graph().inputs().getFirst()).descriptor().shape().dimension(0));
    }

    @Test
    void excludedPhasesAndFailingObserversDoNotChangeRealLoweringResults() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(2));
        CapturedGraph captured = GraphCapture.capture(List.of(x.neg()));
        StableHloModule expected = StableHloLowering.lower(captured);
        var events = new ArrayList<TraceEvent>();
        StableHloModule actual = StableHloLowering.lower(captured, TraceContext.of(event -> {
            events.add(event);
            throw new IllegalStateException("observer");
        }, Set.of(TracePhase.LOWER)));
        assertEquals(expected, actual);
        assertEquals(1, events.size());
        assertEquals(TracePhase.LOWER, events.getFirst().phase());
        assertEquals(1, events.getFirst().operationId());
        assertEquals(expected, StableHloLowering.lower(captured,
                TraceContext.of(event -> fail("excluded phase was emitted"), Set.of(TracePhase.EXECUTE))));
    }

    @Test
    void unresolvedShapesFailSpecializationWithoutStartingLoweringOrReplacingTheFailure() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(new DynamicDimension("unbound")));
        CapturedGraph captured = GraphCapture.capture(List.of(x.neg()));
        IllegalArgumentException expected = assertThrows(IllegalArgumentException.class,
                () -> StableHloLowering.lower(captured));
        var events = new ArrayList<TraceEvent>();
        IllegalArgumentException failure = assertThrows(IllegalArgumentException.class,
                () -> StableHloLowering.lower(captured, TraceContext.of(event -> {
                    events.add(event);
                    throw new IllegalStateException("observer");
                })));
        assertEquals(expected.getMessage(), failure.getMessage());
        assertEquals(1, events.size());
        assertFailure(events.getFirst(), TracePhase.SPECIALIZE, failure);
    }

    @Test
    void invalidRowContributionFailsLoweringAfterSuccessfulSpecialization() {
        // The graph IR accepts the interface, but LOWER must reject cross-row carry mixing.
        Tensor h = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor step = Tensor.input(h.descriptor());
        CapturedGraph body = GraphCapture.capture(CaptureRequest.forward(List.of(h.sum(0).expand(2)))
                .withInputs(List.of(h, step)));
        var region = new GraphRegion(body.graph(), body.forwardOutputs(), List.of());
        var scan = new GraphOperation.Scan(region, 1, 1, 0, 0, false, true, 1,
                List.of(OptionalInt.of(0)), Optional.empty());
        List<GraphValue> values = List.of(
                new GraphValue(new ValueId(0), h.descriptor()),
                new GraphValue(new ValueId(1), new TensorDescriptor(DataType.FLOAT64, Shape.of(3, 2))),
                new GraphValue(new ValueId(2), new TensorDescriptor(DataType.INT64, Shape.of(2))),
                new GraphValue(new ValueId(3), h.descriptor()));
        var graph = new Graph(values, List.of(new GraphNode(new NodeId(0), scan,
                List.of(new ValueId(0), new ValueId(1), new ValueId(2)), List.of(new ValueId(3)))),
                List.of(new ValueId(0), new ValueId(1), new ValueId(2)), List.of(new ValueId(3)));
        var captured = new CapturedGraph(graph, graph.outputs(), List.of());
        var events = new ArrayList<TraceEvent>();
        IllegalArgumentException failure = assertThrows(IllegalArgumentException.class,
                () -> StableHloLowering.lower(captured, TraceContext.of(events::add)));
        assertEquals(List.of(TracePhase.SPECIALIZE, TracePhase.LOWER), events.stream().map(TraceEvent::phase).toList());
        assertEquals(TraceOutcome.SUCCESS, events.getFirst().outcome());
        assertFailure(events.getLast(), TracePhase.LOWER, failure);
    }

    @Test
    void fatalObserverErrorsPropagateWithoutBeingAttributedToTheNextStage() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.scalar());
        CapturedGraph captured = GraphCapture.capture(List.of(x.neg()));
        var events = new ArrayList<TraceEvent>();
        AssertionError fatal = new AssertionError("fatal observer");
        assertSame(fatal, assertThrows(AssertionError.class,
                () -> StableHloLowering.lower(captured, TraceContext.of(event -> {
                    events.add(event);
                    throw fatal;
                }))));
        assertEquals(1, events.size());
        assertEquals(TracePhase.SPECIALIZE, events.getFirst().phase());
        assertEquals(TraceOutcome.SUCCESS, events.getFirst().outcome());
    }

    private static void assertFailure(TraceEvent event, TracePhase phase, Throwable failure) {
        assertEquals(phase, event.phase());
        assertEquals(TraceOutcome.FAILURE, event.outcome());
        assertTrue(event.payload().isEmpty());
        assertEquals(new TraceFailure(failure.getClass().getName(), failure.getMessage()), event.failure().orElseThrow());
    }
}
