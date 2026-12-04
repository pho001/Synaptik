package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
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
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class GraphCaptureTraceTest {
    @Test
    void captureIncludesAutomaticDerivativesWithoutChangingGraphIdentities() {
        Tensor x = scalar();
        CaptureRequest request = CaptureRequest.withGradients(x.mul(x), List.of(x)).withInputs(List.of(x));
        var events = new ArrayList<TraceEvent>();
        CapturedGraph captured = GraphCapture.capture(request, TraceContext.of(events::add));
        CapturedGraph plain = GraphCapture.capture(request);
        assertEquals(plain, captured);
        assertEquals(1, events.size());
        TraceEvent event = events.getFirst();
        assertEquals(TracePhase.CAPTURE, event.phase());
        assertEquals(TraceOutcome.SUCCESS, event.outcome());
        assertEquals(new TracePayload.Graph(captured.graph().inputs().size(), captured.graph().nodes().size(), 2),
                event.payload().orElseThrow());
        assertTrue(event.failure().isEmpty());
        var inputs = Map.of(captured.graph().inputs().getFirst(), new double[]{3});
        assertArrayEquals(new double[]{9}, GraphEvaluator.evaluate(captured.graph(),
                captured.forwardOutputs().getFirst(), inputs));
        assertArrayEquals(new double[]{6}, GraphEvaluator.evaluate(captured.graph(),
                captured.gradients().getFirst().value(), inputs));
    }

    @Test
    void diagnosticSinkFailureAndFilteringDoNotChangeCapturedNumerics() {
        Tensor x = scalar();
        List<Tensor> outputs = List.of(x.mul(x));
        CapturedGraph captured = GraphCapture.capture(outputs,
                TraceContext.of(event -> { throw new IllegalStateException("sink"); }));
        assertArrayEquals(new double[]{16}, GraphEvaluator.evaluate(captured.graph(),
                captured.forwardOutputs().getFirst(), Map.of(captured.graph().inputs().getFirst(), new double[]{4})));
        var events = new ArrayList<TraceEvent>();
        CapturedGraph filtered = GraphCapture.capture(outputs, TraceContext.of(events::add, Set.of(TracePhase.LOWER)));
        assertEquals(captured, filtered);
        assertTrue(events.isEmpty());
        AssertionError fatal = new AssertionError("fatal sink");
        assertSame(fatal, assertThrows(AssertionError.class, () -> GraphCapture.capture(outputs,
                TraceContext.of(event -> { throw fatal; }))));
    }

    @Test
    void dynamicWhileDerivativesAreCapturedAndTracedAsSuccessfulWork() {
        Tensor x = scalar(), conditionFormal = scalar(), bodyFormal = scalar();
        var condition = new FunctionBody(List.of(conditionFormal), List.of(Tensor.scalar(ScalarValue.bool(false))));
        var body = new FunctionBody(List.of(bodyFormal), List.of(bodyFormal.mul(bodyFormal)));
        Tensor loss = While.apply(List.of(x), condition, body).getFirst();
        var events = new ArrayList<TraceEvent>();
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(loss, List.of(x)).withInputs(List.of(x)),
                TraceContext.of(events::add));
        assertArrayEquals(new double[] {1}, GraphEvaluator.evaluate(captured.graph(),
                captured.gradients().getFirst().value(), Map.of(captured.graph().inputs().getFirst(), new double[] {3})));
        assertEquals(1, events.size());
        assertEquals(TraceOutcome.SUCCESS, events.getFirst().outcome());
    }

    @Test
    void captureFailuresRemainOriginalFailuresWhenTheObserverAlsoThrows() {
        Tensor x = scalar();
        CaptureRequest request = CaptureRequest.withGradients(x.mul(x), List.of(x)).withInputs(List.of());
        IllegalArgumentException expected = assertThrows(IllegalArgumentException.class,
                () -> GraphCapture.capture(request));
        var events = new ArrayList<TraceEvent>();
        IllegalArgumentException actual = assertThrows(IllegalArgumentException.class,
                () -> GraphCapture.capture(request, TraceContext.of(event -> {
                    events.add(event);
                    throw new IllegalStateException("observer must not replace AD error");
                })));
        assertEquals(expected.getMessage(), actual.getMessage());
        assertEquals(1, events.size());
        TraceEvent event = events.getFirst();
        assertEquals(TracePhase.CAPTURE, event.phase());
        assertEquals(TraceOutcome.FAILURE, event.outcome());
        assertTrue(event.payload().isEmpty());
        assertEquals(new TraceFailure(actual.getClass().getName(), actual.getMessage()), event.failure().orElseThrow());
    }

    private static Tensor scalar() {
        return Tensor.input(DataType.FLOAT64, Shape.scalar());
    }
}
