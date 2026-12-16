package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class GraphCaptureTest {
    @Test
    void publishesRequestedGradientsInTargetOrderAndSharesAliasedResults() {
        Tensor x = scalar(), y = scalar();
        Tensor loss = x.add(y);
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(loss, List.of(y, x)));
        assertEquals(2, captured.gradients().size());
        var first = captured.gradients().get(0);
        var second = captured.gradients().get(1);
        assertEquals(first.value(), second.value());
        assertEquals(0, first.targetIndex());
        assertEquals(1, second.targetIndex());
        assertEquals(Optional.of(captured.graph().inputs().get(1)), first.primal());
        assertEquals(Optional.of(captured.graph().inputs().get(0)), second.primal());
        assertEquals(List.of(captured.forwardOutputs().getFirst(), first.value()), captured.graph().outputs());
    }

    @Test
    void preparedResultsReuseTheExactPublishedDerivativeRatherThanRerunningBackward() {
        Tensor x = scalar();
        var prepared = x.backward();
        Tensor derivative = prepared.get(x);
        CapturedGraph captured = GraphCapture.capture(
                CaptureRequest.fromGradients(List.of(derivative), prepared, List.of(x)));
        assertEquals(List.of(captured.gradients().getFirst().value()), captured.forwardOutputs());
        assertEquals(captured.forwardOutputs(), captured.graph().outputs());
        assertTrue(captured.graph().inputs().isEmpty());
        assertTrue(captured.gradients().getFirst().primal().isEmpty());
    }

    @Test
    void disconnectedTargetsPublishTypedZeroWithoutBecomingDataInputs() {
        Tensor x = scalar();
        Tensor disconnected = Tensor.input(DataType.FLOAT32, Shape.of(3));
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(x.mul(x), List.of(disconnected)));
        assertEquals(1, captured.graph().inputs().size());
        var publication = captured.gradients().getFirst();
        assertTrue(publication.primal().isEmpty());
        assertEquals(disconnected.descriptor(), captured.graph().value(publication.value()).descriptor());
        assertTrue(captured.graph().nodes().stream().anyMatch(node -> node.outputs().contains(publication.value())
                && node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof Operation.Full full
                && full.value().equals(ScalarValue.float32(0))));
    }

    @Test
    void gradientOnlyCaptureDoesNotRetainAnUnneededLossOrDisconnectedTarget() {
        Tensor x = scalar(), disconnected = scalar();
        CapturedGraph captured = GraphCapture.capture(
                CaptureRequest.withGradients(List.of(), x.mul(x), List.of(disconnected)));
        assertTrue(captured.forwardOutputs().isEmpty());
        assertTrue(captured.graph().inputs().isEmpty());
        assertEquals(List.of(captured.gradients().getFirst().value()), captured.graph().outputs());
        assertArrayEquals(new double[]{0}, GraphEvaluator.evaluate(captured.graph(),
                captured.gradients().getFirst().value(), Map.of()));
    }

    @Test
    void repeatedAutomaticSelectionsShareOneMaterializedDisconnectedDerivative() {
        Tensor x = scalar(), disconnected = scalar();
        Tensor loss = x.mul(x);
        CapturedGraph captured = GraphCapture.capture(new CaptureRequest(List.of(loss), List.of(
                new GradientRequest.Automatic(loss, List.of(disconnected)),
                new GradientRequest.Automatic(loss, List.of(disconnected))), Optional.empty()));
        assertEquals(List.of(0, 1), captured.gradients().stream().map(GradientPublication::requestIndex).toList());
        assertEquals(captured.gradients().get(0).value(), captured.gradients().get(1).value());
        assertEquals(2, captured.graph().outputs().size());
    }

    @Test
    void preservesExplicitInputBindingOrderIncludingUnusedDeclarations() {
        Tensor left = scalar(), right = scalar();
        Tensor unused = Tensor.input(DataType.INT64, Shape.of(2));
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.forward(List.of(left.sub(right)))
                .withInputs(List.of(unused, right, left)));
        var inputs = captured.graph().inputs();
        assertEquals(unused.descriptor(), captured.graph().value(inputs.get(0)).descriptor());
        assertEquals(List.of(inputs.get(2), inputs.get(1)), captured.graph().nodes().getFirst().inputs());
        assertArrayEquals(new double[]{5}, GraphEvaluator.evaluate(captured.graph(),
                captured.forwardOutputs().getFirst(), Map.of(inputs.get(1), new double[]{2}, inputs.get(2), new double[]{7})));
    }

    @Test
    void rejectsMissingOrInvalidInputDeclarationsAndAmbiguousTargetSelections() {
        Tensor x = scalar(), y = scalar();
        Tensor loss = x.add(y);
        assertThrows(IllegalArgumentException.class,
                () -> GraphCapture.capture(CaptureRequest.forward(List.of(loss)).withInputs(List.of(x))));
        assertThrows(IllegalArgumentException.class,
                () -> CaptureRequest.forward(List.of(loss)).withInputs(List.of(loss)));
        assertThrows(IllegalArgumentException.class,
                () -> CaptureRequest.forward(List.of(loss)).withInputs(List.of(x, x)));
        assertThrows(IllegalArgumentException.class, () -> CaptureRequest.withGradients(loss, List.of(x, x)));
        assertThrows(IllegalArgumentException.class,
                () -> CaptureRequest.withGradients(Tensor.input(DataType.FLOAT64, Shape.of(2)), List.of(x)));
        assertThrows(IllegalArgumentException.class,
                () -> CaptureRequest.withGradients(loss, List.of(Tensor.input(DataType.INT64, Shape.scalar()))));
        assertThrows(IllegalArgumentException.class, () -> CaptureRequest.forward(List.of()));
    }

    @Test
    void repeatedForwardRolesKeepOrderWithoutRepeatingPhysicalBoundaries() {
        Tensor x = scalar(), y = x.neg();
        var outputs = List.of(y, x, y);
        var forward = GraphCapture.capture(CaptureRequest.forward(outputs));
        assertEquals(List.of(forward.graph().outputs().get(0), forward.graph().outputs().get(1),
                forward.graph().outputs().get(0)), forward.forwardOutputs());
        assertEquals(2, forward.graph().outputs().size());
        var withGradient = GraphCapture.capture(CaptureRequest.withGradients(outputs, y, List.of(x)));
        assertEquals(forward.forwardOutputs(), withGradient.forwardOutputs());
        assertEquals(3, withGradient.graph().outputs().size());
    }

    @Test
    void targetAndUnusedInputDeclarationsCannotEscapeNestedScopes() {
        Tensor actual = scalar(), t = scalar(), f = scalar();
        Tensor predicate = Tensor.input(DataType.BOOL, Shape.scalar());
        Tensor loss = If.apply(predicate, List.of(actual),
                new FunctionBody(List.of(t), List.of(t.mul(t))),
                new FunctionBody(List.of(f), List.of(f.neg()))).getFirst();
        assertThrows(IllegalArgumentException.class,
                () -> GraphCapture.capture(CaptureRequest.withGradients(loss, List.of(t))));
        assertThrows(IllegalArgumentException.class,
                () -> GraphCapture.capture(CaptureRequest.forward(List.of(loss)).withInputs(List.of(actual, predicate, t))));
    }

    @Test
    void capturesArbitraryPreparedDerivativeStagesWithoutASecondOrderLimit() {
        Tensor x = scalar();
        Tensor loss = x.mul(x).mul(x);
        var first = loss.backward();
        var second = first.get(x).backward();
        var third = second.get(x).backward();
        CapturedGraph captured = GraphCapture.capture(new CaptureRequest(List.of(loss), List.of(
                new GradientRequest.Prepared(first, List.of(x)),
                new GradientRequest.Prepared(second, List.of(x)),
                new GradientRequest.Prepared(third, List.of(x))), Optional.empty()));
        assertEquals(List.of(0, 1, 2), captured.gradients().stream().map(GradientPublication::requestIndex).toList());
        Map<ValueId, double[]> inputs = Map.of(captured.graph().inputs().getFirst(), new double[]{2});
        double[] expected = {12, 12, 6};
        for (int i = 0; i < expected.length; i++) {
            assertArrayEquals(new double[]{expected[i]}, GraphEvaluator.evaluate(captured.graph(),
                    captured.gradients().get(i).value(), inputs), 1e-12);
        }
    }

    @Test
    void rejectsDanglingMistypedOrMisorderedPublicationBindings() {
        Tensor x = scalar();
        CapturedGraph captured = GraphCapture.capture(CaptureRequest.withGradients(x.mul(x), List.of(x)));
        var graph = captured.graph();
        var publication = captured.gradients().getFirst();
        assertThrows(IllegalArgumentException.class, () -> new CapturedGraph(graph, captured.forwardOutputs(), List.of(
                new GradientPublication(0, 0, publication.targetDescriptor(), publication.primal(),
                        new ValueId(graph.values().size())))));
        assertThrows(IllegalArgumentException.class, () -> new CapturedGraph(graph, captured.forwardOutputs(), List.of(
                new GradientPublication(0, 0, new TensorDescriptor(DataType.FLOAT32, Shape.scalar()),
                        Optional.empty(), publication.value()))));
        assertThrows(IllegalArgumentException.class, () -> new CapturedGraph(graph, captured.forwardOutputs(), List.of(
                new GradientPublication(2, 0, publication.targetDescriptor(), publication.primal(), publication.value()))));
        assertThrows(IllegalArgumentException.class, () -> new CapturedGraph(graph, captured.forwardOutputs(), List.of(
                new GradientPublication(0, 1, publication.targetDescriptor(), publication.primal(), publication.value()))));
        assertThrows(IllegalArgumentException.class, () -> new CapturedGraph(graph,
                List.of(publication.value(), captured.forwardOutputs().getFirst()), captured.gradients()));
        assertThrows(IllegalArgumentException.class, () -> new CapturedGraph(graph, captured.forwardOutputs(), List.of()));
    }

    private static Tensor scalar() {
        return Tensor.input(DataType.FLOAT64, Shape.scalar());
    }
}
