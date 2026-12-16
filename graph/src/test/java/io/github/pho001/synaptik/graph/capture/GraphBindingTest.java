package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;

class GraphBindingTest {
    private static final TensorDescriptor F32 = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
    private static final TensorDescriptor F64 = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());
    private static final ValueId X = new ValueId(0), Y = new ValueId(1), Z = new ValueId(2);

    @Test
    void chainedAliasesShareTheSuppliedExpressionAndItsDerivative() {
        var graph = new Graph(List.of(new GraphValue(X, F32), new GraphValue(Y, F32), new GraphValue(Z, F32)),
                List.of(new GraphNode(new NodeId(0), new GraphOperation.Alias(), List.of(X), List.of(Y)),
                        new GraphNode(new NodeId(1), new GraphOperation.Alias(), List.of(Y), List.of(Z))),
                List.of(X), List.of(Y, Z));
        var source = source(graph);
        var x = Tensor.input(F32);
        var expression = x.mul(x);
        var bound = GraphBinding.bind(source, List.of(expression));
        assertSame(expression, bound.outputs().get(0));
        assertSame(expression, bound.outputs().get(1));
        var captured = GraphCapture.capture(CaptureRequest.withGradients(bound.outputs(), bound.outputs().getLast(), List.of(x)));
        assertEquals(captured.forwardOutputs().getFirst(), captured.forwardOutputs().getLast());
        assertArrayEquals(new double[]{6}, GraphEvaluator.evaluate(captured.graph(), captured.gradients().getFirst().value(),
                Map.of(captured.graph().inputs().getFirst(), new double[]{3})));
        assertThrows(IllegalArgumentException.class, () -> GraphBinding.bind(source, List.of(Tensor.input(F64))));
        assertThrows(IllegalArgumentException.class, () -> GraphBinding.bind(source, List.of()));
    }

    @Test
    void rejectsMalformedAliasAndConditionalBoundaries() {
        assertThrows(IllegalArgumentException.class, () -> new GraphNode(new NodeId(0), new GraphOperation.Alias(),
                List.of(X, Y), List.of(Z)));
        var alias = new GraphNode(new NodeId(0), new GraphOperation.Alias(), List.of(X), List.of(Y));
        assertThrows(IllegalArgumentException.class, () -> new Graph(List.of(new GraphValue(X, F32), new GraphValue(Y, F64)),
                List.of(alias), List.of(X), List.of(Y)));
        var graph = new Graph(List.of(new GraphValue(X, F32)), List.of(), List.of(X), List.of(X));
        var branch = new GraphRegion(graph, List.of(X), List.of());
        var choose = new GraphNode(new NodeId(0), new GraphOperation.If(branch, branch), List.of(X, Y), List.of(Z));
        assertThrows(IllegalArgumentException.class, () -> new Graph(
                List.of(new GraphValue(X, BOOL), new GraphValue(Y, F64), new GraphValue(Z, F32)),
                List.of(choose), List.of(X, Y), List.of(Z)));
        var valid = source(new Graph(List.of(new GraphValue(X, BOOL), new GraphValue(Y, F32), new GraphValue(Z, F32)),
                List.of(choose), List.of(X, Y), List.of(Z)));
        var actual = Tensor.input(F32);
        assertThrows(IllegalArgumentException.class, () -> GraphBinding.bind(valid, List.of(Tensor.input(BOOL), actual)));
        assertSame(actual, GraphBinding.bind(valid, List.of(Tensor.scalar(ScalarValue.bool(true)), actual)).outputs().getFirst());
    }

    @Test
    void replaysFreshAnonymousAxesWithoutReplacingAuthoredDescriptors() {
        var input = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var permutation = input.permute(1, 0);
        var results = List.of(RuntimeShapeOps.shape(input), permutation, RuntimeShapeOps.shape(permutation));
        var captured = GraphCapture.capture(CaptureRequest.forward(results).withInputs(List.of(input)));
        var source = new StatefulGraph(captured, new StateSchema(List.of()), List.of(), results.size());
        var bound = GraphBinding.bind(source, List.of(input));
        assertEquals(results.stream().map(Tensor::descriptor).toList(),
                bound.outputs().stream().map(Tensor::descriptor).toList());
        assertEquals(captured, GraphCapture.capture(CaptureRequest.forward(bound.outputs()).withInputs(List.of(input))));
    }

    @Test
    void neverReplaysTheUntakenBranch() {
        var mode = Tensor.input(BOOL);
        var predicate = Tensor.input(BOOL);
        var argument = Tensor.input(F32);
        var truePredicate = Tensor.input(BOOL);
        var trueArgument = Tensor.input(F32);
        var yes = Tensor.input(F32);
        var no = Tensor.input(F32);
        var nested = If.apply(truePredicate, List.of(trueArgument),
                FunctionBody.recomputing(List.of(yes), List.of(yes.neg())),
                FunctionBody.recomputing(List.of(no), List.of(no)));
        var falsePredicate = Tensor.input(BOOL);
        var falseArgument = Tensor.input(F32);
        var result = If.apply(mode, List.of(predicate, argument),
                FunctionBody.recomputing(List.of(truePredicate, trueArgument), nested),
                FunctionBody.recomputing(List.of(falsePredicate, falseArgument), List.of(falseArgument)));
        var graph = GraphCapture.capture(CaptureRequest.forward(result).withInputs(List.of(mode, predicate, argument))).graph();
        assertSame(argument, GraphBinding.bind(source(graph),
                List.of(Tensor.scalar(ScalarValue.bool(false)), predicate, argument)).outputs().getFirst());
        var failure = assertThrows(IllegalArgumentException.class, () -> GraphBinding.bind(source(graph),
                List.of(Tensor.scalar(ScalarValue.bool(true)), predicate, argument)));
        assertTrue(failure.getMessage().contains("literal If predicate"));
    }

    private static StatefulGraph source(Graph graph) {
        return new StatefulGraph(new CapturedGraph(graph, graph.outputs(), List.of()), new StateSchema(List.of()),
                List.of(), graph.outputs().size());
    }
}
