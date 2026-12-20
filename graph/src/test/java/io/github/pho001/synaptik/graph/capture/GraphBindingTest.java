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
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

import java.util.List;
import java.util.Map;
import java.util.function.UnaryOperator;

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
        var values = GraphBinding.values(graph, List.of(expression));
        assertEquals(List.of(expression, expression, expression), values);
        assertSame(values.get(X.value()), values.get(Y.value()));
        assertThrows(UnsupportedOperationException.class, values::clear);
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
        assertThrows(IllegalArgumentException.class, () -> GraphBinding.bind(valid, List.of(Tensor.input(F32), actual)));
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
    void bindsSymbolicBranchesAndDifferentiatesOnlyTheSelectedPath() {
        var predicate = Tensor.input(BOOL);
        var x = Tensor.input(F32);
        var y = Tensor.input(F32);
        var trueX = Tensor.input(F32);
        var trueY = Tensor.input(F32);
        var falseX = Tensor.input(F32);
        var falseY = Tensor.input(F32);
        var inputs = List.of(predicate, x, y);
        var conditional = If.apply(predicate, List.of(x, y),
                FunctionBody.recomputing(List.of(trueX, trueY), List.of(trueX.mul(trueX))),
                FunctionBody.recomputing(List.of(falseX, falseY), List.of(falseY.mul(falseY).mul(falseY))));
        var authored = GraphCapture.capture(CaptureRequest.forward(conditional).withInputs(inputs)).graph();
        var bound = GraphBinding.bind(source(authored), inputs).outputs().getFirst();
        var captured = GraphCapture.capture(CaptureRequest.withGradients(bound, List.of(x, y)).withInputs(inputs));
        var graph = captured.graph();
        var result = captured.forwardOutputs().getFirst();
        var dx = captured.gradients().get(0).value();
        var dy = captured.gradients().get(1).value();

        var selectedTrue = Map.of(graph.inputs().get(0), new double[]{1}, graph.inputs().get(1), new double[]{3});
        assertArrayEquals(new double[]{9}, GraphEvaluator.evaluate(graph, result, selectedTrue));
        assertArrayEquals(new double[]{6}, GraphEvaluator.evaluate(graph, dx, selectedTrue));
        assertArrayEquals(new double[]{0}, GraphEvaluator.evaluate(graph, dy, selectedTrue));

        var selectedFalse = Map.of(graph.inputs().get(0), new double[]{0}, graph.inputs().get(2), new double[]{2});
        assertArrayEquals(new double[]{8}, GraphEvaluator.evaluate(graph, result, selectedFalse));
        assertArrayEquals(new double[]{0}, GraphEvaluator.evaluate(graph, dx, selectedFalse));
        assertArrayEquals(new double[]{12}, GraphEvaluator.evaluate(graph, dy, selectedFalse));
    }

    @ParameterizedTest
    @CsvSource({"8000,16", "128,128"})
    void bindsDeepDynamicBranchesWithoutRecursiveReplay(int depth, int visibleDepth) {
        var result = new ValueId(3);
        var inputs = List.of(X, Y, Z);
        var formals = List.of(new GraphValue(X, BOOL), new GraphValue(Y, F32), new GraphValue(Z, F32));
        var values = List.of(formals.get(0), formals.get(1), formals.get(2), new GraphValue(result, F32));
        var first = new GraphRegion(new Graph(formals, List.of(), inputs, List.of(Y)), List.of(Y), List.of());
        var second = new GraphRegion(new Graph(formals, List.of(), inputs, List.of(Z)), List.of(Z), List.of());
        var branch = first;
        for (int layer = 0; layer < depth; layer++) {
            boolean visible = layer >= depth - visibleDepth;
            var operation = visible || layer % 2 == 0 ? new GraphOperation.If(branch, second)
                    : new GraphOperation.If(first, branch);
            var node = new GraphNode(new NodeId(0), operation, List.of(X, X, Y, Z), List.of(result));
            // Binding replays all authored nodes, even below the visible route. Publishing a
            // formal there keeps lexical validation from rescanning the whole tree at every level.
            var outputs = List.of(visible ? result : Y);
            branch = new GraphRegion(new Graph(values, List.of(node), inputs, outputs), outputs, List.of());
        }
        var root = new GraphNode(new NodeId(0), new GraphOperation.If(branch, second),
                List.of(X, X, Y, Z), List.of(result));
        var graph = new Graph(values, List.of(root), inputs, List.of(result));
        var actuals = List.of(Tensor.input(BOOL), Tensor.input(F32), Tensor.input(F32));
        var bound = GraphBinding.bind(source(graph), actuals).outputs().getFirst();

        var current = bound;
        for (int layer = 0; layer <= visibleDepth; layer++) {
            var conditional = assertInstanceOf(StructuredOperation.If.class,
                    current.provenance().orElseThrow().producer().operation());
            assertSame(conditional.whenFalse().formals().get(2), conditional.whenFalse().outputs().getFirst());
            assertNotSame(conditional.whenTrue().formals().getFirst(), conditional.whenFalse().formals().getFirst());
            current = conditional.whenTrue().outputs().getFirst();
            if (layer == visibleDepth) assertSame(conditional.whenTrue().formals().get(1), current);
        }

        var replay = GraphCapture.capture(CaptureRequest.forward(List.of(bound)).withInputs(actuals));
        var output = replay.forwardOutputs().getFirst();
        assertArrayEquals(new double[]{3}, GraphEvaluator.evaluate(replay.graph(), output,
                Map.of(X, new double[]{1}, Y, new double[]{3})));
        assertArrayEquals(new double[]{7}, GraphEvaluator.evaluate(replay.graph(), output,
                Map.of(X, new double[]{0}, Z, new double[]{7})));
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
                new FunctionBody(List.of(yes), List.of(yes.neg())),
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
        assertTrue(failure.getMessage().contains("no retained residuals"));

        var outer = Tensor.input(BOOL);
        var actualMode = Tensor.input(BOOL);
        var actualPredicate = Tensor.input(BOOL);
        var actualArgument = Tensor.input(F32);
        var outerFalseArgument = Tensor.input(F32);
        var wrapped = If.apply(outer, List.of(actualMode, actualPredicate, actualArgument),
                FunctionBody.recomputing(List.of(mode, predicate, argument), result),
                FunctionBody.recomputing(List.of(Tensor.input(BOOL), Tensor.input(BOOL), outerFalseArgument),
                        List.of(outerFalseArgument)));
        var wrappedGraph = GraphCapture.capture(CaptureRequest.forward(wrapped)
                .withInputs(List.of(outer, actualMode, actualPredicate, actualArgument))).graph();
        var bound = GraphBinding.bind(source(wrappedGraph),
                List.of(outer, Tensor.scalar(ScalarValue.bool(false)), actualPredicate, actualArgument)).outputs().getFirst();
        var boundIf = assertInstanceOf(StructuredOperation.If.class,
                bound.provenance().orElseThrow().producer().operation());
        assertSame(boundIf.whenTrue().formals().getLast(), boundIf.whenTrue().outputs().getFirst());
    }

    @ParameterizedTest
    @CsvSource({"2,2", "3,5", "9,11"})
    void bindsPretestLoopUsingLatestCarryAndUnchangedInvariants(double limit, double expected) {
        var c = Tensor.input(F32);
        var cLimit = Tensor.input(F32);
        var condition = FunctionBody.recomputing(List.of(c, cLimit, Tensor.input(F32)), List.of(c.lessThan(cLimit)));
        var b = Tensor.input(F32);
        var bStep = Tensor.input(F32);
        var body = FunctionBody.recomputing(List.of(b, Tensor.input(F32), bStep), List.of(b.add(bStep)));
        var actuals = List.of(Tensor.input(F32), Tensor.input(F32), Tensor.input(F32));
        var loop = While.apply(actuals.subList(0, 1), actuals.subList(1, 3), condition, body);
        var authored = GraphCapture.capture(CaptureRequest.forward(loop).withInputs(actuals)).graph();

        var bound = GraphBinding.bind(source(authored), actuals);
        var replay = GraphCapture.capture(CaptureRequest.forward(bound.outputs()).withInputs(actuals));
        // A false initial pre-test must not demand the body-only step.
        var bindings = limit == 2 ? Map.of(X, new double[]{2}, Y, new double[]{limit})
                : Map.of(X, new double[]{2}, Y, new double[]{limit}, Z, new double[]{3});
        assertArrayEquals(new double[]{expected},
                GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().getFirst(), bindings));
    }

    @Test
    void specializesLiteralBooleanInvariantButNotChangingBooleanCarry() {
        var c = Tensor.input(F32);
        var cFlag = Tensor.input(BOOL);
        var keepGoing = If.apply(cFlag, List.of(c),
                scalarBody(x -> x.lessThan(Tensor.scalar(ScalarValue.float32(4)))),
                scalarBody(x -> x.lessThan(Tensor.scalar(ScalarValue.float32(2)))));
        var condition = FunctionBody.recomputing(List.of(c, cFlag, Tensor.input(BOOL)), keepGoing);

        var b = Tensor.input(F32);
        var bFlag = Tensor.input(BOOL);
        var mode = Tensor.input(BOOL);
        var value = Tensor.input(F32);
        var flag = Tensor.input(BOOL);
        var increment = If.apply(flag, List.of(value), scalarBody(x -> x.add(ScalarValue.float32(1))),
                scalarBody(x -> x.add(ScalarValue.float32(2))));

        // Binding must skip the residual-bearing If under the untaken invariant-mode branch.
        var rejectedValue = Tensor.input(F32);
        var rejectedFlag = Tensor.input(BOOL);
        var residualInput = Tensor.input(F32);
        var rejected = If.apply(rejectedFlag, List.of(rejectedValue),
                new FunctionBody(List.of(residualInput), List.of(residualInput.neg())), scalarBody(x -> x));
        var next = If.apply(mode, List.of(b, bFlag),
                FunctionBody.recomputing(List.of(value, flag), increment),
                FunctionBody.recomputing(List.of(rejectedValue, rejectedFlag), rejected)).getFirst();
        var body = FunctionBody.recomputing(List.of(b, bFlag, mode), List.of(next, Tensor.scalar(ScalarValue.bool(false))));

        var initial = Tensor.input(F32);
        var initialFlag = Tensor.input(BOOL);
        var initialMode = Tensor.input(BOOL);
        var loop = While.apply(List.of(initial, initialFlag), List.of(initialMode), condition, body);
        var authored = GraphCapture.capture(CaptureRequest.forward(loop)
                .withInputs(List.of(initial, initialFlag, initialMode))).graph();

        var literalTrue = Tensor.scalar(ScalarValue.bool(true));
        var bound = GraphBinding.bind(source(authored), List.of(initial, literalTrue, literalTrue));
        var replay = GraphCapture.capture(CaptureRequest.forward(bound.outputs()).withInputs(List.of(initial)));
        var bindings = Map.of(X, new double[]{0});
        assertArrayEquals(new double[]{3},
                GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().getFirst(), bindings));
        assertArrayEquals(new double[]{0},
                GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().getLast(), bindings));
    }

    @ParameterizedTest
    @CsvSource({"false,3,93,88", "true,3,105,88", "true,0,1,100"})
    void bindsFixedScanInOriginalTimeOrder(boolean reverse, int time, double firstCarry, double secondCarry) {
        var c = Tensor.input(F32);
        var d = Tensor.input(F32);
        var row = Tensor.input(F32);
        var scale = Tensor.input(F32);
        var bias = Tensor.input(F32);
        var next = c.mul(scale).add(row).add(bias);
        var following = d.add(row.mul(scale)).sub(bias);
        var body = new ScanBody(List.of(c, d), List.of(row), List.of(scale, bias),
                List.of(next, following), List.of(next.sub(following)));
        var inputs = List.of(Tensor.input(F32), Tensor.input(F32), Tensor.input(DataType.FLOAT32, Shape.of(time)),
                Tensor.input(F32), Tensor.input(F32));
        var scan = Scan.apply(inputs.subList(0, 2), inputs.subList(2, 3), inputs.subList(3, 5), body, reverse);
        var authored = GraphCapture.capture(CaptureRequest.forward(List.of(
                scan.finalCarry().getFirst(), scan.finalCarry().getLast(), scan.outputs().getFirst())).withInputs(inputs));

        var values = GraphBinding.values(authored.graph(), inputs);
        assertEquals(authored.graph().values().size(), values.size());
        for (int i = 0; i < values.size(); i++) {
            assertEquals(authored.graph().value(new ValueId(i)).descriptor(), values.get(i).descriptor());
        }

        var bound = GraphBinding.bind(source(authored.graph()), inputs);
        var replay = GraphCapture.capture(CaptureRequest.forward(bound.outputs()).withInputs(inputs));
        var bindings = time == 0 ? Map.of(X, new double[]{1}, Y, new double[]{100})
                : Map.of(X, new double[]{1}, Y, new double[]{100}, Z, new double[]{1, 3, 5},
                        new ValueId(3), new double[]{2}, new ValueId(4), new double[]{10});
        var emissions = time == 0 ? new double[0] : reverse ? new double[]{17, -49, -83} : new double[]{-79, -49, 5};
        assertArrayEquals(new double[]{firstCarry},
                GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().get(0), bindings));
        assertArrayEquals(new double[]{secondCarry},
                GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().get(1), bindings));
        assertArrayEquals(emissions, GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().get(2), bindings));
    }

    @Test
    void preservesPublishedAndConsumedHistoriesWhenScanRetentionChanges() {
        var carry = Tensor.input(F32);
        var row = Tensor.input(F32);
        var weight = Tensor.input(F32);
        var mode = Tensor.input(BOOL);
        var one = Tensor.input(F32);
        var two = Tensor.input(F32);
        var selected = If.apply(mode, List.of(row, weight),
                FunctionBody.recomputing(List.of(one, Tensor.input(F32)), List.of(one)),
                FunctionBody.recomputing(List.of(Tensor.input(F32), two), List.of(two))).getFirst();
        var next = carry.add(selected);
        var body = new ScanBody(List.of(carry), List.of(row), List.of(weight, mode),
                List.of(next), List.of(carry.mul(weight)));
        var initial = Tensor.input(F32);
        var sequence = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var scale = Tensor.input(F32);
        var predicate = Tensor.input(BOOL);
        var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(scale, predicate), body, false);
        var publishedHistory = scan.residuals().get(body.retainedValues().indexOf(selected));
        var weightedHistory = scan.residuals().get(body.retainedValues().indexOf(next)).mul(scale);
        var authored = GraphCapture.capture(CaptureRequest.forward(List.of(
                scan.finalCarry().getFirst(), scan.outputs().getFirst(), publishedHistory, weightedHistory))
                .withInputs(List.of(initial, sequence, scale, predicate)));

        // Specializing mode replaces the conditional result with a sequence formal, which is not
        // retained. Its history must survive and must not shift the consumed next-carry history.
        var inputs = List.of(initial, sequence, scale);
        var bound = GraphBinding.bind(source(authored.graph()),
                List.of(initial, sequence, scale, Tensor.scalar(ScalarValue.bool(true))));
        var replay = GraphCapture.capture(CaptureRequest.forward(bound.outputs()).withInputs(inputs));
        var bindings = Map.of(X, new double[]{1}, Y, new double[]{2, 3, 5}, Z, new double[]{10});
        assertArrayEquals(new double[]{11}, GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().get(0), bindings));
        assertArrayEquals(new double[]{10, 30, 60},
                GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().get(1), bindings));
        assertArrayEquals(new double[]{2, 3, 5},
                GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().get(2), bindings));
        assertArrayEquals(new double[]{30, 60, 110},
                GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().get(3), bindings));
    }

    @Test
    void specializesScanModeButKeepsChangingBooleanCarryAndSequenceSlices() {
        var carry = Tensor.input(F32);
        var flag = Tensor.input(BOOL);
        var row = Tensor.input(BOOL);
        var mode = Tensor.input(BOOL);
        var yesFlag = Tensor.input(BOOL);
        var yesRow = Tensor.input(BOOL);
        var fromCarry = If.apply(yesFlag, List.of(), booleanChoice(1), booleanChoice(2)).getFirst();
        var fromRow = If.apply(yesRow, List.of(), booleanChoice(3), booleanChoice(5)).getFirst();
        var noFlag = Tensor.input(BOOL);
        var rejected = If.apply(noFlag, List.of(), new FunctionBody(List.of(), List.of(Tensor.scalar(ScalarValue.float32(0)))),
                booleanChoice(0));
        var increment = If.apply(mode, List.of(flag, row),
                FunctionBody.recomputing(List.of(yesFlag, yesRow), List.of(fromCarry.add(fromRow))),
                FunctionBody.recomputing(List.of(noFlag, Tensor.input(BOOL)), List.of(rejected.getFirst()))).getFirst();
        var next = carry.add(increment);
        var body = new ScanBody(List.of(carry, flag), List.of(row), List.of(mode),
                List.of(next, Tensor.scalar(ScalarValue.bool(false))), List.of(next));
        var initial = Tensor.input(F32);
        var initialFlag = Tensor.input(BOOL);
        var sequence = Tensor.input(DataType.BOOL, Shape.of(3));
        var initialMode = Tensor.input(BOOL);
        var scan = Scan.apply(List.of(initial, initialFlag), List.of(sequence), List.of(initialMode), body, false);
        var authored = GraphCapture.capture(CaptureRequest.forward(scan.outputs())
                .withInputs(List.of(initial, initialFlag, sequence, initialMode)));

        var literalTrue = Tensor.scalar(ScalarValue.bool(true));
        var bound = GraphBinding.bind(source(authored.graph()), List.of(initial, literalTrue, sequence, literalTrue));
        var replay = GraphCapture.capture(CaptureRequest.forward(bound.outputs()).withInputs(List.of(initial, sequence)));
        assertArrayEquals(new double[]{4, 11, 16}, GraphEvaluator.evaluate(replay.graph(), replay.forwardOutputs().getFirst(),
                Map.of(X, new double[]{0}, Y, new double[]{1, 0, 1})));
    }

    private static FunctionBody booleanChoice(float result) {
        return FunctionBody.recomputing(List.of(), List.of(Tensor.scalar(ScalarValue.float32(result))));
    }

    private static FunctionBody scalarBody(UnaryOperator<Tensor> expression) {
        var input = Tensor.input(F32);
        return FunctionBody.recomputing(List.of(input), List.of(expression.apply(input)));
    }

    private static StatefulGraph source(Graph graph) {
        return new StatefulGraph(new CapturedGraph(graph, graph.outputs(), List.of()), new StateSchema(List.of()),
                List.of(), graph.outputs().size());
    }
}
