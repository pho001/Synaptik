package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.GradientPublication;
import io.github.pho001.synaptik.graph.ir.*;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;

import static org.junit.jupiter.api.Assertions.*;

class GraphSpecializerTest {
    private static final Dimension N = new DynamicDimension("N");
    private static final Dimension M = new DynamicDimension("M");
    private static final Dimension T = new DynamicDimension("T");
    private static final Shape VECTOR = Shape.ofDimensions(N);
    private static final TensorDescriptor FLOAT = floating(VECTOR);
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());
    private static final ScalarValue ZERO = ScalarValue.float64(0);
    private static final ShapeBindings BINDINGS = new ShapeBindings(Map.of(N, 3L, M, 2L, T, 4L));

    @Test void rechecksDeferredBroadcastReshapeSumToAndAllPrimitiveResults() {
        var broadcast = capture(outer(new GraphOperation.Primitive(new Operation.Add()),
                List.of(floating(VECTOR), floating(Shape.ofDimensions(M))), List.of(FLOAT)));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(broadcast, BINDINGS));
        var reshape = capture(outer(new GraphOperation.Primitive(new Operation.Reshape(Shape.ofDimensions(M))),
                List.of(FLOAT), List.of(floating(Shape.ofDimensions(M)))));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(reshape, BINDINGS));
        var sumTo = capture(outer(new GraphOperation.Primitive(new Operation.SumToShape(Shape.ofDimensions(M))),
                List.of(FLOAT), List.of(floating(Shape.ofDimensions(M)))));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(sumTo, BINDINGS));
        var wrongResult = capture(outer(new GraphOperation.Primitive(new Operation.Neg()),
                List.of(FLOAT), List.of(floating(Shape.ofDimensions(M)))));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(wrongResult, BINDINGS));
    }

    @Test void rechecksSymbolicElementBoundsAndUpdateGeometry() {
        var data = floating(Shape.ofDimensions(N, new StaticDimension(3)));
        var indices = new TensorDescriptor(DataType.INT32, Shape.ofDimensions(M, new StaticDimension(5)));
        var updates = floating(Shape.ofDimensions(T, new StaticDimension(5)));
        var gather = new IndexOperation.GatherElements(-1);
        var scatter = new IndexOperation.ScatterElements(-1, ScatterReduction.ADD);
        var valid = new ShapeBindings(Map.of(N, 3L, M, 2L, T, 2L));
        var tooWide = new ShapeBindings(Map.of(N, 1L, M, 2L, T, 2L));
        var wrongUpdates = new ShapeBindings(Map.of(N, 3L, M, 2L, T, 3L));
        var gatherGraph = capturePrimitive(gather, List.of(data, indices));
        var scatterGraph = capturePrimitive(scatter, List.of(data, indices, updates));
        assertEquals(Shape.of(2, 5), specializedOutput(gatherGraph, valid));
        assertEquals(Shape.of(3, 3), specializedOutput(scatterGraph, valid));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(gatherGraph, tooWide));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(scatterGraph, tooWide));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(scatterGraph, wrongUpdates));
    }

    @Test void rechecksSymbolicNdBatchAndUpdateEquality() {
        var data = floating(Shape.ofDimensions(N, new StaticDimension(3), new StaticDimension(4)));
        var indices = new TensorDescriptor(DataType.INT64, Shape.ofDimensions(M, new StaticDimension(2), new StaticDimension(1)));
        var updates = floating(Shape.ofDimensions(T, new StaticDimension(2), new StaticDimension(4)));
        var gather = new IndexOperation.GatherNd(1);
        var scatter = new IndexOperation.ScatterNd(1, ScatterReduction.ADD);
        var valid = new ShapeBindings(Map.of(N, 3L, M, 3L, T, 3L));
        var wrongBatch = new ShapeBindings(Map.of(N, 3L, M, 2L, T, 2L));
        var wrongUpdates = new ShapeBindings(Map.of(N, 3L, M, 3L, T, 2L));
        var gatherGraph = capturePrimitive(gather, List.of(data, indices));
        var scatterGraph = capturePrimitive(scatter, List.of(data, indices, updates));
        assertEquals(Shape.of(3, 2, 4), specializedOutput(gatherGraph, valid));
        assertEquals(Shape.of(3, 3, 4), specializedOutput(scatterGraph, valid));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(gatherGraph, wrongBatch));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(scatterGraph, wrongBatch));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(scatterGraph, wrongUpdates));
    }

    @Test void scatterGradientsNeedEqualExtentsNotJustAnEqualElementCount() {
        var data = Tensor.input(DataType.FLOAT64, Shape.of(3, 4));
        var indices = Tensor.input(DataType.INT32, Shape.ofDimensions(N, M));
        var tuples = Tensor.input(DataType.INT64, Shape.ofDimensions(N, M, new StaticDimension(2)));
        var updates = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(M, N));
        var valid = new ShapeBindings(Map.of(N, 2L, M, 2L));
        var transposed = new ShapeBindings(Map.of(N, 3L, M, 2L));
        for (var reduction : ScatterReduction.values()) {
            var loss = data.scatterElements(indices, updates, 1, reduction).sum()
                    .add(data.scatterNd(tuples, updates, reduction).sum());
            var derivative = GraphCapture.capture(CaptureRequest.withGradients(List.of(), loss, List.of(updates))
                    .withInputs(List.of(data, indices, tuples, updates)));
            assertEquals(Shape.of(2, 2), specializedOutput(derivative, valid), reduction::name);
            assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(derivative, transposed), reduction::name);
        }
    }

    @Test void specializesEveryShapeValuedPrimitiveParameterUsingCanonicalInference() {
        var full = specializePrimitive(new Operation.Full(VECTOR, ZERO), List.of());
        assertEquals(Shape.of(3), ((Operation.Full) full.operation()).shape());
        var iota = specializePrimitive(new IndexOperation.Iota(Shape.ofDimensions(M, N), -1, DataType.INT32), List.of());
        assertEquals(new IndexOperation.Iota(Shape.of(2, 3), 1, DataType.INT32), iota.operation());
        var state = List.of(StructuredInference.state());
        var uniform = specializePrimitive(new StructuredOperation.RandomUniform(VECTOR, DataType.FLOAT16), state);
        assertEquals(Shape.of(3), ((StructuredOperation.RandomUniform) uniform.operation()).shape());
        var normal = specializePrimitive(new StructuredOperation.RandomNormal(VECTOR, DataType.FLOAT64), state);
        assertEquals(Shape.of(3), ((StructuredOperation.RandomNormal) normal.operation()).shape());
        var seed = Optional.of(-0.0f);
        var like = new StructuredOperation.RandomDraw(VECTOR, DataType.FLOAT64, true, -2, 3, seed, true);
        var draw = specializePrimitive(like, List.of(FLOAT, StructuredInference.state()));
        assertEquals(new StructuredOperation.RandomDraw(Shape.of(3), DataType.FLOAT64, true, -2, 3, seed, true),
                draw.operation());
        var reshape = specializePrimitive(new Operation.Reshape(Shape.ofDimensions(new StaticDimension(1), N)), List.of(FLOAT));
        assertEquals(Shape.of(1, 3), ((Operation.Reshape) reshape.operation()).targetShape());
        var expand = specializePrimitive(new Operation.Expand(VECTOR), List.of(floating(Shape.scalar())));
        assertEquals(Shape.of(3), ((Operation.Expand) expand.operation()).targetShape());
        var sum = specializePrimitive(new Operation.SumToShape(VECTOR),
                List.of(floating(Shape.ofDimensions(new StaticDimension(2), N))));
        assertEquals(Shape.of(3), ((Operation.SumToShape) sum.operation()).targetShape());
        var crop = specializePrimitive(new IndexOperation.Crop(VECTOR, Shape.of(1)),
                List.of(floating(Shape.ofDimensions(DimensionExpressions.addConstant(N, 1)))));
        assertEquals(Shape.of(3), ((IndexOperation.Crop) crop.operation()).targetShape());
        var update = specializePrimitive(new IndexOperation.PrefixUpdate(VECTOR),
                List.of(floating(Shape.ofDimensions(DimensionExpressions.multiply(N, 2))), FLOAT));
        assertEquals(Shape.of(3), ((IndexOperation.PrefixUpdate) update.operation()).prefixShape());

        var epsilon = ScalarValue.float64(1e-5);
        for (Operation norm : List.of(new NeuralOperation.LayerNorm(VECTOR, epsilon),
                new NeuralOperation.RmsNorm(VECTOR, epsilon), new NeuralOperation.AffineLayerNorm(VECTOR, epsilon),
                new NeuralOperation.AffineRmsNorm(VECTOR, epsilon))) {
            List<TensorDescriptor> inputs = switch (norm) {
                case NeuralOperation.AffineLayerNorm ignored -> List.of(FLOAT, FLOAT, FLOAT);
                case NeuralOperation.AffineRmsNorm ignored -> List.of(FLOAT, FLOAT);
                default -> List.of(FLOAT);
            };
            Operation concrete = specializePrimitive(norm, inputs).operation();
            Shape normalized = switch (concrete) {
                case NeuralOperation.LayerNorm p -> p.normalizedShape();
                case NeuralOperation.RmsNorm p -> p.normalizedShape();
                case NeuralOperation.AffineLayerNorm p -> p.normalizedShape();
                case NeuralOperation.AffineRmsNorm p -> p.normalizedShape();
                default -> throw new AssertionError(concrete);
            };
            assertEquals(Shape.of(3), normalized);
        }
        var window2 = new Window2dAttrs(1, 1, 1, 1, 0, 0, 1, 1, false);
        Shape output2 = Shape.ofDimensions(new StaticDimension(1), new StaticDimension(1), N, new StaticDimension(1));
        var fold2 = specializePrimitive(new SpatialOperation.Fold2d(output2, window2),
                List.of(floating(Shape.ofDimensions(new StaticDimension(1), new StaticDimension(1), N))));
        assertEquals(Shape.of(1, 1, 3, 1), ((SpatialOperation.Fold2d) fold2.operation()).outputShape());
        var window3 = new Window3dAttrs(1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, false);
        Shape output3 = Shape.ofDimensions(new StaticDimension(1), new StaticDimension(1), N,
                new StaticDimension(1), new StaticDimension(1));
        var fold3 = specializePrimitive(new SpatialOperation.Fold3d(output3, window3),
                List.of(floating(Shape.ofDimensions(new StaticDimension(1), new StaticDimension(1), N))));
        assertEquals(Shape.of(1, 1, 3, 1, 1), ((SpatialOperation.Fold3d) fold3.operation()).outputShape());
    }

    @Test void preservesPublicationSlotsPrimalRolesAndAliasedPhysicalOutputs() {
        var graph = new Graph(List.of(new GraphValue(id(0), FLOAT), new GraphValue(id(1), FLOAT)), List.of(),
                List.of(id(0), id(1)), List.of(id(0), id(1)));
        var captured = new CapturedGraph(graph, List.of(id(0)), List.of(
                new GradientPublication(0, 0, FLOAT, Optional.of(id(0)), id(1)),
                new GradientPublication(0, 1, FLOAT, Optional.empty(), id(1)),
                new GradientPublication(1, 0, FLOAT, Optional.of(id(0)), id(0))));
        var concrete = GraphSpecializer.specialize(captured, BINDINGS);
        assertEquals(captured.forwardOutputs(), concrete.forwardOutputs());
        assertEquals(captured.graph().inputs(), concrete.graph().inputs());
        assertEquals(captured.graph().outputs(), concrete.graph().outputs());
        for (int i = 0; i < captured.gradients().size(); i++) {
            var before = captured.gradients().get(i);
            var after = concrete.gradients().get(i);
            assertEquals(before.requestIndex(), after.requestIndex());
            assertEquals(before.targetIndex(), after.targetIndex());
            assertEquals(before.primal(), after.primal());
            assertEquals(before.value(), after.value());
            assertEquals(floating(Shape.of(3)), after.targetDescriptor());
        }
        assertEquals(FLOAT, captured.graph().value(id(0)).descriptor());
    }

    @Test void specializesNestedWhileAndIfRegionsWithoutChangingAnyLocalIdsOrResidualPorts() {
        GraphRegion branch = identityRegion(List.of(FLOAT), List.of(id(0)), List.of(id(0), id(0)));
        Graph inner = outer(new GraphOperation.If(branch, branch), List.of(BOOL, FLOAT),
                List.of(FLOAT, FLOAT, FLOAT, FLOAT, FLOAT));
        var body = new GraphRegion(new Graph(inner.values(), inner.nodes(), inner.inputs(), List.of(id(2))),
                List.of(id(2)), List.of());
        // BOOL is an invariant operand; only the vector is carried, so reorder body formals.
        body = new GraphRegion(new Graph(body.graph().values(), body.graph().nodes(),
                List.of(id(1), id(0)), body.graph().outputs()), body.results(), body.residuals());
        Graph conditionGraph = outer(new GraphOperation.Primitive(new Operation.Full(Shape.scalar(), ScalarValue.bool(true))),
                List.of(FLOAT, BOOL), List.of(BOOL));
        GraphRegion condition = new GraphRegion(conditionGraph, conditionGraph.outputs(), List.of());
        var captured = capture(outer(new GraphOperation.While(condition, body, 1), List.of(FLOAT, BOOL), List.of(FLOAT)));
        var concrete = GraphSpecializer.specialize(captured, BINDINGS);
        var loop = (GraphOperation.While) concrete.graph().nodes().getFirst().operation();
        assertEquals(body.graph().inputs(), loop.body().graph().inputs());
        assertEquals(body.graph().outputs(), loop.body().graph().outputs());
        var conditional = (GraphOperation.If) loop.body().graph().nodes().getFirst().operation();
        assertEquals(List.of(id(0), id(0)), conditional.whenTrue().residuals());
        assertEquals(Shape.of(3), conditional.whenTrue().graph().value(id(0)).descriptor().shape());
        assertEquals(inner.nodes().getFirst().id(), loop.body().graph().nodes().getFirst().id());
        assertSame(conditional.whenTrue().graph(), conditional.whenFalse().graph());
    }

    @Test void validatesTimeStackedScanSequenceEmissionAndAliasedResidualDescriptors() {
        var scan = scan(false, Optional.empty());
        Shape history = Shape.ofDimensions(T, N);
        var captured = capture(outer(scan, List.of(FLOAT, floating(history)),
                List.of(FLOAT, floating(history), floating(history), floating(history))));
        var concrete = GraphSpecializer.specialize(captured, BINDINGS);
        assertEquals(Shape.of(4, 3), concrete.graph().value(id(3)).descriptor().shape());
        var operation = (GraphOperation.Scan) concrete.graph().nodes().getFirst().operation();
        assertEquals(scan.body().residuals(), operation.body().residuals());
        assertEquals(scan.body().graph().outputs(), operation.body().graph().outputs());

        var badEmission = capture(outer(scan, List.of(FLOAT, floating(history)),
                List.of(FLOAT, floating(Shape.ofDimensions(T, M)), floating(history), floating(history))));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(badEmission, BINDINGS));
        var badSlice = capture(outer(scan, List.of(FLOAT, floating(Shape.ofDimensions(T, M))),
                List.of(FLOAT, floating(history), floating(history), floating(history))));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(badSlice, BINDINGS));
        var badResidual = capture(outer(scan, List.of(FLOAT, floating(history)),
                List.of(FLOAT, floating(history), floating(history), floating(Shape.ofDimensions(T, M)))));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(badResidual, BINDINGS));
    }

    @Test void validatesLengthAwareRowsAndKeepsActivityMetadataAndLengthsOutOfBody() {
        var activity = new GraphScanActivity(1, List.of(true), List.of(List.of(0)), false,
                Map.of(), Map.of(), Map.of());
        var scan = scan(true, Optional.of(activity));
        var lengths = new TensorDescriptor(DataType.INT64, VECTOR);
        Shape history = Shape.ofDimensions(T, N);
        var captured = capture(outer(scan, List.of(FLOAT, floating(history), lengths),
                List.of(FLOAT, floating(history), floating(history), floating(history))));
        var concrete = GraphSpecializer.specialize(captured, BINDINGS);
        var specialized = (GraphOperation.Scan) concrete.graph().nodes().getFirst().operation();
        assertSame(activity, specialized.activity().orElseThrow());
        assertEquals(2, specialized.body().graph().inputs().size());
        assertEquals(3, concrete.graph().inputs().size());
        var badLengths = capture(outer(scan, List.of(FLOAT, floating(history),
                        new TensorDescriptor(DataType.INT64, Shape.ofDimensions(M))),
                List.of(FLOAT, floating(history), floating(history), floating(history))));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(badLengths, BINDINGS));
        var wrongLengthsType = capture(outer(scan, List.of(FLOAT, floating(history), FLOAT),
                List.of(FLOAT, floating(history), floating(history), floating(history))));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(wrongLengthsType, BINDINGS));
    }

    @Test void rejectsUnequalScanTimesAndAcceptsAnEmptyTimeDomain() {
        GraphRegion body = identityRegion(List.of(FLOAT, FLOAT), List.of(id(0)), List.of());
        var scan = new GraphOperation.Scan(body, 0, 2, 0, 1, false, false, 0, List.of(), Optional.empty());
        var badTime = capture(outer(scan,
                List.of(floating(Shape.ofDimensions(T, N)), floating(Shape.ofDimensions(M, N))),
                List.of(floating(Shape.ofDimensions(T, N)))));
        assertThrows(IllegalArgumentException.class, () -> GraphSpecializer.specialize(badTime, BINDINGS));
        var empty = capture(outer(scan, List.of(floating(Shape.of(0, 3)), floating(Shape.of(0, 3))),
                List.of(floating(Shape.of(0, 3)))));
        assertEquals(Shape.of(0, 3), GraphSpecializer.specialize(empty, BINDINGS).graph().value(id(2)).descriptor().shape());
    }

    @Test void specializesRuntimeReductionAxesAndRechecksFixedResultRank() {
        var input = new TensorDescriptor(DataType.INT32, Shape.of(2, 3, 4));
        var axes = new TensorDescriptor(DataType.INT64, Shape.ofDimensions(M));
        var unknown = DimensionExpressions.unknown(0, Optional.empty());
        var reduce = new Operation.ReduceWithAxes(Shape.ofDimensions(unknown, new StaticDimension(3)),
                Operation.ReduceKind.MEAN, false, false);
        var captured = capturePrimitive(reduce, List.of(input, axes));
        var oneAxis = new ShapeBindings(Map.of(M, 1L));
        assertEquals(List.of(id(1)), GraphSpecializer.shapeValueInputs(captured));
        var specialized = GraphSpecializer.specialize(captured, oneAxis, Map.of(id(1), List.of(-1L))).graph();
        assertEquals(new ReductionOperation.Reduce(List.of(2), Operation.ReduceKind.MEAN, false),
                ((GraphOperation.Primitive) specialized.nodes().getFirst().operation()).operation());
        assertEquals(List.of(id(0)), specialized.nodes().getFirst().inputs());
        assertEquals(new TensorDescriptor(DataType.INT32, Shape.of(2, 3)), specialized.value(id(2)).descriptor());
        var twoAxes = new ShapeBindings(Map.of(M, 2L));
        assertThrows(IllegalArgumentException.class,
                () -> GraphSpecializer.specialize(captured, twoAxes, Map.of(id(1), List.of(1L, 2L))));
        assertThrows(IllegalArgumentException.class,
                () -> GraphSpecializer.specialize(captured, twoAxes, Map.of(id(1), List.of(2L, -1L))));
        assertThrows(IllegalArgumentException.class,
                () -> GraphSpecializer.specialize(captured, oneAxis, Map.of(id(1), List.of(Long.MIN_VALUE))));
    }

    @Test void emptyRuntimeAxesChooseAllOrNoAxesWithoutChangingTheFormula() {
        var input = floating(Shape.of(2, 3));
        var axes = new TensorDescriptor(DataType.INT64, Shape.of(0));
        for (boolean noop : List.of(false, true)) {
            var shape = noop ? input.shape() : Shape.scalar();
            var kind = Operation.ReduceKind.SUM_SQUARE;
            var captured = capturePrimitive(new Operation.ReduceWithAxes(shape, kind, false, noop), List.of(input, axes));
            var graph = GraphSpecializer.specialize(captured, BINDINGS, Map.of(id(1), List.of())).graph();
            var operation = (GraphOperation.Primitive) graph.nodes().getFirst().operation();
            assertEquals(new ReductionOperation.Reduce(noop ? List.of() : List.of(0, 1), kind, false), operation.operation());
            assertEquals(shape, graph.value(id(2)).descriptor().shape());
        }
    }

    @Test void specializesRuntimeCumulativeAxisAndRetainsItsFlags() {
        var input = floating(Shape.of(2, 3));
        var axis = new TensorDescriptor(DataType.INT64, Shape.of(1));
        for (boolean product : List.of(false, true)) {
            var cumulative = new Operation.CumulativeWithAxis(product, true, true);
            var captured = capturePrimitive(cumulative, List.of(input, axis));
            var graph = GraphSpecializer.specialize(captured, BINDINGS, Map.of(id(1), List.of(-2L))).graph();
            var expected = product ? new ReductionOperation.CumProd(0, true, true) : new ReductionOperation.CumSum(0, true, true);
            assertEquals(expected, ((GraphOperation.Primitive) graph.nodes().getFirst().operation()).operation());
            assertEquals(List.of(id(0)), graph.nodes().getFirst().inputs());
            assertEquals(input, graph.value(id(2)).descriptor());
            assertThrows(IllegalArgumentException.class,
                    () -> GraphSpecializer.specialize(captured, BINDINGS, Map.of(id(1), List.of(2L))));
            assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(cumulative,
                    List.of(input, new TensorDescriptor(DataType.INT64, Shape.scalar()))));
        }
    }

    private static GraphOperation.Scan scan(boolean lengthAware, Optional<GraphScanActivity> activity) {
        GraphRegion body = identityRegion(List.of(FLOAT, FLOAT), List.of(id(0), id(1)), List.of(id(1), id(1)));
        return new GraphOperation.Scan(body, 1, 1, 0, 1, true, lengthAware, lengthAware ? 1 : 0,
                lengthAware ? List.of(OptionalInt.of(0)) : List.of(), activity);
    }

    private static GraphOperation.Primitive specializePrimitive(Operation operation, List<TensorDescriptor> inputs) {
        var captured = capturePrimitive(operation, inputs);
        var specialized = GraphSpecializer.specialize(captured, BINDINGS);
        var primitive = (GraphOperation.Primitive) specialized.graph().nodes().getFirst().operation();
        assertEquals(OperationInference.infer(primitive.operation(), specialized.graph().inputs().stream()
                        .map(id -> specialized.graph().value(id).descriptor()).toList()),
                specialized.graph().outputs().stream().map(id -> specialized.graph().value(id).descriptor()).toList());
        return primitive;
    }

    private static CapturedGraph capturePrimitive(Operation operation, List<TensorDescriptor> inputs) {
        return capture(outer(new GraphOperation.Primitive(operation), inputs, OperationInference.infer(operation, inputs)));
    }

    private static Shape specializedOutput(CapturedGraph captured, ShapeBindings bindings) {
        var graph = GraphSpecializer.specialize(captured, bindings).graph();
        return graph.value(graph.outputs().getFirst()).descriptor().shape();
    }

    private static GraphRegion identityRegion(List<TensorDescriptor> formals, List<ValueId> results, List<ValueId> residuals) {
        var values = new ArrayList<GraphValue>();
        var inputs = new ArrayList<ValueId>();
        for (int i = 0; i < formals.size(); i++) {
            values.add(new GraphValue(id(i), formals.get(i)));
            inputs.add(id(i));
        }
        var boundary = new java.util.LinkedHashSet<>(results);
        boundary.addAll(residuals);
        return new GraphRegion(new Graph(values, List.of(), inputs, List.copyOf(boundary)), results, residuals);
    }

    private static Graph outer(GraphOperation operation, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs) {
        var values = new ArrayList<GraphValue>();
        var inputIds = new ArrayList<ValueId>();
        var outputIds = new ArrayList<ValueId>();
        for (TensorDescriptor input : inputs) {
            ValueId id = id(values.size());
            inputIds.add(id);
            values.add(new GraphValue(id, input));
        }
        for (TensorDescriptor output : outputs) {
            ValueId id = id(values.size());
            outputIds.add(id);
            values.add(new GraphValue(id, output));
        }
        return new Graph(values, List.of(new GraphNode(new NodeId(0), operation, inputIdsFor(operation, inputIds), outputIds)),
                inputIds, outputIds);
    }

    private static List<ValueId> inputIdsFor(GraphOperation operation, List<ValueId> ids) {
        return operation instanceof GraphOperation.Primitive p && p.operation() instanceof Operation.Full ? List.of() : ids;
    }

    private static CapturedGraph capture(Graph graph) { return new CapturedGraph(graph, graph.outputs(), List.of()); }
    private static TensorDescriptor floating(Shape shape) { return new TensorDescriptor(DataType.FLOAT64, shape); }
    private static ValueId id(int id) { return new ValueId(id); }
}
