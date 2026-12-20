package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeReduction;

import java.util.Arrays;
import java.util.List;
import java.util.Optional;
import java.util.stream.IntStream;

/** Resolves operation metadata once previously unknown input ranks are available. */
public final class RankBinding {
    private RankBinding() {}

    /** {@return whether the operation itself needs concrete ranks before lowering} */
    public static boolean requiresStage(Operation operation) {
        var target = switch (operation) {
            case Operation.ReshapeFromShape op -> op.outputShape();
            case Operation.ExpandFromShape op -> op.outputShape();
            case Operation.FullFromShape op -> op.outputShape();
            case Operation.ShapeTransformFrom op -> op.outputShape();
            case Operation.SliceFromBounds op -> op.outputShape();
            case Operation.ReduceWithAxes op -> op.outputShape();
            case Operation.SumWithAxes op -> op.outputShape();
            default -> null;
        };
        return target != null && !target.isRanked() || sampling(operation) != null;
    }

    private static Operation.RuntimeGridSample sampling(Operation operation) {
        return switch (operation) {
            case Operation.RuntimeGridSample sample -> sample;
            case Operation.RuntimeGridSampleVjp vjp -> vjp.sampling();
            default -> null;
        };
    }

    /**
     * Expands sampling and its pullback for concrete operand shapes. Ordinary primitives
     * need only metadata binding and return an empty result.
     */
    public static Optional<CapturedGraph> expand(Operation operation, List<TensorDescriptor> inputs) {
        var sample = sampling(operation);
        if (sample == null) return Optional.empty();
        if (inputs.stream().anyMatch(input -> !input.shape().isFullyStatic()))
            throw new IllegalArgumentException("GridSample expansion requires concrete input shapes");
        OperationInference.infer(operation, inputs);
        var formals = inputs.stream().map(Tensor::input).toList();
        var data = formals.getFirst();
        var grid = formals.get(1);
        List<Tensor> results;
        if (operation instanceof Operation.RuntimeGridSampleVjp
                && (data.descriptor().shape().elementCount() == 0 || inputs.getLast().shape().elementCount() == 0)) {
            results = List.of(CreationOps.zerosLike(data), CreationOps.zerosLike(grid));
        } else {
            var value = GridSampleOps.sample(data, grid, sample.mode(), sample.padding(), sample.alignCorners());
            if (operation instanceof Operation.RuntimeGridSampleVjp) {
                var pullback = Autograd.vjp(value, formals.getLast());
                results = List.of(pullback.get(data), pullback.get(grid));
            } else {
                results = List.of(value);
            }
        }
        return Optional.of(GraphCapture.capture(CaptureRequest.forward(results).withInputs(formals)));
    }

    /**
     * Binds rank-dependent metadata without reading input tensor values. Validate the returned
     * operation against the same descriptors with ordinary operation inference before execution.
     *
     * @param operation operation from the original graph
     * @param inputs concrete input descriptors, in operand order
     * @param unrankedData whether the first operand originally had no declared rank
     * @return the operation with any deferred rank metadata resolved
     */
    public static Operation bind(Operation operation, List<TensorDescriptor> inputs, boolean unrankedData) {
        return switch (operation) {
            case IndexOperation.ShapeOf bounds when unrankedData -> {
                int rank = inputs.getFirst().shape().rank();
                int start = shapeBound(bounds.start(), rank);
                yield new IndexOperation.ShapeOf(start, Math.max(start, shapeBound(bounds.end(), rank)));
            }
            case IndexOperation.Permute permute when unrankedData && permute.axes().equals(List.of(Integer.MIN_VALUE)) -> {
                int rank = inputs.getFirst().shape().rank();
                yield new IndexOperation.Permute(IntStream.range(0, rank).map(axis -> rank - axis - 1).boxed().toList());
            }
            case ReductionOperation reduction when unrankedData -> bindReduction(reduction, inputs.getFirst().shape());
            case Operation.ReshapeFromShape op when !op.outputShape().isRanked() ->
                    new Operation.ReshapeFromShape(unknownShape(vectorLength(inputs.get(1), op)), op.allowZero());
            case Operation.ExpandFromShape op when !op.outputShape().isRanked() -> {
                int rank = Math.max(inputs.getFirst().shape().rank(), vectorLength(inputs.get(1), op));
                yield new Operation.ExpandFromShape(unknownShape(rank));
            }
            case Operation.FullFromShape op when !op.outputShape().isRanked() ->
                    new Operation.FullFromShape(unknownShape(vectorLength(inputs.getFirst(), op)), op.value());
            case Operation.ShapeTransformFrom op when !op.outputShape().isRanked() ->
                    new Operation.ShapeTransformFrom(unknownShape(transformRank(op, inputs)), op.kind());
            case Operation.SliceFromBounds op when !op.outputShape().isRanked() ->
                    new Operation.SliceFromBounds(unknownShape(inputs.getFirst().shape().rank()), op.hasAxes(), op.hasSteps());
            case Operation.ReduceWithAxes op when !op.outputShape().isRanked() ->
                    new Operation.ReduceWithAxes(reductionShape(op, inputs, op.keepDimensions(), op.noopWithEmptyAxes()),
                            op.kind(), op.keepDimensions(), op.noopWithEmptyAxes());
            case Operation.SumWithAxes op when !op.outputShape().isRanked() ->
                    new Operation.SumWithAxes(reductionShape(op, inputs, op.keepDimensions(), op.noopWithEmptyAxes()),
                            op.keepDimensions(), op.noopWithEmptyAxes());
            default -> operation;
        };
    }

    private static int shapeBound(int raw, int rank) {
        return Math.max(0, Math.min(rank, raw < 0 ? raw + rank : raw));
    }

    private static Shape reductionShape(Operation operation, List<TensorDescriptor> inputs, boolean keepDimensions,
                                        boolean noopWithEmptyAxes) {
        int rank = inputs.getFirst().shape().rank();
        int count = vectorLength(inputs.get(1), operation);
        return unknownShape(keepDimensions ? rank : count == 0 && !noopWithEmptyAxes ? 0 : rank - count);
    }

    private static int transformRank(Operation.ShapeTransformFrom operation, List<TensorDescriptor> inputs) {
        var data = inputs.getFirst().shape();
        int rank = data.rank();
        return switch (operation.kind()) {
            case TILE -> rank;
            case SQUEEZE -> rank - vectorLength(inputs.get(1), operation);
            case UNSQUEEZE -> Math.addExact(rank, vectorLength(inputs.get(1), operation));
            case SQUEEZE_ALL -> {
                int nonSingletons = 0;
                for (var dimension : data.dimensions()) if (dimension.staticSize().orElseThrow() != 1) nonSingletons++;
                yield nonSingletons;
            }
        };
    }

    private static int vectorLength(TensorDescriptor vector, Operation operation) {
        return GraphSpecializer.shapeOperandLength(vector, GraphSpecializer.maximumShapeOperandLength(operation));
    }

    private static Shape unknownShape(int rank) {
        if (rank < 0) throw new IllegalArgumentException("Invalid runtime result rank: " + rank);
        var dimensions = new Dimension[rank];
        Arrays.setAll(dimensions, axis -> DimensionExpressions.unknown(0, Optional.empty()));
        return Shape.ofDimensions(dimensions);
    }

    // The concrete reduction ABI requires canonical nonnegative axes.
    private static ReductionOperation bindReduction(ReductionOperation operation, Shape data) {
        return switch (operation) {
            case ReductionOperation.Reduce op -> new ReductionOperation.Reduce(axes(data, op.axes()), op.kind(), op.keepDimensions());
            case ReductionOperation.Mean op -> new ReductionOperation.Mean(axes(data, op.axes()), op.keepDimensions());
            case ReductionOperation.Prod op -> new ReductionOperation.Prod(axes(data, op.axes()), op.keepDimensions());
            case ReductionOperation.Min op -> new ReductionOperation.Min(axes(data, op.axes()), op.keepDimensions());
            case ReductionOperation.Max op -> new ReductionOperation.Max(axes(data, op.axes()), op.keepDimensions());
            case ReductionOperation.All op -> new ReductionOperation.All(axes(data, op.axes()), op.keepDimensions());
            case ReductionOperation.Any op -> new ReductionOperation.Any(axes(data, op.axes()), op.keepDimensions());
            case ReductionOperation.LogSumExp op -> new ReductionOperation.LogSumExp(axes(data, op.axes()), op.keepDimensions());
            case ReductionOperation.L1Norm op -> new ReductionOperation.L1Norm(axes(data, op.axes()), op.keepDimensions());
            case ReductionOperation.L2Norm op -> new ReductionOperation.L2Norm(axes(data, op.axes()), op.keepDimensions());
            case ReductionOperation.Variance op -> new ReductionOperation.Variance(axes(data, op.axes()), op.keepDimensions(), op.correction());
            case ReductionOperation.StandardDeviation op ->
                    new ReductionOperation.StandardDeviation(axes(data, op.axes()), op.keepDimensions(), op.correction());
            case ReductionOperation.MaskedSum op -> new ReductionOperation.MaskedSum(data.normalizeAxis(op.axis()));
            case ReductionOperation.MaskedMean op -> new ReductionOperation.MaskedMean(data.normalizeAxis(op.axis()));
            case ReductionOperation.ArgMin op -> new ReductionOperation.ArgMin(data.normalizeAxis(op.axis()), op.keepDimensions(), op.tiePolicy());
            case ReductionOperation.ArgMax op -> new ReductionOperation.ArgMax(data.normalizeAxis(op.axis()), op.keepDimensions(), op.tiePolicy());
            case ReductionOperation.CumSum op -> new ReductionOperation.CumSum(data.normalizeAxis(op.axis()), op.exclusive(), op.reverse());
            case ReductionOperation.CumProd op -> new ReductionOperation.CumProd(data.normalizeAxis(op.axis()), op.exclusive(), op.reverse());
            case ReductionOperation.Sort op -> new ReductionOperation.Sort(data.normalizeAxis(op.axis()), op.descending());
            case ReductionOperation.Argsort op -> new ReductionOperation.Argsort(data.normalizeAxis(op.axis()), op.descending());
            case ReductionOperation.TopK op -> new ReductionOperation.TopK(data.normalizeAxis(op.axis()), op.k(), op.largest(), op.sorted());
        };
    }

    private static List<Integer> axes(Shape shape, List<Integer> raw) {
        for (int axis : raw) if (axis < 0)
            return ShapeReduction.normalizeAxes(shape, raw.stream().mapToInt(Integer::intValue).toArray());
        return raw;
    }
}
