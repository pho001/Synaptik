package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;

/** Collapses already-broadcast independent batch axes without changing matrix coordinates. */
public final class AttentionBatch {
    private final Tensor scores;
    private final Dimension[] dimensions;
    private final int rank;
    private final Dimension count;
    private Tensor extents;
    private Tensor packedExtent;

    public AttentionBatch(Tensor scores) {
        this.scores = scores;
        var shape = scores.descriptor().shape();
        this.rank = shape.rank();
        this.dimensions = shape.dimensions().toArray(Dimension[]::new);
        this.count = RuntimeShapeOps.elementCount(Shape.ofDimensions(
                shape.dimensions().subList(0, rank - 2).toArray(Dimension[]::new)));
    }

    public Tensor packScores(Tensor mask) {
        var shape = scores.descriptor().shape();
        if (!mask.descriptor().shape().equals(shape)) {
            mask = shape.isFullyStatic() ? mask.expand(shape) : expand(mask, RuntimeShapeOps.shape(scores), shape);
        }
        return pack(mask);
    }

    public Tensor pack(Tensor matrix) {
        var shape = matrix.descriptor().shape();
        var expanded = aligned(shape);
        var compact = Shape.ofDimensions(count, shape.dimension(-2), shape.dimension(-1));
        if (expanded.isFullyStatic()) {
            return (shape.equals(expanded) ? matrix : matrix.expand(expanded)).reshape(compact);
        }
        var tail = RuntimeShapeOps.shape(matrix, -2, Integer.MAX_VALUE);
        if (!shape.equals(expanded)) matrix = expand(matrix, Tensor.concat(0, extents(), tail), expanded);
        if (packedExtent == null) packedExtent = extents().prod(0).expandDims(0);
        return RuntimeShapeOps.reshape(matrix, Tensor.concat(0, packedExtent, tail), true, compact);
    }

    public Tensor restore(Tensor matrix, Tensor target) {
        return restore(matrix, target.descriptor().shape());
    }

    public Tensor restore(Tensor matrix, Shape matrixShape) {
        var shape = aligned(matrixShape);
        return shape.isFullyStatic() ? matrix.reshape(shape)
                : RuntimeShapeOps.reshape(matrix, Tensor.concat(0, extents(), RuntimeShapeOps.shape(matrix, 1, 3)), true, shape);
    }

    private Tensor extents() {
        if (extents == null) extents = RuntimeShapeOps.shape(scores, 0, rank - 2);
        return extents;
    }

    private Shape aligned(Shape shape) {
        var result = dimensions.clone();
        result[rank - 2] = shape.dimension(-2);
        result[rank - 1] = shape.dimension(-1);
        return Shape.ofDimensions(result);
    }

    private static Tensor expand(Tensor input, Tensor sizes, Shape target) {
        return new TensorProducer(new Operation.ExpandFromShape(target), List.of(input, sizes)).output(0);
    }
}
