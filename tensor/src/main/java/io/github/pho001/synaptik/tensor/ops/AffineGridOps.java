package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.function.Function;

/** Builds a two- or three-dimensional normalized lattice and transforms it by a batch of affine matrices. */
public final class AffineGridOps {
    private AffineGridOps() {}

    /** Builds a lattice from static or descriptor-derived spatial extents. */
    public static Tensor grid(Tensor theta, Dimension batch, List<Dimension> spatial, boolean alignCorners) {
        int rank = spatial.size();
        validateTheta(theta, rank);
        var shape = theta.descriptor().shape();
        var target = Shape.ofDimensions(batch, new StaticDimension(rank), new StaticDimension(rank + 1));
        if (!shape.equals(target)) {
            // Retain per-axis equality even when the total number of matrix elements is zero.
            var checked = new Dimension[3];
            for (int i = 0; i < checked.length; i++) {
                var expected = target.dimension(i);
                var actual = shape.dimension(i);
                checked[i] = actual.equals(expected) ? expected : DimensionExpressions.add(expected,
                        DimensionExpressions.equalityCheck(actual, expected));
            }
            theta = theta.reshape(Shape.ofDimensions(checked)).reshape(target);
        }
        var positions = new Tensor[rank];
        for (int i = 0; i < rank; i++) {
            var vector = Tensor.iota(Shape.ofDimensions(spatial.get(i)), 0, DataType.INT64);
            positions[i] = normalized(vector, extent(vector, 0), workType(theta), alignCorners);
        }
        return transform(theta, positions, null);
    }

    /**
     * Builds a lattice from a runtime INT64 {@code [N,C,spatial...]} vector.
     * The supplied range constructor takes a scalar extent and returns {@code [0,extent)}.
     */
    public static Tensor grid(Tensor theta, Tensor size, int rank, boolean alignCorners, Function<Tensor, Tensor> iota) {
        validateTheta(theta, rank);
        var sizeShape = size.descriptor().shape();
        if (size.descriptor().dataType() != DataType.INT64 || sizeShape.rank() != 1
                || sizeShape.dimension(0).staticSize().orElse(rank + 2) != rank + 2)
            throw new IllegalArgumentException("AffineGrid size must be INT64 [N,C,spatial...]");
        var matrix = theta.descriptor().shape();
        var valid = size.select(0, 0).equalTo(extent(theta, 0));
        if (!sizeShape.dimension(0).isStatic()) valid = valid.logicalAnd(extent(size, 0).equalTo(integer(rank + 2)));
        if (!matrix.dimension(1).isStatic()) valid = valid.logicalAnd(extent(theta, 1).equalTo(integer(rank)));
        if (!matrix.dimension(2).isStatic()) valid = valid.logicalAnd(extent(theta, 2).equalTo(integer(rank + 1)));
        var positions = new Tensor[rank];
        for (int i = 0; i < rank; i++) {
            var length = size.select(0, i + 2);
            valid = valid.logicalAnd(length.greaterOrEqual(integer(0)));
            positions[i] = normalized(iota.apply(length), length, workType(theta), alignCorners);
        }
        var flagShape = Shape.of(1);
        // Reshape checks the size contract before execution. Keeping it on a one-element
        // Boolean witness rather than on theta preserves the differentiable matrix path.
        var requested = Tensor.where(valid, integer(1), integer(2)).expandDims(0);
        var check = new TensorProducer(new Operation.ReshapeFromShape(flagShape, true),
                List.of(Tensor.full(flagShape, ScalarValue.bool(true)), requested)).output(0).select(0, 0);
        var target = Shape.ofDimensions(matrix.dimension(0), new StaticDimension(rank), new StaticDimension(rank + 1));
        return transform(matrix.equals(target) ? theta : theta.reshape(target), positions, check);
    }

    private static Tensor transform(Tensor theta, Tensor[] positions, Tensor check) {
        var type = theta.descriptor().dataType();
        var work = workType(theta);
        if (type != work) theta = theta.cast(work);
        int rank = positions.length;
        var result = theta.select(2, rank);
        if (check != null) result = Tensor.where(check, result, Tensor.scalar(ScalarValue.zero(work)));
        for (int i = 0; i < rank; i++) result = result.expandDims(1);
        for (int axis = rank - 1; axis >= 0; axis--) {
            // The last spatial axis is x, so it uses the first matrix column. Each term
            // starts as one axis of the lattice; no dense homogeneous grid is needed.
            var coefficient = theta.select(2, rank - 1 - axis);
            for (int i = 0; i < rank; i++) coefficient = coefficient.expandDims(1);
            var coordinate = positions[axis].expandDims(-1);
            for (int i = 0; i <= axis; i++) coordinate = coordinate.expandDims(0);
            for (int i = axis + 1; i < rank; i++) coordinate = coordinate.expandDims(-2);
            result = result.add(coefficient.mul(coordinate));
        }
        return type == work ? result : result.cast(type);
    }

    private static Tensor normalized(Tensor positions, Tensor size, DataType work, boolean alignCorners) {
        var one = ScalarValue.one(work);
        var two = work == DataType.FLOAT64 ? ScalarValue.float64(2) : ScalarValue.float32(2);
        var length = size.cast(work);
        var span = length.sub(one);
        var denominator = (alignCorners ? span : length).maximum(one);
        // The centered form also gives zero for the only point on a singleton axis.
        return positions.cast(work).mul(two).sub(span).div(denominator);
    }

    private static void validateTheta(Tensor theta, int rank) {
        var matrix = theta.descriptor();
        if ((rank != 2 && rank != 3) || !matrix.dataType().isFloating() || matrix.shape().rank() != 3
                || matrix.shape().dimension(1).staticSize().orElse(rank) != rank
                || matrix.shape().dimension(2).staticSize().orElse(rank + 1) != rank + 1)
            throw new IllegalArgumentException("AffineGrid requires floating theta of shape [N,2,3] or [N,3,4] matching size");
    }

    private static DataType workType(Tensor theta) {
        return theta.descriptor().dataType() == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
    }

    private static Tensor extent(Tensor tensor, int axis) {
        var known = tensor.descriptor().shape().dimension(axis).staticSize();
        return known.isPresent() ? integer(known.getAsLong())
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(tensor)).output(0).squeeze(0);
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
}
