package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Objects;
import java.util.OptionalInt;
import java.util.stream.IntStream;

/** Stable unique values or axis slices, with data-dependent result extents. */
public final class UniqueOps {
    private UniqueOps() {}

    /**
     * Finds distinct values in row-major order, or distinct subtensors along one axis.
     * When sorted, subtensors are ordered lexicographically. Otherwise the first occurrence wins.
     * @param input dense tensor of represented numeric or boolean type
     * @param axis optional axis; when absent the tensor is first flattened
     * @param sorted whether to return ascending rather than first-occurrence order
     * @return ordered values, first source indices, inverse indices, and occurrence counts
     */
    public static List<Tensor> unique(Tensor input, OptionalInt axis, boolean sorted) {
        Objects.requireNonNull(input, "input");
        int selected = axis.isPresent() ? input.descriptor().shape().normalizeAxis(axis.getAsInt()) : 0;
        if (axis.isEmpty()) input = input.reshape(Shape.ofDimensions(product(input.descriptor().shape(), 0)));
        var order = IntStream.concat(IntStream.of(selected), IntStream.range(0, input.descriptor().shape().rank())
                .filter(i -> i != selected)).toArray();
        var leading = selected == 0 ? input : input.permute(order);
        var shape = leading.descriptor().shape();
        var rows = leading.reshape(Shape.ofDimensions(shape.dimension(0), product(shape, 1)));
        // Unsigned order keys are injective, so the same representation can detect exact row equality.
        var encoding = rows.descriptor().encodedDataType().orElse(null);
        if (encoding != null && encoding.unsigned()) rows = EncodedOps.unsignedOrderKey(rows);
        var positions = Tensor.iota(Shape.ofDimensions(shape.dimension(0)), 0, DataType.INT64);
        var count = extent(rows, 0);
        var permutation = rowOrder(rows, positions);
        var arranged = rows.gather(permutation, 0);
        var previous = arranged.gather(positions.sub(integer(1)).maximum(integer(0)), 0);
        var same = arranged.equalTo(previous);
        if (axis.isEmpty() && input.descriptor().dataType().isFloating())
            same = same.logicalOr(arranged.isNaN().logicalAnd(previous.isNaN()));
        var different = same.logicalNot().cast(DataType.INT64).sum(1, false).greaterThan(integer(0));
        var first = different.logicalOr(positions.equalTo(integer(0)));
        var starts = ShapeSelectionOps.selectedIndices(first);
        var firstSources = permutation.gather(starts, 0);
        var groupIds = first.cast(DataType.INT64).cumSum(0, false, false).sub(integer(1));
        var groupShape = starts.descriptor().shape();
        var groupPositions = groupShape.isFullyStatic() ? Tensor.iota(groupShape, 0, DataType.INT64)
                : new TensorProducer(new Operation.IotaFromSize(groupShape),
                        List.of(new TensorProducer(new IndexOperation.ShapeOf(0, 1), List.of(starts)).output(0))).output(0);
        var endIndices = groupPositions.add(integer(1));
        var counts = Tensor.concat(0, starts, count.expandDims(0)).gather(endIndices, 0).sub(starts);
        var inverse = groupIds.gather(permutation.argsort(0), 0);
        if (!sorted) {
            var occurrenceOrder = firstSources.argsort(0);
            firstSources = firstSources.gather(occurrenceOrder, 0);
            counts = counts.gather(occurrenceOrder, 0);
            inverse = occurrenceOrder.argsort(0).gather(inverse, 0);
        }
        return List.of(input.gather(firstSources, selected), firstSources, inverse, counts);
    }

    static Tensor rowOrder(Tensor rows, Tensor positions) {
        var width = rows.descriptor().shape().dimension(1).staticSize();
        if (width.isPresent() && width.getAsLong() == 0) return positions;
        if (width.isPresent() && width.getAsLong() == 1) return keys(rows.squeeze(1)).argsort(0);
        // Stable sort each column, from least significant to most significant. No pairwise row matrix.
        var remaining = extent(rows, 1);
        var counter = Tensor.input(remaining.descriptor());
        var order = Tensor.input(positions.descriptor());
        var matrix = Tensor.input(rows.descriptor());
        var cond = FunctionBody.recomputing(List.of(counter, order, matrix), List.of(counter.greaterThan(integer(0))));
        var next = Tensor.input(remaining.descriptor());
        var current = Tensor.input(positions.descriptor());
        var data = Tensor.input(rows.descriptor());
        var column = next.sub(integer(1));
        var updated = orderColumn(data.gather(column, 1), current);
        var body = FunctionBody.recomputing(List.of(next, current, data), List.of(column, updated));
        return While.apply(List.of(remaining, positions), List.of(rows), cond, body).get(1);
    }

    static Tensor orderColumn(Tensor column, Tensor order) {
        return order.gather(keys(column.gather(order, 0)).argsort(0), 0);
    }

    private static Tensor keys(Tensor values) {
        var type = values.descriptor().dataType();
        if (type == DataType.BOOL) return values.cast(DataType.INT32);
        if (!type.isFloating()) return values;
        var zero = Tensor.scalar(ScalarValue.zero(type));
        // Both signed zeros belong to one group; keep their first stored representation.
        return Tensor.where(values.equalTo(zero), zero, values);
    }

    private static Dimension product(Shape shape, int first) {
        Dimension size = new StaticDimension(1);
        for (int axis = first; axis < shape.rank(); axis++) size = DimensionExpressions.multiply(size, shape.dimension(axis));
        return size;
    }

    private static Tensor extent(Tensor data, int axis) {
        var known = data.descriptor().shape().dimension(axis).staticSize();
        return known.isPresent() ? integer(known.getAsLong()) : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1),
                List.of(data)).output(0).squeeze(0);
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
}
