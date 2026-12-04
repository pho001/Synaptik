package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.stream.Stream;

/** Tensor selections whose output extent is determined by the selected elements. */
public final class ShapeSelectionOps {
    private ShapeSelectionOps() {}

    /**
     * Returns the coordinates of the nonzero elements in logical row-major order as an
     * INT64 matrix of shape {@code [input rank, selected count]}. Either floating zero
     * is unselected; NaN is selected. A scalar yields shape {@code [0, 0]} or {@code [0, 1]}.
     *
     * @param input non-null data tensor
     * @return the symbolic coordinate matrix, with the selection count resolved at execution
     */
    public static Tensor nonZero(Tensor input) {
        var shape = shape(input);
        var zero = ScalarValue.int64(0);
        if (shape.dimensions().contains(new StaticDimension(0)))
            return Tensor.full(Shape.of(shape.rank(), 0), zero);

        var mask = input.descriptor().dataType() == DataType.BOOL ? input
                : input.notEqualTo(Tensor.scalar(ScalarValue.zero(input.descriptor().dataType())));
        if (shape.rank() == 0) {
            var sizes = Tensor.stack(0, Tensor.scalar(zero), mask.cast(DataType.INT64));
            return new TensorProducer(new Operation.FullFromShape(
                    Shape.ofDimensions(new StaticDimension(0), unknownExtent()), zero), List.of(sizes)).output(0);
        }

        var position = selectedIndices(flatten(mask));
        if (shape.rank() == 1) return position.expandDims(0);
        var coordinates = new Tensor[shape.rank()];
        for (int axis = shape.rank() - 1; axis > 0; axis--) {
            var size = extent(input, axis);
            var quotient = divide(position, size);
            coordinates[axis] = position.sub(quotient.mul(size));
            position = quotient;
        }
        coordinates[0] = position;
        return Tensor.stack(0, coordinates);
    }

    /**
     * Retains slices selected by a one-dimensional boolean condition, in their original
     * order. A missing axis selects from the input flattened in logical row-major order.
     * Only positions present in both the condition and the selected input axis are considered.
     *
     * @param input non-null data tensor of rank at least one
     * @param condition non-null rank-one BOOL tensor
     * @param axis optional axis in {@code [-rank, rank - 1]}
     * @return the selected tensor with unchanged dtype and a runtime selection extent
     * @throws IllegalArgumentException if the data or condition has an invalid descriptor
     * @throws IndexOutOfBoundsException if the requested axis is invalid
     */
    public static Tensor compress(Tensor input, Tensor condition, OptionalInt axis) {
        if (shape(input).rank() == 0) throw new IllegalArgumentException("Compress data must have rank at least one");
        if (condition.descriptor().dataType() != DataType.BOOL || shape(condition).rank() != 1)
            throw new IllegalArgumentException("Compress condition must be rank-one BOOL");
        Objects.requireNonNull(axis, "axis");
        int selected = axis.isPresent() ? shape(input).normalizeAxis(axis.getAsInt()) : 0;
        var data = axis.isPresent() ? input : flatten(input);
        var dataLength = shape(data).dimension(selected);
        var maskLength = shape(condition).dimension(0);
        if (dataLength.staticSize().orElse(-1) == 0) return data.gather(emptyIndices(), selected);
        if (!dataLength.equals(maskLength) && maskLength.staticSize().orElse(-1) != 0) {
            if (dataLength instanceof StaticDimension length && maskLength instanceof StaticDimension count) {
                if (count.size() > length.size())
                    condition = condition.slice(new long[]{0}, new long[]{length.size()}, new int[]{0}, new long[]{1});
            } else {
                condition = new TensorProducer(new Operation.SliceFromBounds(Shape.ofDimensions(unknownExtent()), false, false),
                        List.of(condition, integer(0).expandDims(0), extent(data, selected).expandDims(0))).output(0);
            }
        }
        return data.gather(selectedIndices(condition), selected);
    }

    private static Tensor emptyIndices() {
        return Tensor.full(Shape.of(0), ScalarValue.int64(0));
    }

    static Tensor selectedIndices(Tensor mask) {
        if (shape(mask).dimension(0).staticSize().orElse(-1) == 0) return emptyIndices();
        var flags = mask.cast(DataType.INT64);
        var ranks = new TensorProducer(new Operation.IotaFromSize(Shape.ofDimensions(unknownExtent())),
                List.of(flags.sum().expandDims(0))).output(0);
        return selectedPositions(flags.cumSum(0), ranks);
    }

    private static Tensor selectedPositions(Tensor prefix, Tensor ranks) {
        // The first inclusive prefix greater than a selected rank gives its input position.
        // Binary search on the prefix works only on the actual selected count, with no scatter or sort.
        var zero = integer(0);
        var low = ranks.mul(zero);
        var carry = List.of(low, low.add(extent(prefix, 0)));
        var invariants = List.of(prefix, ranks);
        var condition = formals(carry, invariants);
        var body = formals(carry, invariants);
        var active = condition.get(0).lessThan(condition.get(1)).cast(DataType.INT64).sum().greaterThan(integer(0));
        var lower = body.get(0);
        var upper = body.get(1);
        var open = lower.lessThan(upper);
        var middle = lower.add(divide(upper.sub(lower), integer(2)));
        var probe = Tensor.where(open, middle, integer(0));
        var after = body.get(2).gather(probe, 0).lessOrEqual(body.get(3));
        var nextLower = Tensor.where(open.logicalAnd(after), middle.add(integer(1)), lower);
        var nextUpper = Tensor.where(open.logicalAnd(after.logicalNot()), middle, upper);
        return While.apply(carry, invariants, FunctionBody.recomputing(condition, List.of(active)),
                FunctionBody.recomputing(body, List.of(nextLower, nextUpper))).getFirst();
    }

    private static List<Tensor> formals(List<Tensor> carry, List<Tensor> invariants) {
        return Stream.concat(carry.stream(), invariants.stream()).map(value -> Tensor.input(value.descriptor())).toList();
    }

    private static Tensor flatten(Tensor input) {
        var shape = shape(input);
        if (shape.rank() == 1) return input;
        var zero = new StaticDimension(0);
        if (shape.dimensions().contains(zero)) return input.reshape(Shape.ofDimensions(zero));
        Dimension length = new StaticDimension(1);
        for (var dimension : shape.dimensions()) length = DimensionExpressions.multiply(length, dimension);
        return input.reshape(Shape.ofDimensions(length));
    }

    private static Tensor extent(Tensor data, int axis) {
        var fixed = shape(data).dimension(axis).staticSize();
        return fixed.isPresent() ? integer(fixed.getAsLong())
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(data)).output(0).squeeze(0);
    }

    private static Tensor divide(Tensor left, Tensor right) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(left, right)).output(0);
    }

    private static Dimension unknownExtent() { return DimensionExpressions.unknown(0, Optional.empty()); }
    private static Shape shape(Tensor tensor) { return tensor.descriptor().shape(); }
    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
}
