package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Optional;

/** Shape and type operations on logical values, without reference to storage or an interchange format. */
public final class ValueTypes {
    private ValueTypes() {}

    /** Returns the logical shape of a dense or sparse tensor. */
    public static Shape shape(ValueType type) {
        return switch (type) {
            case ValueType.Tensor tensor -> tensor.descriptor().shape();
            case ValueType.SparseTensor sparse -> sparse.shape();
            case ValueType.Text text -> text.shape();
            case ValueType.Complex complex -> complex.shape();
            default -> throw new IllegalArgumentException("Expected a shaped value, got " + type);
        };
    }

    /** Changes the logical shape of a dense or sparse tensor, retaining its element type. */
    public static ValueType withShape(ValueType type, Shape shape) {
        return switch (type) {
            case ValueType.Tensor tensor -> new ValueType.Tensor(tensor.descriptor().withShape(shape));
            case ValueType.Sparse sparse -> new ValueType.Sparse(sparse.descriptor().withShape(shape));
            case ValueType.SparseSpecial sparse -> new ValueType.SparseSpecial(withShape(sparse.tensor(), shape));
            case ValueType.Text ignored -> new ValueType.Text(shape);
            case ValueType.Complex complex -> new ValueType.Complex(complex.precision(), shape);
            default -> throw new IllegalArgumentException("Expected a shaped value, got " + type);
        };
    }

    /** Drops rank and extent information, recursively through compound types. */
    public static ValueType unranked(ValueType type) {
        return switch (type) {
            case ValueType.Sequence sequence -> new ValueType.Sequence(unranked(sequence.element()));
            case ValueType.OptionalValue optional -> new ValueType.OptionalValue(unranked(optional.element()));
            case ValueType.Associative map -> new ValueType.Associative(map.key(), unranked(map.element()));
            default -> withShape(type, Shape.unranked());
        };
    }

    /** Inserts a new axis, counting negative axes from the resulting rank. Unknown rank is preserved. */
    public static Shape insertAxis(Shape shape, int axis, Dimension extent) {
        if (!shape.isRanked()) return shape;
        int rank = shape.rank() + 1;
        int at = axis < 0 ? rank + axis : axis;
        if (at < 0 || at >= rank) throw new IllegalArgumentException("Axis is out of range: " + axis);
        var dimensions = new Dimension[rank];
        for (int i = 0, from = 0; i < rank; i++) dimensions[i] = i == at ? extent : shape.dimension(from++);
        return Shape.ofDimensions(dimensions);
    }

    /** Joins two possible result types, retaining only shape facts common to both. Types must agree apart from shape. */
    public static ValueType join(ValueType left, ValueType right) {
        if (left.equals(right)) return left;
        return switch (left) {
            case ValueType.Sequence a when right instanceof ValueType.Sequence b ->
                    new ValueType.Sequence(join(a.element(), b.element()));
            case ValueType.OptionalValue a when right instanceof ValueType.OptionalValue b ->
                    new ValueType.OptionalValue(join(a.element(), b.element()));
            case ValueType.Associative a when right instanceof ValueType.Associative b && a.key() == b.key() ->
                    new ValueType.Associative(a.key(), join(a.element(), b.element()));
            default -> joinShape(left, right);
        };
    }

    private static ValueType joinShape(ValueType left, ValueType right) {
        var erased = unranked(left);
        if (!erased.equals(unranked(right)) || left instanceof ValueType.Sequence
                || left instanceof ValueType.OptionalValue || left instanceof ValueType.Associative)
            throw new IllegalArgumentException("Incompatible value types: " + left + " and " + right);
        var a = shape(left);
        var b = shape(right);
        if (!a.isRanked() || !b.isRanked() || a.rank() != b.rank()) return erased;
        var dimensions = new Dimension[a.rank()];
        for (int i = 0; i < dimensions.length; i++)
            dimensions[i] = a.dimension(i).equals(b.dimension(i)) ? a.dimension(i) : DimensionExpressions.unknown(0, Optional.empty());
        return withShape(left, Shape.ofDimensions(dimensions));
    }
}
