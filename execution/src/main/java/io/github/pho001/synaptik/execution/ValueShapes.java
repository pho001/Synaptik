package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.Objects;

/** Distinguishes a compatible declaration from one that guarantees all of a value's extents. */
final class ValueShapes {
    private ValueShapes() {}

    static boolean covers(ValueType expected, ValueType declared) {
        if (expected == declared) return true;
        return switch (expected) {
            case ValueType.Tensor tensor -> declared instanceof ValueType.Tensor other
                    && covers(tensor.descriptor(), other.descriptor());
            case ValueType.Sequence sequence -> declared instanceof ValueType.Sequence other
                    && covers(sequence.element(), other.element());
            case ValueType.OptionalValue optional -> declared instanceof ValueType.OptionalValue other
                    && covers(optional.element(), other.element());
            case ValueType.Associative map -> declared instanceof ValueType.Associative other
                    && map.key() == other.key() && covers(map.element(), other.element());
            case ValueType.Sparse sparse -> declared instanceof ValueType.Sparse other
                    && covers(sparse.descriptor(), other.descriptor());
            case ValueType.SparseSpecial sparse -> declared instanceof ValueType.SparseSpecial other
                    && covers(sparse.tensor(), other.tensor());
            case ValueType.Text text -> declared instanceof ValueType.Text other && covers(text.shape(), other.shape());
            case ValueType.Complex complex -> declared instanceof ValueType.Complex other
                    && complex.precision() == other.precision() && covers(complex.shape(), other.shape());
        };
    }

    private static boolean covers(TensorDescriptor expected, TensorDescriptor declared) {
        return expected.hasSameElementType(declared) && covers(expected.shape(), declared.shape());
    }

    private static boolean covers(Shape left, Shape right) {
        if (!left.isRanked()) return true;
        if (!right.isRanked() || right.rank() != left.rank()) return false;
        for (int i = 0; i < left.rank(); i++) {
            if (left.dimension(i) instanceof StaticDimension extent && !extent.equals(right.dimension(i))) return false;
        }
        return true;
    }

    static Value require(ValueType expected, Value value, String context) {
        var declared = Objects.requireNonNull(value, context).type();
        if (covers(expected, declared)) return value;
        if (expected.accepts(declared)) {
            if (value instanceof SequenceValue sequence) {
                for (var element : sequence.elements()) require(((ValueType.Sequence) expected).element(), element, context);
                return value;
            }
            if (value instanceof OptionalValue optional) {
                if (optional.value().isPresent()) require(((ValueType.OptionalValue) expected).element(), optional.value().get(), context);
                return value;
            }
            if (value instanceof MapValue map) {
                for (var entry : map.entries().values()) require(((ValueType.Associative) expected).element(), entry, context);
                return value;
            }
        }
        throw new IllegalArgumentException(context + " has type " + declared + "; expected " + expected);
    }
}
