package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Objects;

/** Logical, storage-free types of values in a structured inference graph. */
public sealed interface ValueType permits ValueType.Tensor, ValueType.Sequence, ValueType.OptionalValue,
        ValueType.Associative, ValueType.SparseTensor, ValueType.Text, ValueType.Complex {
    /** A tensor with its logical element type and rank/extent constraints. */
    record Tensor(TensorDescriptor descriptor) implements ValueType {
        public Tensor { Objects.requireNonNull(descriptor, "descriptor"); }
    }

    /** An ordered sequence of values with a shared element type. */
    record Sequence(ValueType element) implements ValueType {
        public Sequence { Objects.requireNonNull(element, "element"); }
    }

    /** A value that may be absent; its underlying type remains known when absent. */
    record OptionalValue(ValueType element) implements ValueType {
        public OptionalValue { Objects.requireNonNull(element, "element"); }
    }

    /** A map whose keys have an exact integral or UTF-8 string type. */
    record Associative(KeyType key, ValueType element) implements ValueType {
        public Associative {
            Objects.requireNonNull(key, "key");
            Objects.requireNonNull(element, "element");
        }
    }

    /** Exact logical map key type; unsigned integer keys retain their carrier bits. */
    enum KeyType { STRING, INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64 }

    /** Logical shape of a tensor stored as ordered flat indices and explicit elements. */
    sealed interface SparseTensor extends ValueType permits Sparse, SparseSpecial {
        Shape shape();

        /** Exclusive index bound, or -1 when every nonnegative INT64 index fits. */
        static long indexLimit(Shape shape) {
            if (!shape.isFullyStatic()) throw new IllegalArgumentException("Sparse tensor requires a concrete shape");
            long extent = 1;
            for (var dimension : shape.dimensions()) {
                long size = ((StaticDimension) dimension).size();
                if (size == 0) return 0;
                if (extent >= 0) extent = extent <= Long.MAX_VALUE / size ? extent * size : -1;
            }
            return extent;
        }
    }

    /** A numeric tensor published as stored elements with sorted row-major indices. */
    record Sparse(TensorDescriptor descriptor) implements SparseTensor {
        public Sparse { Objects.requireNonNull(descriptor, "descriptor"); }
        @Override public Shape shape() { return descriptor.shape(); }
    }

    /** A sparse text or complex tensor. The wrapped type carries the logical, not the stored, shape. */
    record SparseSpecial(ValueType tensor) implements SparseTensor {
        public SparseSpecial {
            if (!(tensor instanceof Text || tensor instanceof Complex))
                throw new IllegalArgumentException("Expected a string or complex tensor type");
        }

        @Override public Shape shape() {
            return tensor instanceof Text text ? text.shape() : ((Complex) tensor).shape();
        }
    }

    /** A shaped tensor of UTF-8 strings, not a dense byte or integer tensor. */
    record Text(Shape shape) implements ValueType {
        public Text { Objects.requireNonNull(shape, "shape"); }
    }

    /** A shaped tensor of pairs of real and imaginary lanes of the same precision. */
    record Complex(ComplexPrecision precision, Shape shape) implements ValueType {
        public Complex {
            Objects.requireNonNull(precision, "precision");
            Objects.requireNonNull(shape, "shape");
        }
    }

    /** ONNX complex element widths, including the real and imaginary lane. */
    enum ComplexPrecision { COMPLEX64, COMPLEX128 }

    /**
     * Tests type compatibility. Kinds and logical element types must agree; unknown ranks and
     * nonstatic extents are wildcards. Region boundary conversions are separate from this test.
     */
    default boolean accepts(ValueType actual) {
        return switch (this) {
            case Tensor expected -> actual instanceof Tensor tensor && compatible(expected.descriptor(), tensor.descriptor());
            case Sequence expected -> actual instanceof Sequence sequence && expected.element().accepts(sequence.element());
            case OptionalValue expected -> actual instanceof OptionalValue optional && expected.element().accepts(optional.element());
            case Associative expected -> actual instanceof Associative map && expected.key() == map.key()
                    && expected.element().accepts(map.element());
            case Sparse expected -> actual instanceof Sparse sparse && compatible(expected.descriptor(), sparse.descriptor());
            case SparseSpecial expected -> actual instanceof SparseSpecial sparse && expected.tensor().accepts(sparse.tensor());
            case Text expected -> actual instanceof Text text && compatible(expected.shape(), text.shape());
            case Complex expected -> actual instanceof Complex complex && expected.precision() == complex.precision()
                    && compatible(expected.shape(), complex.shape());
        };
    }

    private static boolean compatible(TensorDescriptor expected, TensorDescriptor actual) {
        return expected.hasSameElementType(actual) && compatible(expected.shape(), actual.shape());
    }

    private static boolean compatible(Shape left, Shape right) {
        if (!left.isRanked() || !right.isRanked()) return true;
        if (left.rank() != right.rank()) return false;
        for (int axis = 0; axis < left.rank(); axis++) {
            if (left.dimension(axis) instanceof StaticDimension a
                    && right.dimension(axis) instanceof StaticDimension b && a.size() != b.size()) return false;
        }
        return true;
    }
}
