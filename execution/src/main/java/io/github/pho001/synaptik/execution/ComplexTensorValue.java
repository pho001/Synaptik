package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Objects;

/** An immutable complex tensor, with real and imaginary lanes interleaved in row-major order. */
public final class ComplexTensorValue implements Value {
    private final ValueType.Complex type;
    private final HostValue interleaved;

    private ComplexTensorValue(ValueType.Complex type, HostValue interleaved) {
        this.type = type;
        this.interleaved = interleaved;
    }

    /** Wraps an immutable rank-one F32 or F64 buffer without copying or converting its lanes. */
    public static ComplexTensorValue of(ComplexPrecision precision, Shape shape, HostValue interleaved) {
        Objects.requireNonNull(shape, "shape");
        var lanes = interleaved.descriptor();
        if (lanes.dataType() != carrier(precision) || lanes.hasLogicalFormat() || lanes.shape().rank() != 1
                || !shape.isFullyStatic() || lanes.shape().elementCount() % 2 != 0
                || lanes.shape().elementCount() / 2 != shape.elementCount()) {
            throw new IllegalArgumentException("Complex tensor requires a concrete shape and exactly two matching floating lanes per element");
        }
        return new ComplexTensorValue(new ValueType.Complex(precision, shape), interleaved);
    }

    @Override public ValueType.Complex type() { return type; }

    /** {@return the concrete logical shape, excluding the interleaved lane count} */
    public Shape shape() { return type.shape(); }

    /** {@return the immutable floating lane buffer} */
    public HostValue interleaved() { return interleaved; }

    ComplexTensorValue reshape(Shape shape) {
        return shape.equals(type.shape()) ? this : of(type.precision(), shape, interleaved);
    }

    static TensorDescriptor storage(ComplexPrecision precision, long elements) {
        return new TensorDescriptor(carrier(precision), Shape.of(Math.multiplyExact(2, elements)));
    }

    private static DataType carrier(ComplexPrecision precision) {
        return switch (precision) {
            case COMPLEX64 -> DataType.FLOAT32;
            case COMPLEX128 -> DataType.FLOAT64;
        };
    }
}
