package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.function.BiPredicate;

/** Keeps unresolved extent constraints in the tensor graph without rebinding public input symbols. */
public final class ExtentChecks {
    private final BiPredicate<Dimension, Dimension> sameExtent;
    private Tensor invalid;

    public ExtentChecks(BiPredicate<Dimension, Dimension> sameExtent) { this.sameExtent = sameExtent; }

    public boolean equal(Dimension actual, Dimension expected) {
        return actual.equals(expected) || sameExtent.test(actual, expected);
    }

    public void reject(Tensor condition) { invalid = invalid == null ? condition : invalid.logicalOr(condition); }

    public void match(Tensor input, int axis, Dimension expected, Tensor extent, String message) {
        var actual = input.descriptor().shape().dimension(axis);
        if (equal(actual, expected)) return;
        if (actual.isStatic() && expected.isStatic()) throw new IllegalArgumentException(message);
        reject(RuntimeShapeOps.extent(input, axis).notEqualTo(extent));
    }

    public void positive(Tensor input, int axis, String message) {
        var fixed = input.descriptor().shape().dimension(axis).staticSize();
        if (fixed.isEmpty()) reject(RuntimeShapeOps.extent(input, axis).lessOrEqual(Tensor.scalar(ScalarValue.int64(0))));
        else if (fixed.getAsLong() <= 0) throw new IllegalArgumentException(message);
    }

    public Tensor checkedZero() { return invalid == null ? null : checkedIndexZero(invalid); }

    public static Tensor checkedIndexZero(Tensor invalid) {
        return Tensor.full(Shape.of(1), ScalarValue.int64(0)).gather(invalid.cast(DataType.INT64), 0);
    }

    public static Tensor checkedView(Tensor input, Shape target, Tensor sizes, Tensor checked) {
        if (checked == null && input.descriptor().shape().equals(target)) return input;
        return RuntimeShapeOps.reshape(input, checked == null ? sizes : sizes.add(checked), true, target);
    }
}
