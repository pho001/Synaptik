package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.ops.FourierOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Objects;

import static io.github.pho001.synaptik.signal.SignalShapes.extent;
import static io.github.pho001.synaptik.signal.SignalShapes.integer;
import static io.github.pho001.synaptik.signal.SignalShapes.reshape;
import static io.github.pho001.synaptik.signal.SignalShapes.runtimeShape;

/** One-dimensional transforms of real or complex signals, independently batched along all other axes. */
public final class Fourier {
    private Fourier() {}

    /** Transform direction and spectrum layout. */
    public enum Mode {
        /** Full spectrum from one real component or two complex components. */
        FORWARD(false, false),
        /** Full inverse transform from one real component or two complex components. */
        INVERSE(true, false),
        /** Nonnegative frequency bins of a one-component real signal. */
        RFFT(false, true),
        /** Real signal from nonnegative frequency bins packed as real/imaginary pairs. */
        IRFFT(true, true);

        private final boolean inverse;
        private final boolean onesided;

        Mode(boolean inverse, boolean onesided) {
            this.inverse = inverse;
            this.onesided = onesided;
        }
    }

    private record Length(Tensor value, Dimension dimension) {}

    /** Transforms a fixed axis with the default transform length. */
    public static Tensor transform(Tensor input, long axis, Mode mode) {
        return transform(input, axis, null, mode);
    }

    /** Transforms a fixed axis, cropping or zero-padding to the given positive length. */
    public static Tensor transform(Tensor input, long axis, long length, Mode mode) {
        if (length <= 0) throw new IllegalArgumentException("Fourier length must be positive");
        return transform(input, axis, integer(length), new StaticDimension(length), mode);
    }

    /**
     * Transforms a fixed axis with an optional scalar length. The last axis holds real or
     * real/imaginary components and cannot be transformed. A null length uses the selected
     * extent, except for IRFFT which uses twice the number of bins minus two.
     */
    public static Tensor transform(Tensor input, long axis, Tensor length, Mode mode) {
        return transform(input, axis, length, length == null ? null : SignalShapes.dimension(length), mode);
    }

    /** Like {@link #transform(Tensor, long, Tensor, Mode)}, with a proven descriptor for the explicit length. */
    public static Tensor transform(Tensor input, long axis, Tensor length, Dimension knownLength, Mode mode) {
        return transform(input, axis, null, length, knownLength, mode);
    }

    /** Like {@link #transform(Tensor, long, Tensor, Mode)}, with the axis supplied by an integer scalar. */
    public static Tensor transform(Tensor input, Tensor axis, Tensor length, Mode mode) {
        return transform(input, axis, length, length == null ? null : SignalShapes.dimension(length), mode);
    }

    /** Like {@link #transform(Tensor, Tensor, Tensor, Mode)}, with a proven descriptor for the explicit length. */
    public static Tensor transform(Tensor input, Tensor axis, Tensor length, Dimension knownLength, Mode mode) {
        SignalShapes.requireIntegerScalar(axis, "Fourier axis");
        var fixedAxis = SignalShapes.literal(axis);
        if (fixedAxis != null) return transform(input, fixedAxis.longValue(), length, knownLength, mode);
        return transform(input, 0, axis.cast(DataType.INT64), length, knownLength, mode);
    }

    private static Tensor transform(Tensor input, long fixedAxis, Tensor runtimeAxis, Tensor lengthOperand,
                                    Dimension knownLength, Mode mode) {
        Objects.requireNonNull(mode, "mode");
        var shape = input.descriptor().shape();
        if (!shape.isRanked() || shape.rank() < 2)
            throw new IllegalArgumentException("Fourier transform needs a signal axis and a trailing component axis");
        int rank = shape.rank();
        var widthDim = shape.dimension(-1);
        boolean realOutput = mode == Mode.IRFFT;
        int outputWidth = realOutput ? 1 : 2;
        int requiredWidth = realOutput ? 2 : 1;
        Tensor width = null;
        Tensor validWidth = null;
        if (widthDim instanceof StaticDimension fixed) {
            if (mode.onesided ? fixed.size() != requiredWidth : fixed.size() != 1 && fixed.size() != 2)
                throw new IllegalArgumentException("Invalid number of packed Fourier components: " + fixed.size());
        } else {
            width = extent(input, rank - 1);
            validWidth = mode.onesided ? width.equalTo(integer(requiredWidth))
                    : width.greaterOrEqual(integer(1)).logicalAnd(width.lessOrEqual(integer(2)));
        }
        var requested = explicitLength(lengthOperand, knownLength);
        if (runtimeAxis == null) {
            int selected = axis(rank, fixedAxis);
            var sourceLength = extent(input, selected);
            var length = requested != null ? requested : defaultLength(sourceLength, shape.dimension(selected), realOutput);
            var result = FourierOps.transform(input, selected, sourceLength, length.value, length.dimension,
                    mode.inverse, mode.onesided, SignalShapes::range);
            var check = validWidth;
            if (length.dimension != null && !length.dimension.isStatic() && (requested != null || realOutput)) {
                var positive = length.value.greaterThan(integer(0));
                check = check == null ? positive : check.logicalAnd(positive);
            }
            if (check == null) return result;
            // Keep length and packing checks live even if only the result's shape is published.
            var extents = new Tensor[rank];
            for (int i = 0; i < rank - 1; i++) extents[i] = extent(input, i);
            extents[selected] = outputLength(length.value, mode);
            extents[rank - 1] = integer(outputWidth);
            extents[0] = Tensor.where(check, extents[0], integer(-2));
            return reshape(result, extents, validWidth == null ? result.descriptor().shape() : runtimeShape(rank));
        }

        // Flatten axes on either side of the selected axis. All shape controls are derived
        // from the original descriptor, not from the result of a runtime reshape.
        var validAxis = runtimeAxis.greaterOrEqual(integer(-rank)).logicalAnd(runtimeAxis.lessThan(integer(rank - 1)))
                .logicalAnd(runtimeAxis.notEqualTo(integer(-1)));
        var selected = Tensor.where(runtimeAxis.lessThan(integer(0)), runtimeAxis.add(ScalarValue.int64(rank)), runtimeAxis);
        var safeAxis = selected.maximum(integer(0)).minimum(integer(rank - 2));
        var extents = SignalShapes.extents(input, 0, rank - 1);
        var sourceLength = extents.gather(safeAxis, 0);
        var dims = runtimeShape(3).dimensions();
        var flatShape = Shape.ofDimensions(dims.get(0), dims.get(1), dims.get(2), widthDim);
        var length = requested != null ? requested : defaultLength(sourceLength, dims.get(1), realOutput);
        var valid = validAxis.logicalAnd(length.value.greaterThan(integer(0)));
        if (validWidth != null) valid = valid.logicalAnd(validWidth);
        var outer = integer(1);
        var inner = integer(1);
        var resultExtents = new Tensor[rank];
        var outputLength = outputLength(length.value, mode);
        for (int i = 0; i < rank - 1; i++) {
            var size = shape.dimension(i).staticSize();
            var extent = size.isPresent() ? integer(size.getAsLong()) : extents.select(0, i);
            var coordinate = integer(i);
            outer = outer.mul(Tensor.where(selected.greaterThan(coordinate), extent, integer(1)));
            inner = inner.mul(Tensor.where(selected.lessThan(coordinate), extent, integer(1)));
            resultExtents[i] = Tensor.where(selected.equalTo(coordinate), outputLength, extent);
        }
        resultExtents[rank - 1] = integer(outputWidth);
        resultExtents[0] = Tensor.where(valid, resultExtents[0], integer(-2));
        var flat = reshape(input, new Tensor[]{Tensor.where(valid, outer, integer(-2)), sourceLength, inner,
                width == null ? extent(input, rank - 1) : width}, flatShape);
        var result = FourierOps.transform(flat, 1, sourceLength, length.value, length.dimension,
                mode.inverse, mode.onesided, SignalShapes::range);
        return reshape(result, resultExtents, runtimeShape(rank));
    }

    private static Length explicitLength(Tensor input, Dimension knownLength) {
        if (input == null) {
            if (knownLength != null) throw new IllegalArgumentException("Fourier length descriptor needs an explicit length");
            return null;
        }
        SignalShapes.requireIntegerScalar(input, "Fourier length");
        var literal = SignalShapes.literal(input);
        if (literal != null && literal <= 0 || knownLength instanceof StaticDimension fixed && fixed.size() <= 0)
            throw new IllegalArgumentException("Fourier length must be positive");
        return knownLength instanceof StaticDimension fixed ? new Length(integer(fixed.size()), fixed)
                : new Length(input.cast(DataType.INT64), knownLength);
    }

    private static Length defaultLength(Tensor sourceLength, Dimension dimension, boolean irfft) {
        if (!irfft) return new Length(sourceLength, dimension);
        if (dimension instanceof StaticDimension fixed && fixed.size() <= 1)
            throw new IllegalArgumentException("Default IRFFT length needs at least two frequency bins");
        var length = sourceLength.sub(ScalarValue.int64(1)).mul(ScalarValue.int64(2));
        return new Length(length, DimensionExpressions.multiply(DimensionExpressions.addConstant(dimension, -1), 2));
    }

    private static Tensor outputLength(Tensor length, Mode mode) {
        return mode != Mode.RFFT ? length
                : new TensorProducer(new ElementwiseOperation.PositiveIntDivide(2), List.of(length)).output(0)
                        .add(ScalarValue.int64(1));
    }

    private static int axis(int rank, long axis) {
        if (axis < -rank || axis >= rank - 1 || axis == -1)
            throw new IllegalArgumentException("Invalid Fourier axis: " + axis);
        return (int) (axis < 0 ? axis + rank : axis);
    }
}
