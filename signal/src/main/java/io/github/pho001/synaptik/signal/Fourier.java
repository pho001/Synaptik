package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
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

/** Fourier transforms, frequency grids and spectrum shifts. */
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

    /** Scaling relative to the product of the transformed lengths. The result retains the input dtype. */
    public enum Normalization {
        /** Scales the inverse by 1/N. The forward transform is unscaled. */
        BACKWARD,
        /** Scales the forward transform by 1/N. The inverse is unscaled. */
        FORWARD,
        /** Scales both transforms by 1/sqrt(N). */
        ORTHO
    }

    /**
     * Returns the smallest power-of-two length greater than or equal to {@code target}
     * for the native radix-2 FFT.
     * @throws IllegalArgumentException if the target is nonpositive or the result exceeds {@code Long.MAX_VALUE}
     */
    public static long nextFastLen(long target) {
        long previous = prevFastLen(target);
        if (previous == target) return target;
        if (previous > Long.MAX_VALUE / 2)
            throw new IllegalArgumentException("The next fast Fourier length exceeds Long.MAX_VALUE");
        return previous * 2;
    }

    /**
     * Returns the largest power-of-two length less than or equal to {@code target}
     * for the native radix-2 FFT.
     * @throws IllegalArgumentException if the target is nonpositive
     */
    public static long prevFastLen(long target) {
        if (target <= 0) throw new IllegalArgumentException("Fourier target length must be positive");
        return Long.highestOneBit(target);
    }

    /** Returns the next length composed of small factors, using the real or complex FFT radices. */
    public static long nextFastLen(long target, boolean real) {
        return smoothLength(target, real, true);
    }

    /** Returns the previous length composed of small factors, using the real or complex FFT radices. */
    public static long prevFastLen(long target, boolean real) {
        return smoothLength(target, real, false);
    }

    private static long smoothLength(long target, boolean real, boolean next) {
        if (target < 0) throw new IllegalArgumentException("FFT target must be nonnegative.");
        if (target <= 1) return target;
        var primes = real ? new int[]{5, 3} : new int[]{11, 7, 5, 3};
        long result = searchSmooth(primes, 0, 1, target, next, next ? 0 : 1);
        if (result == 0) throw new IllegalArgumentException("The next fast Fourier length exceeds Long.MAX_VALUE.");
        return result;
    }

    private static long searchSmooth(int[] primes, int index, long product, long target, boolean next, long best) {
        if (index == primes.length) {
            long ratio = next ? 1 + (target - 1) / product : target / product;
            long pow = Long.highestOneBit(ratio);
            if (next && pow < ratio) {
                if (pow > Long.MAX_VALUE / 2) return best;
                pow *= 2;
            }
            if (pow > Long.MAX_VALUE / product) return best;
            long candidate = product * pow;
            return next ? best == 0 || candidate < best ? candidate : best : Math.max(best, candidate);
        }
        int prime = primes[index];
        while (next ? best == 0 || product < best : product <= target) {
            best = searchSmooth(primes, index + 1, product, target, next, best);
            if (product >= target || product > Long.MAX_VALUE / prime) break;
            product *= prime;
        }
        return best;
    }

    /** Returns the full FFT frequency grid in cycles per sample. */
    public static Tensor fftfreq(long length) { return fftfreq(length, 1.0); }

    /** Returns full FFT frequencies in cycles per spacing unit, with the even-length Nyquist bin negative. */
    public static Tensor fftfreq(long length, double sampleSpacing) {
        return fftfreq(length, sampleSpacing, DataType.FLOAT64);
    }

    /**
     * Builds the full FFT frequency grid. An even-length grid has a negative Nyquist bin.
     * @param length positive transform length
     * @param sampleSpacing finite, positive interval between samples
     * @param outputType FLOAT32 or FLOAT64
     * @return frequencies in cycles per spacing unit, rounded to the requested type
     * @throws IllegalArgumentException for invalid arguments or an unrepresentable frequency range
     */
    public static Tensor fftfreq(long length, double sampleSpacing, DataType outputType) {
        return frequencyGrid(length, sampleSpacing, outputType, false);
    }

    /** Returns the one-sided FFT frequency grid in cycles per sample. */
    public static Tensor rfftfreq(long length) { return rfftfreq(length, 1.0); }

    /** Returns the nonnegative FFT frequencies, including positive Nyquist for an even length. */
    public static Tensor rfftfreq(long length, double sampleSpacing) {
        return rfftfreq(length, sampleSpacing, DataType.FLOAT64);
    }

    /**
     * Builds the nonnegative real FFT frequency grid. An even-length grid includes positive Nyquist.
     * @param length positive transform length
     * @param sampleSpacing finite, positive interval between samples
     * @param outputType FLOAT32 or FLOAT64
     * @return nonnegative frequencies in cycles per spacing unit, rounded to the requested type
     * @throws IllegalArgumentException for invalid arguments or an unrepresentable frequency range
     */
    public static Tensor rfftfreq(long length, double sampleSpacing, DataType outputType) {
        return frequencyGrid(length, sampleSpacing, outputType, true);
    }

    private static Tensor frequencyGrid(long length, double spacing, DataType outputType, boolean oneSided) {
        if (outputType != DataType.FLOAT32 && outputType != DataType.FLOAT64)
            throw new IllegalArgumentException("FFT frequencies require FLOAT32 or FLOAT64 output.");
        if (length <= 0) throw new IllegalArgumentException("Fourier length must be positive");
        if (!Double.isFinite(spacing) || !(spacing > 0))
            throw new IllegalArgumentException("Sample spacing must be finite and positive");
        double step = (1.0 / length) / spacing;
        double largest = step * (length / 2);
        if (!Double.isFinite(step) || !Double.isFinite(largest)
                || outputType == DataType.FLOAT32 && !Float.isFinite((float) largest))
            throw new IllegalArgumentException("The frequency grid must be representable");
        var bins = Tensor.iota(Shape.of(oneSided ? length / 2 + 1 : length), 0, DataType.INT64);
        if (!oneSided) bins = Tensor.where(bins.lessThan(integer(length - length / 2)), bins, bins.sub(integer(length)));
        var grid = bins.cast(DataType.FLOAT64).mul(step);
        return outputType == DataType.FLOAT64 ? grid : grid.cast(outputType);
    }

    /** Moves zero frequency to the center of the selected axes. With no axes, shifts every tensor axis. */
    public static Tensor fftshift(Tensor input, int... axes) { return shift(input, false, axes); }

    /** Reverses {@link #fftshift(Tensor, int...)} on the selected axes. */
    public static Tensor ifftshift(Tensor input, int... axes) { return shift(input, true, axes); }

    private static Tensor shift(Tensor input, boolean inverse, int[] axes) {
        var shape = input.descriptor().shape();
        for (int selected : selectedAxes(shape, axes, false)) {
            var dimension = shape.dimension(selected);
            if (dimension instanceof StaticDimension fixed) {
                long length = fixed.size();
                if (length <= 1) continue;
                long split = inverse ? length / 2 : length - length / 2;
                input = Tensor.concat(selected, input.sliceAxis(selected, split, length), input.sliceAxis(selected, 0, split));
            } else {
                var length = extent(input, selected);
                var half = new TensorProducer(new ElementwiseOperation.PositiveIntDivide(2), List.of(length)).output(0);
                var pivot = inverse ? length.sub(half) : half;
                var index = new TensorProducer(new Operation.IotaFromSize(Shape.ofDimensions(dimension)),
                        List.of(length.expandDims(0))).output(0);
                var rotated = Tensor.where(index.lessThan(pivot), index.add(length.sub(pivot)), index.sub(pivot));
                input = input.gather(rotated, selected);
            }
        }
        return input;
    }

    private record Length(Tensor value, Dimension dimension) {}

    /** Transforms a fixed axis with the default transform length. */
    public static Tensor transform(Tensor input, long axis, Mode mode) {
        return transform(input, axis, null, mode);
    }

    /** Transforms a fixed axis with its default length and the selected normalization. */
    public static Tensor transform(Tensor input, long axis, Mode mode, Normalization normalization) {
        return transform(input, axis, null, mode, normalization);
    }

    /** Transforms a fixed axis, cropping or zero-padding to the given positive length. */
    public static Tensor transform(Tensor input, long axis, long length, Mode mode) {
        return transform(input, axis, length, mode, Normalization.BACKWARD);
    }

    /** Transforms a fixed axis with an explicit length and the selected normalization. */
    public static Tensor transform(Tensor input, long axis, long length, Mode mode, Normalization normalization) {
        if (length <= 0) throw new IllegalArgumentException("Fourier length must be positive");
        return transform(input, axis, null, integer(length), new StaticDimension(length), mode, normalization);
    }

    /**
     * Transforms a fixed axis with an optional scalar length. The last axis holds real or
     * real/imaginary components and cannot be transformed. A null length uses the selected
     * extent, except for IRFFT which uses twice the number of bins minus two.
     */
    public static Tensor transform(Tensor input, long axis, Tensor length, Mode mode) {
        return transform(input, axis, length, mode, Normalization.BACKWARD);
    }

    /** Transforms a fixed axis with an optional scalar length and the selected normalization. */
    public static Tensor transform(Tensor input, long axis, Tensor length, Mode mode, Normalization normalization) {
        return transform(input, axis, null, length, length == null ? null : SignalShapes.dimension(length), mode, normalization);
    }

    /** Like {@link #transform(Tensor, long, Tensor, Mode)}, with a proven descriptor for the explicit length. */
    public static Tensor transform(Tensor input, long axis, Tensor length, Dimension knownLength, Mode mode) {
        return transform(input, axis, null, length, knownLength, mode, Normalization.BACKWARD);
    }

    /** Like {@link #transform(Tensor, long, Tensor, Mode)}, with the axis supplied by an integer scalar. */
    public static Tensor transform(Tensor input, Tensor axis, Tensor length, Mode mode) {
        return transform(input, axis, length, mode, Normalization.BACKWARD);
    }

    /** Transforms a scalar-selected axis and length with the selected normalization. */
    public static Tensor transform(Tensor input, Tensor axis, Tensor length, Mode mode, Normalization normalization) {
        return transform(input, axis, length, length == null ? null : SignalShapes.dimension(length), mode, normalization);
    }

    /** Like {@link #transform(Tensor, Tensor, Tensor, Mode)}, with a proven descriptor for the explicit length. */
    public static Tensor transform(Tensor input, Tensor axis, Tensor length, Dimension knownLength, Mode mode) {
        return transform(input, axis, length, knownLength, mode, Normalization.BACKWARD);
    }

    private static Tensor transform(Tensor input, Tensor axis, Tensor length, Dimension knownLength, Mode mode,
                                    Normalization normalization) {
        SignalShapes.requireIntegerScalar(axis, "Fourier axis");
        var fixedAxis = SignalShapes.literal(axis);
        if (fixedAxis != null) return transform(input, fixedAxis, null, length, knownLength, mode, normalization);
        return transform(input, 0, axis.cast(DataType.INT64), length, knownLength, mode, normalization);
    }

    private static Tensor transform(Tensor input, long fixedAxis, Tensor runtimeAxis, Tensor lengthOperand,
                                    Dimension knownLength, Mode mode, Normalization normalization) {
        Objects.requireNonNull(mode, "mode");
        Objects.requireNonNull(normalization, "normalization");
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
            var result = transformAndNormalize(input, selected, sourceLength, length, mode, normalization);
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
        var result = transformAndNormalize(flat, 1, sourceLength, length, mode, normalization);
        return reshape(result, resultExtents, runtimeShape(rank));
    }

    private static Tensor transformAndNormalize(Tensor input, int axis, Tensor sourceLength, Length length,
                                                Mode mode, Normalization normalization) {
        var work = normalizationInput(input, normalization);
        var result = FourierOps.transform(work, axis, sourceLength, length.value, length.dimension,
                mode.inverse, mode.onesided, SignalShapes::range);
        if (normalization == Normalization.BACKWARD) return result;
        var scale = length.value.cast(DataType.FLOAT64);
        if (normalization == Normalization.ORTHO) scale = scale.sqrt();
        var scaled = mode.inverse ? result.mul(scale) : result.div(scale);
        return work == input ? scaled : scaled.cast(input.descriptor().dataType());
    }

    // Keep the FFT's working precision until scaling is complete, including across selected axes.
    private static Tensor normalizationInput(Tensor input, Normalization normalization) {
        if (normalization == Normalization.BACKWARD) return input;
        return switch (input.descriptor().dataType()) {
            case FLOAT16, BFLOAT16, FLOAT32 -> input.cast(DataType.FLOAT64);
            default -> input;
        };
    }

    /** Transforms packed Hermitian samples along the last signal axis with the default even length. */
    public static Tensor hfft(Tensor input) { return hfft(input, -2); }

    /** Transforms packed Hermitian samples into a real spectrum of length {@code 2 * (bins - 1)}. */
    public static Tensor hfft(Tensor input, int axis) { return hfftn(input, axis); }

    /** Transforms packed Hermitian samples into a real spectrum of the requested length. */
    public static Tensor hfft(Tensor input, int axis, long length) {
        return hfft(input, axis, length, Normalization.BACKWARD);
    }

    /** Transforms packed Hermitian samples with explicit length and normalization. */
    public static Tensor hfft(Tensor input, int axis, long length, Normalization normalization) {
        return hfftn(input, new int[]{axis}, new long[]{length}, normalization);
    }

    /** Inverts a real spectrum along the last signal axis into packed Hermitian samples. */
    public static Tensor ihfft(Tensor input) { return ihfft(input, -2); }

    /** Inverts a real spectrum into {@code length / 2 + 1} complex samples along the selected axis. */
    public static Tensor ihfft(Tensor input, int axis) { return ihfftn(input, axis); }

    /** Inverts a real spectrum cropped or zero-padded to the requested length. */
    public static Tensor ihfft(Tensor input, int axis, long length) {
        return ihfft(input, axis, length, Normalization.BACKWARD);
    }

    /** Inverts a real spectrum with explicit length and normalization. */
    public static Tensor ihfft(Tensor input, int axis, long length, Normalization normalization) {
        return ihfftn(input, new int[]{axis}, new long[]{length}, normalization);
    }

    /** Transforms packed Hermitian samples with default lengths and backward normalization. */
    public static Tensor hfftn(Tensor input, int... axes) {
        return hfftn(input, axes, null, Normalization.BACKWARD);
    }

    /**
     * Transforms packed Hermitian samples on distinct axes, or all signal axes if omitted.
     * The last selected axis contains the half-grid. Pass its full length explicitly for odd grids.
     * A null lengths array uses the default lengths. The output has one real component.
     */
    public static Tensor hfftn(Tensor input, int[] axes, long[] lengths, Normalization normalization) {
        return transformNd(conjugate(requireComplexPacking(input)), axes, lengths, Mode.IRFFT,
                reverseNormalization(normalization));
    }

    /** Inverts a real spectrum with default lengths and backward normalization. */
    public static Tensor ihfftn(Tensor input, int... axes) {
        return ihfftn(input, axes, null, Normalization.BACKWARD);
    }

    /**
     * Inverts a real spectrum on distinct axes, or all signal axes if omitted.
     * The input has one real component. The output packs real and imaginary values
     * and retains only the nonnegative indices along the last selected axis.
     */
    public static Tensor ihfftn(Tensor input, int[] axes, long[] lengths, Normalization normalization) {
        return conjugate(transformNd(input, axes, lengths, Mode.RFFT, reverseNormalization(normalization)));
    }

    private static Normalization reverseNormalization(Normalization normalization) {
        // Conjugation lets the real inverse FFT implement the Hermitian forward direction, and vice versa.
        return switch (normalization) {
            case BACKWARD -> Normalization.FORWARD;
            case FORWARD -> Normalization.BACKWARD;
            case ORTHO -> Normalization.ORTHO;
        };
    }

    private static Tensor conjugate(Tensor input) {
        return Tensor.stack(-1, input.select(-1, 0), input.select(-1, 1).neg());
    }

    /** Transforms the selected axes with default lengths and backward normalization. */
    public static Tensor transformNd(Tensor input, Mode mode, int... axes) {
        return transformNd(input, mode, Normalization.BACKWARD, axes);
    }

    /** Transforms distinct axes with default lengths. With no axes, transforms all axes before the component axis. */
    public static Tensor transformNd(Tensor input, Mode mode, Normalization normalization, int... axes) {
        return transformNd(input, axes, null, mode, normalization);
    }

    /**
     * Transforms distinct axes with one output length per axis, cropping or padding as needed.
     * A null lengths array uses the default lengths. RFFT and IRFFT pack or unpack the last selected axis.
     * The component axis is always the last tensor axis and is excluded from all transforms.
     */
    public static Tensor transformNd(Tensor input, int[] axes, long[] lengths, Mode mode, Normalization normalization) {
        Objects.requireNonNull(mode, "mode");
        Objects.requireNonNull(normalization, "normalization");
        var selected = selectedAxes(input.descriptor().shape(), axes, true);
        long[] sizes = new long[selected.length];
        if (lengths != null) {
            if (lengths.length != selected.length) throw new IllegalArgumentException("Expected one transform length per axis");
            for (int i = 0; i < lengths.length; i++) {
                if (lengths[i] <= 0) throw new IllegalArgumentException("Fourier length must be positive");
                sizes[i] = lengths[i];
            }
        }
        int last = selected.length - 1;
        var result = normalizationInput(input, normalization);
        if (mode == Mode.RFFT) result = transformAxis(result, selected[last], sizes[last], mode, normalization);
        if (mode == Mode.IRFFT && last > 0) result = requireComplexPacking(result);
        int complexAxes = mode.onesided ? last : selected.length;
        var complexMode = mode.inverse ? Mode.INVERSE : Mode.FORWARD;
        for (int i = 0; i < complexAxes; i++) {
            result = transformAxis(result, selected[i], sizes[i], complexMode, normalization);
        }
        if (mode == Mode.IRFFT) result = transformAxis(result, selected[last], sizes[last], mode, normalization);
        var type = input.descriptor().dataType();
        return result.descriptor().dataType() == type ? result : result.cast(type);
    }

    private static Tensor transformAxis(Tensor input, int axis, long length, Mode mode, Normalization normalization) {
        return length == 0 ? transform(input, axis, mode, normalization) : transform(input, axis, length, mode, normalization);
    }

    private static Tensor requireComplexPacking(Tensor input) {
        var shape = input.descriptor().shape();
        if (!shape.isRanked() || shape.rank() < 2)
            throw new IllegalArgumentException("Expected ranked input with signal axes");
        int components = shape.rank() - 1;
        if (shape.dimension(components) instanceof StaticDimension fixed) {
            if (fixed.size() != 2) throw new IllegalArgumentException("Expected two packed Fourier components");
            return input;
        }
        var extents = new Tensor[shape.rank()];
        for (int i = 0; i < extents.length; i++) extents[i] = extent(input, i);
        extents[0] = Tensor.where(extents[components].equalTo(integer(2)), extents[0], integer(-2));
        return reshape(input, extents, shape);
    }

    static int[] selectedAxes(Shape shape, int[] axes, boolean packed) {
        if (!shape.isRanked() || packed && shape.rank() < 2)
            throw new IllegalArgumentException("Expected ranked input with signal axes");
        int rank = shape.rank();
        int limit = packed ? rank - 1 : rank;
        if (axes.length == 0) {
            var all = new int[limit];
            for (int i = 0; i < limit; i++) all[i] = i;
            return all;
        }
        var selected = new int[axes.length];
        var seen = new boolean[limit];
        for (int i = 0; i < axes.length; i++) {
            int axis = axes[i] < 0 ? axes[i] + rank : axes[i];
            if (axis < 0 || axis >= limit || seen[axis])
                throw new IllegalArgumentException("Invalid or repeated Fourier axis: " + axes[i]);
            seen[axis] = true;
            selected[i] = axis;
        }
        return selected;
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
