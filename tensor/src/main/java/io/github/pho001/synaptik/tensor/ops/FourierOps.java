package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearInference;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.function.Function;

/** Fourier transforms of tensors with a final axis packing the real and optional imaginary component. */
public final class FourierOps {
    private FourierOps() {}

    private record Parts(Tensor real, Tensor imaginary) {}
    private record Stage(long half, Parts twiddle) {}
    private record RadixPlan(long length, List<Stage> stages) {}

    /**
     * Transforms one signal axis, leaving all other signal axes independently batched.
     *
     * @param input a floating-point signal with final extent one (real) or two (complex)
     * @param axis signal axis, excluding the final component axis
     * @param sourceLength INT64 scalar giving the original extent of the signal axis
     * @param length INT64 scalar giving the positive transform length (before any one-sided packing)
     * @param knownLength transform length derived from descriptors or constants, or null for a value-dependent length
     * @param inverse whether to compute the inverse, normalized by the transform length
     * @param onesided whether to produce an RFFT spectrum or consume an IRFFT spectrum
     * @param iota constructor used only for value-dependent INT64 extents; may be null with a descriptor-derived length
     * @return transform with final extent two, or one for IRFFT
     */
    public static Tensor transform(Tensor input, int axis, Tensor sourceLength, Tensor length, Dimension knownLength,
                                   boolean inverse, boolean onesided, Function<Tensor, Tensor> iota) {
        var inputShape = input.descriptor().shape();
        int componentAxis = inputShape.rank() - 1;
        axis = inputShape.normalizeAxis(axis);
        if (axis == componentAxis) throw new IllegalArgumentException("Fourier axis cannot be the component axis");
        var resultType = input.descriptor().dataType();
        if (!resultType.isFloating() || resultType.bitWidth() < 16)
            throw new IllegalArgumentException("Unsupported Fourier dtype: " + resultType);
        boolean irfft = inverse && onesided;
        boolean rfft = !inverse && onesided;
        long width = inputShape.dimension(componentAxis).staticSize().orElse(0);
        if (inputShape.dimension(componentAxis) instanceof StaticDimension
                && (width != 1 && width != 2 || rfft && width != 1 || irfft && width != 2))
            throw new IllegalArgumentException("Invalid number of packed Fourier components: " + width);
        long fixed = knownLength == null ? -1 : knownLength.staticSize().orElse(-1);
        if (fixed == 0) throw new IllegalArgumentException("Fourier transform length must be positive");
        boolean unchanged = sourceLength == length || inputShape.dimension(axis).equals(knownLength);
        if (knownLength == null) length = Tensor.where(length.greaterThan(integer(0)), length, integer(-1));

        var order = axisLast(componentAxis, axis);
        if (fixed > 0) {
            var fft = new LinearOperation.Fourier(fixed, inverse, onesided);
            // Normalize an unknown component extent before it reaches the fixed-shape FFT.
            if (width != 1 && width != 2) {
                var real = input.select(componentAxis, 0);
                input = rfft ? real.expandDims(-1) : Tensor.stack(-1, real, imaginaryComponent(input, componentAxis));
            }
            int[] axes = Arrays.copyOf(order, order.length + 1);
            axes[componentAxis] = componentAxis;
            var packed = input.permute(axes).cast(DataType.FLOAT64);
            long required = irfft ? fixed / 2 + 1 : fixed;
            var source = inputShape.dimension(axis).staticSize();
            if (source.isEmpty()) {
                var positions = Tensor.iota(Shape.of(required), 0, DataType.INT64);
                packed = padAxis(packed, componentAxis - 1, 1).gather(positions.minimum(sourceLength), -2);
            } else if (source.getAsLong() < required) {
                packed = padAxis(packed, componentAxis - 1, required - source.getAsLong());
            } else if (source.getAsLong() > required) {
                packed = packed.sliceAxis(-2, 0, required);
            }
            int[] restore = new int[axes.length];
            for (int i = 0; i < axes.length; i++) restore[axes[i]] = i;
            return new TensorProducer(fft, List.of(packed)).output(0).permute(restore).cast(resultType);
        }
        // Cancellation in spectra (including zero bins of large float32 ramps) needs double accumulation.
        var real = input.select(componentAxis, 0).cast(DataType.FLOAT64).permute(order);
        Tensor imaginary = null;
        if (!rfft && width != 1) {
            imaginary = (width == 2 ? input.select(componentAxis, 1) : imaginaryComponent(input, componentAxis))
                    .cast(DataType.FLOAT64);
            imaginary = imaginary.permute(order);
        }

        var result = portable(real, imaginary, sourceLength, length, knownLength, inverse, onesided, unchanged, iota);
        int[] restore = new int[order.length];
        for (int i = 0; i < order.length; i++) restore[order[i]] = i;
        real = result.real.permute(restore).cast(resultType);
        return irfft ? real.expandDims(-1) : Tensor.stack(-1, real, result.imaginary.permute(restore).cast(resultType));
    }

    private static Tensor imaginaryComponent(Tensor input, int axis) {
        var count = new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(input)).output(0).squeeze(0);
        var imag = input.gather(count.sub(ScalarValue.int64(1)), axis);
        return Tensor.where(count.equalTo(integer(2)), imag, Tensor.scalar(ScalarValue.zero(imag.descriptor().dataType())));
    }

    /**
     * Expands a fixed-length transform over the penultimate axis into real tensor operations.
     * @param fft transform direction, length and spectrum layout
     * @param input normalized FLOAT64 tensor with a final component axis
     * @return the packed transform in the same layout as the primitive
     */
    public static Tensor decompose(LinearOperation.Fourier fft, Tensor input) {
        LinearInference.infer(fft, List.of(input.descriptor()));
        boolean irfft = fft.onesided() && fft.inverse();
        var size = new StaticDimension(fft.length());
        var imaginary = input.descriptor().shape().dimension(-1).staticSize().orElseThrow() == 1 ? null : input.select(-1, 1);
        var result = portable(input.select(-1, 0), imaginary,
                integer(irfft ? fft.length() / 2 + 1 : fft.length()), integer(fft.length()), size,
                fft.inverse(), fft.onesided(), true, null);
        return irfft ? result.real.expandDims(-1) : Tensor.stack(-1, result.real, result.imaginary);
    }

    private static Parts portable(Tensor real, Tensor imaginary, Tensor sourceLength, Tensor length,
                                  Dimension knownLength, boolean inverse, boolean onesided, boolean unchanged,
                                  Function<Tensor, Tensor> iota) {
        long fixed = knownLength == null ? -1 : knownLength.staticSize().orElse(-1);
        boolean powerOfTwo = fixed > 0 && Long.bitCount(fixed) == 1;
        boolean irfft = inverse && onesided, rfft = !inverse && onesided;
        // A source width differing from the transform width is truncated or zero-padded before the FFT.
        Tensor positions = irfft || !unchanged || !powerOfTwo
                ? coordinates(length, knownLength, iota) : null;
        Tensor inputCoordinates = positions;
        Tensor conjugateWeights = null;
        if (irfft && fixed > 0) {
            long bins = fixed / 2 + 1;
            long end = fixed % 2 == 0 ? bins - 1 : bins;
            if (!powerOfTwo && fixed <= 32) {
                // In the direct inverse, conjugate bins contribute twice the real part.
                inputCoordinates = Tensor.iota(Shape.of(bins), 0, DataType.INT64);
                var paired = inputCoordinates.greaterThan(integer(0)).logicalAnd(inputCoordinates.lessThan(integer(end)));
                conjugateWeights = paired.cast(DataType.FLOAT64).add(1).expandDims(1);
                imaginary = Tensor.where(paired, imaginary, zero());
            } else if (end > 1) {
                var middle = imaginary.sliceAxis(-1, 1, end);
                real = Tensor.concat(-1, real, real.sliceAxis(-1, 1, end).flip(-1));
                var leadingZero = new long[middle.descriptor().shape().rank()];
                leadingZero[leadingZero.length - 1] = 1;
                var half = middle.pad(leadingZero, fixed % 2 == 0 ? leadingZero : new long[leadingZero.length],
                        ScalarValue.float64(0));
                imaginary = Tensor.concat(-1, half, middle.flip(-1).neg());
            } else {
                imaginary = Tensor.where(real.isFinite(), zero(), zero());
            }
        } else if (irfft) {
            var mirrored = length.sub(positions);
            var offsets = positions.minimum(mirrored);
            var clipped = offsets.minimum(sourceLength);
            real = padLast(real, 1).gather(clipped, -1);
            imaginary = padLast(imaginary, 1).gather(clipped, -1);
            // DC and, only for even n, Nyquist are self-conjugate. Ignore their imaginary parts entirely.
            imaginary = Tensor.where(offsets.equalTo(integer(0)).logicalOr(positions.equalTo(mirrored)), zero(),
                    Tensor.where(positions.greaterThan(mirrored), imaginary.neg(), imaginary));
        } else if (!unchanged) {
            real = gatherWithZero(real, positions, sourceLength);
            if (imaginary != null) imaginary = gatherWithZero(imaginary, positions, sourceLength);
        }

        Parts result;
        if (powerOfTwo) {
            result = radix2(new Parts(real, withImaginary(real, imaginary)), radixPlan(fixed), inverse);
        } else if (fixed > 32) {
            result = bluestein(new Parts(real, imaginary), positions, fixed, inverse);
        } else {
            var frequencies = rfft ? coordinates(binCount(length), bins(knownLength), iota) : positions;
            result = direct(new Parts(real, imaginary), inputCoordinates, frequencies, length, inverse, irfft, conjugateWeights);
        }
        real = result.real;
        imaginary = result.imaginary;
        if (inverse) {
            var divisor = length.cast(DataType.FLOAT64);
            real = real.div(divisor);
            if (!irfft) imaginary = imaginary.div(divisor);
        } else if (rfft && (fixed > 32 || powerOfTwo)) {
            long bins = fixed / 2 + 1;
            if (bins < fixed) {
                real = real.sliceAxis(-1, 0, bins);
                imaginary = imaginary.sliceAxis(-1, 0, bins);
            }
        }
        return new Parts(real, imaginary);
    }

    private static RadixPlan radixPlan(long n) {
        var stages = new ArrayList<Stage>();
        for (long half = 1; half < n; half *= 2) {
            Parts twiddle = null;
            if (half > 1) {
                var turns = Tensor.iota(Shape.of(half), 0, DataType.INT64).cast(DataType.FLOAT64).mul(-.5 / half);
                var phase = SignalPhase.ofTurns(turns);
                twiddle = new Parts(phase.cosine(), phase.sine());
            }
            stages.add(new Stage(half, twiddle));
        }
        return new RadixPlan(n, stages);
    }

    private static Parts radix2(Parts input, RadixPlan plan, boolean inverse) {
        if (plan.length == 1) return input;
        var real = reverseBits(input.real, plan.length);
        var imaginary = reverseBits(input.imaginary, plan.length);
        var shape = real.descriptor().shape();
        for (var stage : plan.stages) {
            long half = stage.half;
            var dimensions = new ArrayList<>(shape.dimensions().subList(0, shape.rank() - 1));
            dimensions.add(new StaticDimension(plan.length / (2 * half)));
            dimensions.add(new StaticDimension(2));
            dimensions.add(new StaticDimension(half));
            var blocked = Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
            var r = real.reshape(blocked);
            var i = imaginary.reshape(blocked);
            var low = new Parts(r.select(-2, 0), i.select(-2, 0));
            var high = new Parts(r.select(-2, 1), i.select(-2, 1));
            if (stage.twiddle != null) {
                var twiddle = stage.twiddle;
                high = multiply(high, inverse ? new Parts(twiddle.real, twiddle.imaginary.neg()) : twiddle);
            }
            real = Tensor.stack(-2, low.real.add(high.real), low.real.sub(high.real)).reshape(shape);
            imaginary = Tensor.stack(-2, low.imaginary.add(high.imaginary), low.imaginary.sub(high.imaginary)).reshape(shape);
        }
        return new Parts(real, imaginary);
    }

    private static Tensor reverseBits(Tensor input, long length) {
        if (length <= 2) return input;
        var shape = input.descriptor().shape();
        int leading = shape.rank() - 1;
        int bits = Long.numberOfTrailingZeros(length);
        var dimensions = new ArrayList<>(shape.dimensions().subList(0, leading));
        var order = new int[leading + bits];
        for (int i = 0; i < leading; i++) order[i] = i;
        for (int i = 0; i < bits; i++) {
            dimensions.add(new StaticDimension(2));
            order[leading + i] = order.length - 1 - i;
        }
        // Exposing the index bits as axes makes this a static permutation for every batch.
        return input.reshape(Shape.ofDimensions(dimensions.toArray(Dimension[]::new))).permute(order).reshape(shape);
    }

    // Chirp convolution keeps the working set linear for long non-power-of-two transforms.
    private static Parts bluestein(Parts input, Tensor positions, long n, boolean inverse) {
        long required = Math.subtractExact(Math.multiplyExact(n, 2), 1);
        long m = Math.multiplyExact(Long.highestOneBit(required - 1), 2);
        var plan = radixPlan(m);
        var chirp = chirp(positions, n, inverse);
        var left = multiply(input, chirp);
        left = radix2(new Parts(padLast(left.real, m - n), padLast(left.imaginary, m - n)), plan, false);

        var indices = Tensor.iota(Shape.of(m), 0, DataType.INT64);
        var distance = indices.minimum(integer(m).sub(indices));
        var support = distance.lessThan(integer(n));
        // Outside the support, also skip squaring large, unused offsets.
        var kernel = chirp(Tensor.where(support, distance, integer(0)), n, !inverse);
        var right = radix2(new Parts(Tensor.where(support, kernel.real, zero()),
                Tensor.where(support, kernel.imaginary, zero())), plan, false);
        var convolution = radix2(multiply(left, right), plan, true);
        return multiply(new Parts(convolution.real.sliceAxis(-1, 0, n).div((double) m),
                convolution.imaginary.sliceAxis(-1, 0, n).div((double) m)), chirp);
    }

    private static Parts chirp(Tensor index, long n, boolean inverse) {
        // Reduce the integer phase before converting to floating point to avoid large-angle error.
        var turns = mod(index.mul(index), integer(Math.multiplyExact(2, n))).cast(DataType.FLOAT64)
                .mul((inverse ? .5 : -.5) / n);
        var phase = SignalPhase.ofTurns(turns);
        return new Parts(phase.cosine(), phase.sine());
    }

    // Small or not statically specialized lengths share one twiddle matrix across all batches.
    private static Parts direct(Parts input, Tensor positions, Tensor frequencies, Tensor length, boolean inverse,
                                boolean realOutput, Tensor conjugateWeights) {
        var turns = mod(positions.expandDims(1).mul(frequencies), length).cast(DataType.FLOAT64)
                .div(length.cast(DataType.FLOAT64));
        var phase = SignalPhase.ofTurns(inverse ? turns : turns.neg());
        var cosine = phase.cosine();
        var sine = phase.sine();
        if (conjugateWeights != null) {
            cosine = cosine.mul(conjugateWeights);
            sine = sine.mul(conjugateWeights);
        }
        var real = input.real.matmul(cosine);
        if (input.imaginary != null) real = real.sub(input.imaginary.matmul(sine));
        if (realOutput) return new Parts(real, null);
        var imaginary = input.real.matmul(sine);
        if (input.imaginary != null) imaginary = imaginary.add(input.imaginary.matmul(cosine));
        return new Parts(real, imaginary);
    }

    private static Parts multiply(Parts a, Parts b) {
        var real = a.real.mul(b.real);
        var imaginary = a.real.mul(b.imaginary);
        return a.imaginary == null ? new Parts(real, imaginary)
                : new Parts(real.sub(a.imaginary.mul(b.imaginary)), imaginary.add(a.imaginary.mul(b.real)));
    }

    private static Tensor gatherWithZero(Tensor input, Tensor positions, Tensor sourceLength) {
        return padLast(input, 1).gather(positions.minimum(sourceLength), -1);
    }

    private static Tensor padLast(Tensor input, long amount) {
        return padAxis(input, input.descriptor().shape().rank() - 1, amount);
    }

    private static Tensor padAxis(Tensor input, int axis, long amount) {
        int rank = input.descriptor().shape().rank();
        var after = new long[rank];
        after[axis] = amount;
        return input.pad(new long[rank], after, ScalarValue.zero(input.descriptor().dataType()));
    }

    private static Tensor withImaginary(Tensor real, Tensor imaginary) {
        return imaginary != null ? imaginary : Tensor.full(real.descriptor().shape(), ScalarValue.zero(real.descriptor().dataType()));
    }

    private static Tensor coordinates(Tensor length, Dimension known, Function<Tensor, Tensor> iota) {
        if (known == null) return iota.apply(length);
        var shape = Shape.ofDimensions(known);
        return known instanceof StaticDimension ? Tensor.iota(shape, 0, DataType.INT64)
                : new TensorProducer(new IndexOperation.DescriptorRange(shape, 1), List.of(integer(0), length)).output(0);
    }

    private static Dimension bins(Dimension length) {
        return length == null ? null : DimensionExpressions.addConstant(DimensionExpressions.floorDivide(length, 2), 1);
    }

    private static Tensor binCount(Tensor length) {
        return new TensorProducer(new ElementwiseOperation.PositiveIntDivide(2), List.of(length)).output(0).add(ScalarValue.int64(1));
    }

    private static int[] axisLast(int rank, int axis) {
        int[] order = new int[rank];
        for (int i = 0; i < rank - 1; i++) order[i] = i < axis ? i : i + 1;
        order[rank - 1] = axis;
        return order;
    }

    private static Tensor divide(Tensor left, Tensor right) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(left, right)).output(0);
    }

    private static Tensor mod(Tensor left, Tensor right) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.MOD, List.of(left, right)).output(0);
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    private static Tensor zero() { return Tensor.scalar(ScalarValue.float64(0)); }
}
