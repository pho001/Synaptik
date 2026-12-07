package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

/** FFTLog transforms over the last axis of real logarithmically sampled tensors. */
public final class Hankel {
    private static final double LOG_TWO = Math.log(2);
    private static final double HALF_LOG_TWO_PI = 0.5 * Math.log(2 * Math.PI);
    private static final double[] STIRLING = {
            1.0 / 12, -1.0 / 360, 1.0 / 1260, -1.0 / 1680, 1.0 / 1188,
            -691.0 / 360360, 1.0 / 156, -3617.0 / 122400
    };

    private Hankel() {}

    /** Computes the fast Hankel transform with zero offset and zero power-law bias. */
    public static Tensor fht(Tensor input, double logSpacing, double order) {
        return fht(input, logSpacing, order, 0, 0);
    }

    /** Computes the FFTLog approximation to the Hankel integral with measure {@code k dr}. */
    public static Tensor fht(Tensor input, double logSpacing, double order, double offset, double bias) {
        return fht(input, logSpacing, order, finiteOffset(offset), bias);
    }

    /** Computes the transform with a scalar FLOAT64 offset, such as the result of {@link #lowRingingOffset}. */
    public static Tensor fht(Tensor input, double logSpacing, double order, Tensor offset, double bias) {
        return apply(input, logSpacing, order, offset, bias, false);
    }

    /** Inverts the fast Hankel transform with zero offset and zero power-law bias. */
    public static Tensor ifht(Tensor input, double logSpacing, double order) {
        return ifht(input, logSpacing, order, 0, 0);
    }

    /** Inverts {@link #fht(Tensor, double, double, double, double)} using the same parameters. */
    public static Tensor ifht(Tensor input, double logSpacing, double order, double offset, double bias) {
        return ifht(input, logSpacing, order, finiteOffset(offset), bias);
    }

    /** Inverts the transform with a scalar FLOAT64 offset. */
    public static Tensor ifht(Tensor input, double logSpacing, double order, Tensor offset, double bias) {
        return apply(input, logSpacing, order, offset, bias, true);
    }

    /** Returns the scalar FLOAT64 offset nearest {@code initial} for which the Nyquist coefficient is real. */
    public static Tensor lowRingingOffset(double logSpacing, double order, double initial, double bias) {
        var arguments = arguments(logSpacing, order, bias);
        var initialOffset = finiteOffset(initial);
        var y = constant((Math.PI / 2) / logSpacing);
        var phase = logGamma(arguments.plus(), y).imaginary().add(logGamma(arguments.minus(), y).imaginary());
        var turns = constant(LOG_TWO).sub(initialOffset).div(logSpacing).add(phase.div(Math.PI));
        return initialOffset.add(turns.sub(turns.round()).mul(logSpacing));
    }

    private static Tensor apply(Tensor input, double logSpacing, double order, Tensor offset, double bias, boolean inverse) {
        var arguments = arguments(logSpacing, order, bias);
        var descriptor = input.descriptor();
        var shape = descriptor.shape();
        var type = descriptor.dataType();
        if (!shape.isRanked() || shape.rank() < 1 || descriptor.hasLogicalFormat() || !type.isFloating() || type.bitWidth() < 16)
            throw new IllegalArgumentException("FFTLog requires a ranked real floating tensor with at least 16 bits per sample");
        if (!offset.descriptor().shape().equals(Shape.scalar()) || offset.descriptor().dataType() != DataType.FLOAT64
                || offset.descriptor().hasLogicalFormat())
            throw new IllegalArgumentException("The FFTLog offset must be a FLOAT64 scalar");
        int axis = shape.rank() - 1;
        long length = shape.dimension(axis).staticSize().orElse(0);
        if (length <= 0) throw new IllegalArgumentException("FFTLog requires a positive static length on the last axis");
        var computeType = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        var values = input.cast(computeType);
        var logCoordinate = indices(length).cast(DataType.FLOAT64).sub((length - 1) * 0.5).mul(logSpacing);
        if (bias != 0) {
            var logWeight = inverse ? logCoordinate.add(offset).mul(bias) : logCoordinate.mul(-bias);
            values = values.mul(logWeight.exp().cast(computeType));
        }

        var fft = Fourier.transform(values.expandDims(-1), axis, Fourier.Mode.RFFT);
        var kernel = kernel(length, logSpacing, offset, bias, arguments, computeType, inverse);
        var weighted = new Complex(fft.select(-1, 0), fft.select(-1, 1)).multiply(kernel);
        var packed = Tensor.stack(-1, weighted.real(), weighted.imaginary());
        var result = Fourier.transform(packed, axis, length, Fourier.Mode.IRFFT).squeeze(-1).flip(axis);

        if (bias != 0) {
            var logWeight = inverse ? logCoordinate.mul(bias) : logCoordinate.add(offset).mul(-bias);
            result = result.mul(logWeight.exp().cast(computeType));
        }
        return result.cast(type);
    }

    private static Complex kernel(long length, double logSpacing, Tensor offset, double bias,
                                  GammaArguments arguments, DataType computeType, boolean inverse) {
        boolean plusPole = pole(arguments.plus());
        boolean minusPole = pole(arguments.minus());
        if (plusPole != minusPole)
            throw new IllegalArgumentException("The FFTLog DC coefficient is singular for this order and bias");
        var index = indices(length / 2 + 1);
        var dc = index.equalTo(SignalShapes.integer(0));
        var y = index.cast(DataType.FLOAT64).mul((Math.PI / length) / logSpacing);
        // When both arguments have poles, evaluate the DC limit separately from the other bins.
        var safeY = plusPole ? Tensor.where(dc, constant(1), y) : y;
        var plus = logGamma(arguments.plus(), safeY);
        var minus = arguments.plus() == arguments.minus() ? plus : logGamma(arguments.minus(), safeY);
        var amplitude = plus.real().sub(minus.real()).add(bias * LOG_TWO);
        var phase = plus.imaginary().add(minus.imaginary()).add(y.mul(constant(LOG_TWO).sub(offset).mul(2)));
        if (plusPole) {
            var zero = constant(0);
            var dcLog = logGammaPositive(1 - arguments.minus(), zero).real()
                    .sub(logGammaPositive(1 - arguments.plus(), zero).real()).add(bias * LOG_TWO);
            double dcPhase = Math.IEEEremainder(arguments.plus() - arguments.minus(), 2) == 0 ? 0 : Math.PI;
            amplitude = Tensor.where(dc, dcLog, amplitude);
            phase = Tensor.where(dc, constant(dcPhase), phase);
        }
        var scale = (inverse ? amplitude.neg() : amplitude).exp().cast(computeType);
        if (computeType == DataType.FLOAT32) {
            // Reduce the angle before rounding it to the FFT precision.
            double turn = 2 * Math.PI;
            phase = phase.sub(phase.div(turn).round().mul(turn)).cast(computeType);
        }
        var cosine = phase.cos();
        var sine = phase.sin();
        var realOnly = dc;
        if (length % 2 == 0) {
            var nyquist = index.equalTo(SignalShapes.integer(length / 2));
            realOnly = dc.logicalOr(nyquist);
            // Invert the real Nyquist multiplier, which discards the imaginary component on an even grid.
            if (inverse) cosine = Tensor.where(nyquist, cosine.reciprocal(), cosine);
        }
        sine = Tensor.where(realOnly, Tensor.scalar(ScalarValue.zero(computeType)), sine);
        return new Complex(scale.mul(cosine), scale.mul(sine));
    }

    private record GammaArguments(double plus, double minus) {}

    private static GammaArguments arguments(double logSpacing, double order, double bias) {
        if (!(logSpacing > 0) || !Double.isFinite(logSpacing) || !Double.isFinite(Math.PI / logSpacing))
            throw new IllegalArgumentException("The FFTLog spacing must be finite and positive with representable angular frequencies");
        if (!Double.isFinite(order) || !Double.isFinite(bias))
            throw new IllegalArgumentException("The FFTLog order and bias must be finite");
        double center = 0.5 * order + 0.5;
        return new GammaArguments(center + 0.5 * bias, center - 0.5 * bias);
    }

    private static boolean pole(double re) { return re <= 0 && re == Math.rint(re); }

    private static Tensor finiteOffset(double offset) {
        if (!Double.isFinite(offset)) throw new IllegalArgumentException("The FFTLog offset must be finite");
        return constant(offset);
    }

    private static Complex logGamma(double re, Tensor im) {
        if (re >= 0.5) return logGammaPositive(re, im);
        // Reflect to the right half-plane. Scale sin(pi*z) before taking its log to avoid exp(pi*im) overflow.
        var reflected = logGammaPositive(1 - re, im);
        double angle = Math.PI * Math.IEEEremainder(re, 2);
        var decay = im.mul(-2 * Math.PI);
        var sinReal = decay.exp().add(1).mul(pole(re) ? 0 : Math.sin(angle));
        var sinImaginary = decay.expm1().mul(-Math.cos(angle));
        var logSin = logMagnitude(sinReal.abs(), sinImaginary.abs()).add(im.mul(Math.PI)).sub(LOG_TWO);
        return new Complex(constant(Math.log(Math.PI)).sub(logSin).sub(reflected.real()),
                reflected.imaginary().sub(argument(sinReal, sinImaginary)));
    }

    private static Complex logGammaPositive(double re, Tensor im) {
        // Shift into the accurate region of the Stirling expansion (DLMF 5.11), then undo the recurrence.
        int shift = (int) Math.max(0, Math.ceil(12 - re));
        double shifted = re + shift;
        var logRadius = logMagnitude(constant(shifted), im);
        var angle = im.div(shifted).atan();
        var maximum = im.maximum(shifted);
        var a = constant(shifted).div(maximum);
        var b = im.div(maximum);
        var square = a.mul(a).add(b.mul(b));
        var reciprocal = new Complex(a.div(square).div(maximum), b.neg().div(square).div(maximum));
        var squared = reciprocal.multiply(reciprocal);
        var polynomial = new Complex(constant(STIRLING[STIRLING.length - 1]), constant(0));
        for (int i = STIRLING.length - 2; i >= 0; i--) {
            var term = polynomial.multiply(squared);
            polynomial = new Complex(term.real().add(STIRLING[i]), term.imaginary());
        }
        var correction = reciprocal.multiply(polynomial);
        var real = logRadius.mul(shifted - 0.5).sub(im.mul(angle)).add(HALF_LOG_TWO_PI - shifted).add(correction.real());
        var imaginary = im.mul(logRadius.sub(1)).add(angle.mul(shifted - 0.5)).add(correction.imaginary());
        for (int i = 0; i < shift; i++) {
            real = real.sub(logMagnitude(constant(re + i), im));
            imaginary = imaginary.sub(im.div(re + i).atan());
        }
        return new Complex(real, imaginary);
    }

    private static Tensor logMagnitude(Tensor a, Tensor b) {
        var largest = a.maximum(b);
        var ratio = a.minimum(b).div(largest);
        return largest.log().add(ratio.mul(ratio).log1p().mul(0.5));
    }

    private static Tensor argument(Tensor re, Tensor im) {
        var zero = constant(0);
        var nonzero = re.notEqualTo(zero);
        var quadrant = Tensor.where(im.lessThan(zero), constant(-Math.PI), constant(Math.PI));
        var base = im.div(Tensor.where(nonzero, re, constant(1))).atan();
        return Tensor.where(nonzero, base.add(Tensor.where(re.lessThan(zero), quadrant, zero)), quadrant.mul(0.5));
    }

    private record Complex(Tensor real, Tensor imaginary) {
        Complex multiply(Complex right) {
            return new Complex(real.mul(right.real).sub(imaginary.mul(right.imaginary)),
                    real.mul(right.imaginary).add(imaginary.mul(right.real)));
        }
    }

    private static Tensor constant(double value) { return Tensor.scalar(ScalarValue.float64(value)); }

    private static Tensor indices(long length) { return Tensor.iota(Shape.of(length), 0, DataType.INT64); }
}
