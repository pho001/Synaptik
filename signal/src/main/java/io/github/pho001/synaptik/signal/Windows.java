package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.function.LongFunction;

/** Additional symmetric and periodic analysis and FIR design windows. */
public final class Windows {
    private Windows() {}

    /** Bartlett triangle with zero endpoints. */
    public static final WindowFunction BARTLETT = window("Bartlett", true, n -> radius(n, n - 1).neg().add(1));
    /** Triangle whose endpoints are positive. */
    public static final WindowFunction TRIANGULAR = window("Triangular", n -> radius(n, n + n % 2).neg().add(1));
    /** Bartlett–Hann window. */
    public static final WindowFunction BARTLETT_HANN = window("Bartlett–Hann", true, n -> {
        var x = center(n).div(n - 1);
        return x.abs().mul(-.48).add(.62).add(phase(x).cosine().mul(.38));
    });
    /** Minimum four-term Blackman–Harris window. */
    public static final WindowFunction BLACKMAN_HARRIS = cosineSum("Blackman–Harris", .35875, .48829, .14128, .01168);
    /** Nuttall's four-term window. */
    public static final WindowFunction NUTTALL = cosineSum("Nuttall", .3635819, .4891775, .1365995, .0106411);
    /** Bohman window, with a triangular taper and a sine correction. */
    public static final WindowFunction BOHMAN = window("Bohman", true, n -> {
        var x = radius(n, n - 1);
        var p = phase(x.mul(.5));
        return Tensor.where(x.lessThan(real(1)), x.neg().add(1).mul(p.cosine()).add(p.sine().div(Math.PI)), real(0));
    });
    /** Parzen cubic window. */
    public static final WindowFunction PARZEN = window("Parzen", n -> {
        var x = radius(n, n);
        var square = x.mul(x);
        var tail = x.neg().add(1);
        return Tensor.where(x.lessOrEqual(real(.5)), square.mul(x.sub(1)).mul(6).add(1), tail.mul(tail).mul(tail).mul(2));
    });
    /** Half-cycle cosine window. */
    public static final WindowFunction COSINE = window("Cosine", n -> phase(center(n).div(2.0 * n)).cosine());
    /** Lanczos sinc window. */
    public static final WindowFunction LANCZOS = window("Lanczos", true, n -> {
        var x = center(n).mul(2.0 / (n - 1));
        return Tensor.where(x.equalTo(real(0)), real(1), phase(x.mul(.5)).sine().div(x.mul(Math.PI)));
    });

    /** Weighted cosine sum with coefficients referenced to the center of the window. */
    public static WindowFunction generalCosine(double... coefficients) {
        return cosineSum("General cosine", coefficients);
    }

    /** Generalized Hamming window with center weight alpha. */
    public static WindowFunction generalHamming(double alpha) {
        if (!Double.isFinite(alpha)) throw new IllegalArgumentException("Hamming alpha must be finite");
        return cosineSum("General Hamming", alpha, 1 - alpha);
    }

    /** Centered Gaussian window with standard deviation in samples. */
    public static WindowFunction gaussian(double standardDeviation) {
        return gaussian("Gaussian", 1, standardDeviation);
    }

    /** Generalized Gaussian window exp(-|x / sigma|^(2p) / 2). */
    public static WindowFunction generalGaussian(double power, double sigma) {
        return gaussian("General Gaussian", power, sigma);
    }

    /** Centered exponential window with decay constant in samples. */
    public static WindowFunction exponential(double tau) {
        positive(tau, "Exponential decay");
        return window("Exponential", n -> center(n).abs().div(-tau).exp());
    }

    /** Tukey window, with zero and one selecting rectangular and Hann windows. */
    public static WindowFunction tukey(double alpha) {
        if (!Double.isFinite(alpha)) throw new IllegalArgumentException("Tukey alpha must be finite");
        if (alpha <= 0) return WindowFunction.RECTANGULAR;
        if (alpha >= 1) return WindowFunction.HANN;
        return window("Tukey", true, n -> {
            var x = radius(n, n - 1);
            return Tensor.where(x.lessOrEqual(real(1 - alpha)), real(1),
                    phase(x.sub(1 - alpha).div(2 * alpha)).cosine().add(1).mul(.5));
        });
    }

    /** Symmetric Kaiser–Bessel derived window for even lengths. */
    public static WindowFunction kaiserBesselDerived(double beta) {
        var kaiser = WindowFunction.kaiser(beta);
        return new WindowFunction("Kaiser–Bessel derived", (length, periodic) -> {
            if (periodic || length % 2 != 0) throw new IllegalArgumentException("KBD requires an even symmetric window");
            if (length == 0) return ones(0);
            var weights = kaiser.samples(length / 2 + 1, false);
            var half = weights.cumSum(0).div(weights.sum()).sliceAxis(0, 0, length / 2).sqrt();
            return Tensor.concat(0, half, half.flip(0));
        });
    }

    /** Dolph–Chebyshev window with the specified sidelobe attenuation in decibels. */
    public static WindowFunction chebyshev(double attenuationDb) {
        positive(attenuationDb, "Chebyshev attenuation");
        double logGain = attenuationDb * (Math.log(10) / 20);
        double acoshGain = logGain + Math.log1p(Math.sqrt(-Math.expm1(-2 * logGain)));
        return window("Dolph–Chebyshev", n -> {
            double order = n - 1;
            double beta = Math.cosh(acoshGain / order);
            if (!Double.isFinite(beta)) throw new IllegalArgumentException("Chebyshev attenuation is too large for this length");
            var k = positions(n);
            var x = phase(k.div(2.0 * n)).cosine().mul(beta);
            var angle = x.clamp(-1, 1).acos().mul(order / (2 * Math.PI));
            var inside = phase(angle).cosine().mul(Math.exp(-logGain));
            var y = x.abs().maximum(1).acosh().mul(order);
            var outside = y.sub(logGain).exp().add(y.neg().sub(logGain).exp()).mul(.5);
            if (n % 2 == 0) outside = Tensor.where(x.lessThan(real(0)), outside.neg(), outside);
            var weights = Tensor.where(x.abs().greaterThan(real(1)), outside, inside);
            var shift = phase(k.mul(order / (2 * n)));
            var spectrum = Tensor.stack(-1, weights.mul(shift.cosine()), weights.mul(shift.sine()));
            var result = Fourier.transform(spectrum, 0, Fourier.Mode.FORWARD).select(-1, 0);
            return result.div(result.max());
        });
    }

    /** Taylor window with a specified number of nearly constant sidelobes and their attenuation. */
    public static WindowFunction taylor(int nearSidelobes, double attenuationDb, boolean normalize) {
        if (nearSidelobes < 1) throw new IllegalArgumentException("Taylor sidelobe count must be positive");
        positive(attenuationDb, "Taylor attenuation");
        double logGain = attenuationDb * (Math.log(10) / 20);
        double a = (logGain + Math.log1p(Math.sqrt(-Math.expm1(-2 * logGain)))) / Math.PI;
        double sigmaSquared = nearSidelobes * (double) nearSidelobes
                / (a * a + (nearSidelobes - .5) * (nearSidelobes - .5));
        var coefficients = new double[nearSidelobes];
        coefficients[0] = 1;
        double center = 1;
        for (int m = 1; m < nearSidelobes; m++) {
            double square = m * (double) m;
            double weight = m % 2 == 0 ? -1 : 1;
            for (int j = 1; j < nearSidelobes; j++) {
                weight *= 1 - square / (sigmaSquared * (a * a + (j - .5) * (j - .5)));
                if (j != m) weight /= 1 - square / (j * (double) j);
            }
            coefficients[m] = weight;
            center += weight;
        }
        double divisor = normalize ? center : 1;
        return window("Taylor", n -> cosineWeights(center(n).div(n), coefficients).div(divisor));
    }

    public record Dpss(Tensor tapers, Tensor concentrationRatios) {}

    /**
     * Unit-norm Slepian tapers in symmetric-prototype order and the in-band energy fractions
     * of the returned samples. Periodic tapers omit the last sample of a symmetric prototype
     * of size {@code length + 1} and are renormalized. The design half-bandwidth in cycles
     * per sample is {@code timeBandwidth} divided by the prototype length.
     */
    public static Dpss dpss(int length, double timeBandwidth, int count, boolean periodic) {
        return Slepian.dpss(length, timeBandwidth, count, periodic);
    }

    private static WindowFunction gaussian(String name, double power, double sigma) {
        positive(power, "Gaussian power");
        positive(sigma, "Gaussian width");
        return window(name, n -> center(n).abs().div(sigma).pow(2 * power).mul(-.5).exp());
    }

    private static WindowFunction cosineSum(String name, double... coefficients) {
        if (coefficients.length == 0) throw new IllegalArgumentException("A cosine window needs coefficients");
        var copy = coefficients.clone();
        double endpoint = 0;
        for (int i = 0; i < copy.length; i++) {
            if (!Double.isFinite(copy[i])) throw new IllegalArgumentException("Cosine coefficients must be finite");
            endpoint += i % 2 == 0 ? copy[i] : -copy[i];
        }
        return window(name, endpoint == 0, n -> cosineWeights(center(n).div(n - 1), copy));
    }

    private static Tensor cosineWeights(Tensor turns, double[] coefficients) {
        var result = Tensor.full(turns.descriptor().shape(), ScalarValue.float64(coefficients[0]));
        for (int i = 1; i < coefficients.length; i++) result = result.add(phase(turns.mul(i)).cosine().mul(coefficients[i]));
        return result;
    }

    private static WindowFunction window(String name, LongFunction<Tensor> symmetric) {
        return window(name, false, symmetric);
    }

    private static WindowFunction window(String name, boolean knownZeroEndpoints, LongFunction<Tensor> symmetric) {
        return new WindowFunction(name, (length, periodic) -> {
            if (length <= 1) return ones(length);
            var result = symmetric.apply(periodic ? Math.addExact(length, 1) : length);
            return periodic ? result.sliceAxis(0, 0, length) : result;
        }, knownZeroEndpoints);
    }

    private static Tensor radius(long n, long divisor) { return center(n).abs().mul(2.0 / divisor); }
    private static Tensor center(long n) { return positions(n).sub((n - 1) * .5); }
    private static Tensor positions(long n) { return Tensor.iota(Shape.of(n), 0, DataType.INT64).cast(DataType.FLOAT64); }
    private static Tensor ones(long n) { return Tensor.full(Shape.of(n), ScalarValue.float64(1)); }
    private static Tensor real(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
    private static SignalPhase.Pair phase(Tensor turns) { return SignalPhase.ofTurns(turns.sub(turns.floor())); }

    private static void positive(double value, String name) {
        if (!Double.isFinite(value) || value <= 0) throw new IllegalArgumentException(name + " must be finite and positive");
    }
}
