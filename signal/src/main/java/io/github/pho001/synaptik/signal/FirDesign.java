package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.shape.Shape;

/** Linear-phase FIR designs from frequency specifications. */
public final class FirDesign {
    private FirDesign() {}

    /** Estimated sidelobe attenuation in dB for a Kaiser window and a width normalized to Nyquist. */
    public static double kaiserAttenuation(int taps, double normalizedWidth) {
        if (taps < 1 || !(normalizedWidth > 0 && normalizedWidth <= 1))
            throw new IllegalArgumentException("Expected positive taps and a transition width in (0, 1]");
        return 2.285 * (taps - 1) * Math.PI * normalizedWidth + 7.95;
    }

    /** Empirical Kaiser beta for the requested attenuation in dB. */
    public static double kaiserBeta(double attenuationDb) {
        if (!Double.isFinite(attenuationDb)) throw new IllegalArgumentException("Attenuation must be finite");
        if (attenuationDb > 50) return .1102 * (attenuationDb - 8.7);
        if (attenuationDb >= 21) return .5842 * Math.pow(attenuationDb - 21, .4) + .07886 * (attenuationDb - 21);
        return 0;
    }

    public record KaiserOrder(int taps, double beta) {}

    /** Estimates the number of taps and beta needed for a Kaiser FIR design. */
    public static KaiserOrder kaiserOrder(double attenuationDb, double normalizedWidth) {
        double attenuation = Math.abs(attenuationDb);
        if (!(attenuation >= 8) || !Double.isFinite(attenuation) || !(normalizedWidth > 0 && normalizedWidth <= 1))
            throw new IllegalArgumentException("Expected attenuation of at least 8 dB and a width in (0, 1]");
        double taps = Math.ceil((attenuation - 7.95) / (2.285 * Math.PI * normalizedWidth) + 1);
        if (taps > Integer.MAX_VALUE) throw new IllegalArgumentException("Kaiser order is too large");
        return new KaiserOrder((int) taps, kaiserBeta(attenuation));
    }

    /** Weighted least-squares odd-length FIR with a piecewise-linear desired response, integrated over each band. */
    public static Tensor leastSquares(int taps, double[] bandsHz, double[] desired, double[] weights, double sampleRate) {
        if (taps < 1 || taps % 2 == 0 || bandsHz.length == 0 || bandsHz.length % 2 != 0
                || bandsHz.length != desired.length || weights.length != bandsHz.length / 2)
            throw new IllegalArgumentException("Expected odd tap count and paired band edges with one weight per band");
        double nyquist = nyquist(sampleRate);
        int n = taps / 2 + 1;
        var matrix = new double[n][n];
        var rhs = new double[n];
        double previous = 0;
        for (int b = 0; b < weights.length; b++) {
            double lo = bandsHz[2 * b], hi = bandsHz[2 * b + 1];
            double weight = weights[b];
            double y0 = desired[2 * b], y1 = desired[2 * b + 1];
            if (!(lo >= previous && hi > lo && hi <= nyquist) || !(weight > 0) || !Double.isFinite(weight)
                    || !Double.isFinite(y0) || !Double.isFinite(y1))
                throw new IllegalArgumentException("Invalid FIR least-squares band");
            previous = hi;
            lo *= Math.PI / nyquist;
            hi *= Math.PI / nyquist;
            double slope = (y1 - y0) / (hi - lo);
            rhs[0] += weight * (hi - lo) * (y0 + y1) / 2;
            for (int i = 0; i < n; i++) {
                if (i != 0) {
                    rhs[i] += weight * ((y1 * Math.sin(i * hi) - y0 * Math.sin(i * lo)) / i
                            + slope * (Math.cos(i * hi) - Math.cos(i * lo)) / (i * (double) i));
                }
                for (int j = 0; j <= i; j++)
                    matrix[i][j] += .5 * weight * (integral(lo, hi, i - j) + integral(lo, hi, i + j));
            }
        }
        var cosine = PositiveDefinite.solve(matrix, rhs);
        var impulse = new double[taps];
        impulse[n - 1] = cosine[0];
        for (int i = 1; i < n; i++) impulse[n - 1 - i] = impulse[n - 1 + i] = cosine[i] / 2;
        return Zpk.tensor(impulse);
    }

    public enum Symmetry { SYMMETRIC, ANTISYMMETRIC }
    public enum MinimumPhaseMethod { HOMOMORPHIC, HILBERT }

    /** Windowed frequency-sampling FIR with a piecewise-linear magnitude specification. */
    public static Tensor frequencySampling(int taps, double[] frequenciesHz, double[] gains, double sampleRate, WindowFunction window) {
        long meshSize = Long.highestOneBit(2L * taps - 1) + 1;
        return frequencySampling(taps, frequenciesHz, gains, sampleRate, window, Symmetry.SYMMETRIC, meshSize);
    }

    /** Frequency-sampling FIR with a configurable mesh and symmetric or antisymmetric impulse. */
    public static Tensor frequencySampling(int taps, double[] frequenciesHz, double[] gains, double sampleRate,
                                           WindowFunction window, Symmetry symmetry, long meshSize) {
        double nyquist = nyquist(sampleRate);
        if (taps < 1 || meshSize <= taps || frequenciesHz.length < 2 || frequenciesHz.length != gains.length
                || frequenciesHz[0] != 0 || frequenciesHz[frequenciesHz.length - 1] != nyquist)
            throw new IllegalArgumentException("Expected matched frequency and gain vectors from DC to Nyquist");
        boolean antisymmetric = switch (symmetry) {
            case SYMMETRIC -> false;
            case ANTISYMMETRIC -> true;
        };
        if (antisymmetric && gains[0] != 0)
            throw new IllegalArgumentException("An antisymmetric FIR must have zero gain at DC.");
        if ((taps % 2 == 1) == antisymmetric && gains[gains.length - 1] != 0)
            throw new IllegalArgumentException("The selected FIR type requires zero gain at Nyquist.");
        long length = Math.multiplyExact(2, meshSize - 1);
        var f = Fourier.rfftfreq(length, 1 / sampleRate);
        var magnitude = Tensor.full(f.descriptor().shape(), ScalarValue.float64(gains[0]));
        if (!Double.isFinite(gains[0])) throw new IllegalArgumentException("Expected finite gains");
        for (int i = 1; i < frequenciesHz.length; i++) {
            double lo = frequenciesHz[i - 1], hi = frequenciesHz[i];
            if (!Double.isFinite(hi) || hi < lo || !Double.isFinite(gains[i]))
                throw new IllegalArgumentException("Expected ordered edges and finite gains.");
            Tensor transition;
            if (hi == lo) {
                if (lo == 0 || lo == nyquist || i > 1 && frequenciesHz[i - 2] == lo)
                    throw new IllegalArgumentException("Only a single repetition is allowed at interior edges.");
                transition = Tensor.where(f.greaterThan(f64(lo)), f64(1), Tensor.where(f.equalTo(f64(lo)), f64(.5), f64(0)));
            } else transition = f.sub(lo).div(hi - lo).clamp(0, 1);
            magnitude = magnitude.add(transition.mul(gains[i] - gains[i - 1]));
        }
        var turns = f.mul(-(taps - 1) / (2 * sampleRate)).add(antisymmetric ? .25 : 0);
        var phase = SignalPhase.ofTurns(turns.sub(turns.floor()));
        var spectrum = Tensor.stack(-1, magnitude.mul(phase.cosine()), magnitude.mul(phase.sine()));
        var impulse = Fourier.transform(spectrum, 0, length, Fourier.Mode.IRFFT).squeeze(-1).sliceAxis(0, 0, taps);
        return window == null ? impulse : impulse.mul(window.samples(taps, false));
    }

    /** Separable two-dimensional windowed low-pass FIR. */
    public static Tensor separableLowPass(int height, int width, double verticalCutoff, double horizontalCutoff,
                                          double sampleRate, WindowFunction vertical, WindowFunction horizontal) {
        return Filters.firLowPass(height, verticalCutoff, sampleRate, vertical).expandDims(1)
                .mul(Filters.firLowPass(width, horizontalCutoff, sampleRate, horizontal).expandDims(0));
    }

    /** Circular 2D low-pass FIR with unit DC gain, interpolated from the center of a windowed FIR. */
    public static Tensor circularLowPass(int height, int width, double cutoff, double sampleRate, WindowFunction window) {
        if (height < 1 || width < 1) throw new IllegalArgumentException("Expected positive filter dimensions.");
        if (!(cutoff > 0 && cutoff < nyquist(sampleRate))) throw new IllegalArgumentException("Expected a cutoff strictly below Nyquist");
        int oversampling = 8;
        int n = Math.multiplyExact(oversampling, Math.max(height, width));
        var profile = Filters.firLowPass(n, cutoff / sampleRate, oversampling, window);
        var y = radialCoordinates(height).expandDims(1);
        var x = radialCoordinates(width).expandDims(0);
        var position = x.mul(x).add(y.mul(y)).sqrt().mul(oversampling).add((n - 1) / 2.0);
        var lo = position.minimum(n - 1).floor();
        var index = lo.cast(DataType.INT64);
        var hi = index.add(SignalShapes.integer(1)).minimum(SignalShapes.integer(n - 1));
        var base = profile.gather(index, 0);
        var interpolated = base.add(profile.gather(hi, 0).sub(base).mul(position.sub(lo)));
        var taps = Tensor.where(position.lessOrEqual(f64(n - 1)), interpolated, f64(0));
        return taps.div(taps.sum());
    }

    private static Tensor radialCoordinates(int size) {
        return Tensor.iota(Shape.of(size), 0, DataType.INT64).cast(DataType.FLOAT64).sub((size - 1) / 2.0);
    }

    /** FIR gammatone impulse, sampled at the specified rate. */
    public static Tensor gammatone(int taps, int order, double frequencyHz, double sampleRate) {
        if (taps < 1 || order < 1 || order > 24) throw new IllegalArgumentException("Expected positive taps and an order from 1 to 24");
        double width = IirDesign.gammatoneWidth(frequencyHz, sampleRate);
        var impulse = new double[taps];
        double factorial = 1;
        for (int i = 1; i < order; i++) factorial *= i;
        for (int i = 0; i < taps; i++) {
            double t = i / sampleRate;
            impulse[i] = 2 * width / (sampleRate * factorial) * Math.pow(t * width, order - 1)
                    * Math.exp(-width * t) * Math.cos(2 * Math.PI * frequencyHz * t);
        }
        return Zpk.tensor(impulse);
    }

    /** Homomorphic minimum-phase conversion. Half length targets the square root of the input magnitude. */
    public static Tensor minimumPhase(Tensor impulse, boolean halfLength, long fftLength) {
        var dimensions = Convolution.dimensions(impulse);
        if (dimensions.length != 1 || dimensions[0] < 2 || fftLength < dimensions[0])
            throw new IllegalArgumentException("Expected a real FIR vector and an FFT length at least as large as the input");
        var samples = impulse.cast(DataType.FLOAT64).expandDims(-1);
        var spectrum = Fourier.transform(samples, 0, fftLength, Fourier.Mode.RFFT);
        var magnitude = spectrum.select(-1, 0).mul(spectrum.select(-1, 0))
                .add(spectrum.select(-1, 1).mul(spectrum.select(-1, 1))).sqrt();
        var positive = Tensor.where(magnitude.greaterThan(f64(0)), magnitude, f64(Double.POSITIVE_INFINITY)).min();
        var logMagnitude = magnitude.add(positive.mul(1e-7)).log().mul(halfLength ? .5 : 1);
        var logSpectrum = Tensor.stack(-1, logMagnitude, Tensor.full(logMagnitude.descriptor().shape(), ScalarValue.float64(0)));
        var cepstrum = Fourier.transform(logSpectrum, 0, fftLength, Fourier.Mode.IRFFT).squeeze(-1);
        var indices = Tensor.iota(Shape.of(fftLength), 0, DataType.INT64);
        var one = indices.equalTo(SignalShapes.integer(0));
        if (fftLength % 2 == 0) one = one.logicalOr(indices.equalTo(SignalShapes.integer(fftLength / 2)));
        var window = Tensor.where(one, f64(1), Tensor.where(indices.lessThan(SignalShapes.integer((fftLength + 1) / 2)),
                f64(2), f64(0)));
        var complexLog = Fourier.transform(cepstrum.mul(window).expandDims(-1), 0, fftLength, Fourier.Mode.RFFT);
        var amplitude = complexLog.select(-1, 0).exp();
        var turns = complexLog.select(-1, 1).div(2 * Math.PI);
        var phase = SignalPhase.ofTurns(turns.sub(turns.floor()));
        var complex = Tensor.stack(-1, amplitude.mul(phase.cosine()), amplitude.mul(phase.sine()));
        var result = Fourier.transform(complex, 0, fftLength, Fourier.Mode.IRFFT).squeeze(-1)
                .sliceAxis(0, 0, halfLength ? (dimensions[0] + 1) / 2 : dimensions[0]);
        return Tensor.where(positive.isFinite(), result, f64(0)).cast(impulse.descriptor().dataType());
    }

    /** Selects homomorphic conversion or the half-length Hilbert method for equiripple filters. */
    public static Tensor minimumPhase(Tensor impulse, boolean halfLength, long fftLength, MinimumPhaseMethod method) {
        if (method == MinimumPhaseMethod.HOMOMORPHIC) return minimumPhase(impulse, halfLength, fftLength);
        if (method == null) throw new NullPointerException("method");
        var dimensions = Convolution.dimensions(impulse);
        if (!halfLength || dimensions.length != 1 || dimensions[0] < 2 || fftLength < dimensions[0])
            throw new IllegalArgumentException("The Hilbert method needs half length and an FFT at least as long as the input.");
        var spectrum = Fourier.transform(impulse.cast(DataType.FLOAT64).expandDims(-1), 0, fftLength, Fourier.Mode.FORWARD);
        var turns = Tensor.iota(Shape.of(fftLength), 0, DataType.INT64).cast(DataType.FLOAT64)
                .mul(((dimensions[0] - 1) / 2) / (double) fftLength);
        var phase = SignalPhase.ofTurns(turns.sub(turns.floor()));
        var response = spectrum.select(-1, 0).mul(phase.cosine()).sub(spectrum.select(-1, 1).mul(phase.sine()));
        var minimum = response.min();
        var maximum = response.max();
        var norm = maximum.sub(minimum).sqrt().add(f64(2).sub(maximum).sub(minimum).sqrt());
        var magnitude = response.sub(minimum).maximum(0).sqrt().mul(2).div(norm).add(1e-10);
        var angle = Signal.hilbert(magnitude.log()).select(-1, 1).div(-2 * Math.PI);
        var rotation = SignalPhase.ofTurns(angle.sub(angle.floor()));
        var complex = Tensor.stack(-1, magnitude.mul(rotation.cosine()), magnitude.mul(rotation.sine()));
        return Fourier.transform(complex, 0, Fourier.Mode.INVERSE).select(-1, 0)
                .sliceAxis(0, 0, (dimensions[0] + 1) / 2).cast(impulse.descriptor().dataType());
    }

    private static Tensor f64(double value) { return Tensor.scalar(ScalarValue.float64(value)); }

    private static double integral(double lo, double hi, int frequency) {
        return frequency == 0 ? hi - lo : (Math.sin(frequency * hi) - Math.sin(frequency * lo)) / frequency;
    }
    private static double nyquist(double sampleRate) {
        if (!(sampleRate > 0) || !Double.isFinite(sampleRate)) throw new IllegalArgumentException("Expected a finite positive sample rate");
        return sampleRate / 2;
    }
}
