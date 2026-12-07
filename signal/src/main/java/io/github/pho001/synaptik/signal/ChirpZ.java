package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Objects;

/** Reusable chirp Z-transforms and zoom FFTs using packed real/imaginary tensors. */
public final class ChirpZ {
    private ChirpZ() {}

    /** Samples the ordinary DFT circle at the requested number of equally spaced points. */
    public static Tensor transform(Tensor signal, long outputLength) {
        return plan(length(signal), outputLength).apply(signal);
    }

    /** Samples the given contour A*W^(-k), where k is the output index. */
    public static Tensor transform(Tensor signal, long outputLength, Zpk.Root start, Zpk.Root ratio) {
        return plan(length(signal), outputLength, start, ratio).apply(signal);
    }

    /** Returns the packed points A*W^(-k) on the requested contour. */
    public static Tensor points(long count, Zpk.Root start, Zpk.Root ratio) {
        if (count < 1) throw new IllegalArgumentException("Expected a positive contour length");
        return pack(multiply(power(start, index(count).mul(0).add(1)), power(ratio, index(count).neg())));
    }

    /** Builds a reusable transform along the full DFT circle. */
    public static Plan plan(long inputLength, long outputLength) {
        if (outputLength < 1) throw new IllegalArgumentException("Expected a positive output length");
        return new Plan(inputLength, outputLength, 0, 0, 0, -1.0 / outputLength);
    }

    /** Builds a reusable transform with a complex starting point and ratio. */
    public static Plan plan(long inputLength, long outputLength, Zpk.Root start, Zpk.Root ratio) {
        return new Plan(inputLength, outputLength, logarithm(start), angle(start), logarithm(ratio), angle(ratio));
    }

    /** Samples a uniform frequency interval, using a distinct grid spacing when the last endpoint is included. */
    public static Plan zoomPlan(long inputLength, long outputLength, double firstHz, double lastHz, double sampleRate,
                                boolean endpoint) {
        if (!Double.isFinite(sampleRate) || sampleRate <= 0 || !Double.isFinite(firstHz) || !Double.isFinite(lastHz)
                || !(lastHz > firstHz) || outputLength < (endpoint ? 2 : 1))
            throw new IllegalArgumentException("Invalid zoom FFT axis");
        return new Plan(inputLength, outputLength, 0, firstHz / sampleRate, 0,
                (firstHz / sampleRate - lastHz / sampleRate) / (endpoint ? outputLength - 1 : outputLength));
    }

    /** Evaluates the DFT in the specified frequency interval. */
    public static Tensor zoomFft(Tensor signal, long outputLength, double firstHz, double lastHz,
                                 double sampleRate, boolean endpoint) {
        return zoomPlan(length(signal), outputLength, firstHz, lastHz, sampleRate, endpoint).apply(signal);
    }

    /** Holds the chirp, sampled contour and convolution kernel for repeated transforms. */
    public static final class Plan {
        private final long inputLength;
        private final long outputLength;
        private final long fftLength;
        private final Complex before;
        private final Complex after;
        private final Complex kernel;
        private final Tensor points;

        private Plan(long inputLength, long outputLength, double startLogRadius, double startTurns,
                     double ratioLogRadius, double ratioTurns) {
            if (inputLength < 1 || outputLength < 1) throw new IllegalArgumentException("CZT lengths must be positive");
            this.inputLength = inputLength;
            this.outputLength = outputLength;
            var support = Math.addExact(inputLength, outputLength - 1);
            fftLength = Fourier.nextFastLen(support);
            var n = index(inputLength);
            var k = index(outputLength);
            before = multiply(chirp(ratioLogRadius, ratioTurns, n), power(startLogRadius, startTurns, n.neg()));
            after = chirp(ratioLogRadius, ratioTurns, k);
            var offsets = index(support).sub(inputLength - 1);
            var weights = chirp(-ratioLogRadius, -ratioTurns, offsets);
            kernel = unpack(Fourier.transform(pack(weights), 0, fftLength, Fourier.Mode.FORWARD));
            points = pack(multiply(power(startLogRadius, startTurns, k.mul(0).add(1)),
                    power(ratioLogRadius, ratioTurns, k.neg())));
        }

        /** Returns the packed contour points. */
        public Tensor points() { return points; }

        /** Transforms the last non-component axis independently across leading batch axes. */
        public Tensor apply(Tensor signal) {
            if (length(signal) != inputLength) throw new IllegalArgumentException("Input length does not match the CZT plan");
            var type = signal.descriptor().dataType();
            var shape = signal.descriptor().shape();
            long components = shape.dimension(-1).staticSize().orElse(0);
            var input = signal.cast(DataType.FLOAT64);
            var values = new Complex(input.select(-1, 0), components == 1
                    ? input.select(-1, 0).mul(0) : input.select(-1, 1));
            var spectrum = unpack(Fourier.transform(pack(multiply(values, before)), -2, fftLength, Fourier.Mode.FORWARD));
            var convolved = Fourier.transform(pack(multiply(spectrum, kernel)), -2, fftLength, Fourier.Mode.INVERSE);
            return pack(multiply(unpack(convolved.sliceAxis(-2, inputLength - 1, inputLength - 1 + outputLength)), after)).cast(type);
        }
    }

    private record Complex(Tensor real, Tensor imaginary) {}
    private static Complex multiply(Complex a, Complex b) {
        return new Complex(a.real().mul(b.real()).sub(a.imaginary().mul(b.imaginary())),
                a.real().mul(b.imaginary()).add(a.imaginary().mul(b.real())));
    }
    private static Complex unpack(Tensor input) { return new Complex(input.select(-1, 0), input.select(-1, 1)); }
    private static Tensor pack(Complex number) { return Tensor.stack(-1, number.real(), number.imaginary()); }
    private static Complex chirp(double radius, double turns, Tensor n) { return power(radius, turns, n.mul(n).mul(.5)); }
    private static Complex power(Zpk.Root base, Tensor exponent) { return power(logarithm(base), angle(base), exponent); }
    private static Complex power(double logRadius, double angle, Tensor exponent) {
        var turns = exponent.mul(angle);
        var phase = SignalPhase.ofTurns(turns.sub(turns.floor()));
        var radius = exponent.mul(logRadius).exp();
        return new Complex(radius.mul(phase.cosine()), radius.mul(phase.sine()));
    }
    private static Tensor index(long size) { return Tensor.iota(Shape.of(size), 0, DataType.INT64).cast(DataType.FLOAT64); }
    private static double logarithm(Zpk.Root value) {
        Objects.requireNonNull(value, "contour point");
        double radius = Math.hypot(value.real(), value.imaginary());
        if (radius == 0 || !Double.isFinite(radius)) throw new IllegalArgumentException("Expected a finite nonzero contour point");
        return Math.log(radius);
    }
    private static double angle(Zpk.Root value) { return Math.atan2(value.imaginary(), value.real()) / (2 * Math.PI); }

    private static long length(Tensor packed) {
        var descriptor = packed.descriptor();
        var shape = descriptor.shape();
        var type = descriptor.dataType();
        if (!shape.isRanked() || shape.rank() < 2 || descriptor.hasLogicalFormat() || !type.isFloating()
                || type.bitWidth() < 16 || (shape.dimension(-1).staticSize().orElse(0) != 1
                && shape.dimension(-1).staticSize().orElse(0) != 2))
            throw new IllegalArgumentException("Expected a tensor of real or packed complex samples");
        long length = shape.dimension(-2).staticSize().orElse(0);
        if (length < 1) throw new IllegalArgumentException("Expected a positive static signal length");
        return length;
    }
}
