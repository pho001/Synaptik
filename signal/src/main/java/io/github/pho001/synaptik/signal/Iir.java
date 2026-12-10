package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ScanOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import static io.github.pho001.synaptik.signal.SignalShapes.moveAxis;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Digital IIR design and filtering in second-order sections (SOS). */
public final class Iir {
    private Iir() {}

    /** FLOAT64 digital Butterworth low-pass sections with the −3 dB cutoff in Hz. */
    public static Tensor butterworthLowPass(int order, double cutoffHz, double sampleRateHz) {
        return butterworthLowPass(order, cutoffHz, sampleRateHz, DataType.FLOAT64);
    }

    /** Designs low-pass sections with a −3 dB cutoff in Hz, rounded to FLOAT32 or FLOAT64. */
    public static Tensor butterworthLowPass(int order, double cutoffHz, double sampleRateHz, DataType outputType) {
        return butterworth(order, cutoffHz, sampleRateHz, false, outputType);
    }

    /** FLOAT64 digital Butterworth high-pass sections with the −3 dB cutoff in Hz. */
    public static Tensor butterworthHighPass(int order, double cutoffHz, double sampleRateHz) {
        return butterworthHighPass(order, cutoffHz, sampleRateHz, DataType.FLOAT64);
    }

    /** Designs high-pass sections with a −3 dB cutoff in Hz, rounded to FLOAT32 or FLOAT64. */
    public static Tensor butterworthHighPass(int order, double cutoffHz, double sampleRateHz, DataType outputType) {
        return butterworth(order, cutoffHz, sampleRateHz, true, outputType);
    }

    /** Digital Butterworth band-pass with −3 dB edges in Hz and {@code order} second-order sections. */
    public static Tensor butterworthBandPass(int order, double lowerHz, double upperHz, double sampleRateHz) {
        return butterworthBandPass(order, lowerHz, upperHz, sampleRateHz, DataType.FLOAT64);
    }

    /** Designs {@code order} band-pass sections with −3 dB edges in Hz, rounded to FLOAT32 or FLOAT64. */
    public static Tensor butterworthBandPass(int order, double lowerHz, double upperHz, double sampleRateHz, DataType outputType) {
        return butterworthBand(order, lowerHz, upperHz, sampleRateHz, false, outputType);
    }

    /** Digital Butterworth band-stop with −3 dB edges in Hz and {@code order} second-order sections. */
    public static Tensor butterworthBandStop(int order, double lowerHz, double upperHz, double sampleRateHz) {
        return butterworthBandStop(order, lowerHz, upperHz, sampleRateHz, DataType.FLOAT64);
    }

    /** Designs {@code order} band-stop sections with −3 dB edges in Hz, rounded to FLOAT32 or FLOAT64. */
    public static Tensor butterworthBandStop(int order, double lowerHz, double upperHz, double sampleRateHz, DataType outputType) {
        return butterworthBand(order, lowerHz, upperHz, sampleRateHz, true, outputType);
    }

    private static Tensor butterworth(int order, double cutoffHz, double sampleRateHz, boolean highPass, DataType outputType) {
        if (order < 1) throw new IllegalArgumentException("Butterworth order must be positive.");
        if (!Double.isFinite(sampleRateHz) || !(cutoffHz > 0 && cutoffHz < sampleRateHz / 2))
            throw new IllegalArgumentException("Expected a positive sampling rate and a cutoff strictly below Nyquist.");
        double warped = Math.tan(Math.PI * (cutoffHz / sampleRateHz));
        double sign = highPass ? -1 : 1;
        var sections = new ArrayList<Tensor>();
        if (order % 2 != 0) {
            double a0 = 1 + warped;
            double gain = (highPass ? 1 : warped) / a0;
            sections.add(section(gain, sign * gain, 0, (warped - 1) / a0, 0, outputType));
        }
        double square = warped * warped;
        // Pair conjugate Butterworth poles and put the lower-Q sections first.
        for (int pair = order / 2 - 1; pair >= 0; pair--) {
            double damping = 2 * Math.sin(Math.PI * (2.0 * pair + 1) / (2.0 * order));
            double a0 = 1 + damping * warped + square;
            double gain = (highPass ? 1 : square) / a0;
            sections.add(section(gain, 2 * sign * gain, gain, 2 * (square - 1) / a0,
                    (1 - damping * warped + square) / a0, outputType));
        }
        return stack(sections);
    }

    private static Tensor butterworthBand(int order, double lowerHz, double upperHz, double sampleRateHz, boolean stop, DataType outputType) {
        if (order < 1) throw new IllegalArgumentException("Butterworth order must be positive.");
        if (!Double.isFinite(sampleRateHz) || !(0 < lowerHz && lowerHz < upperHz && upperHz < sampleRateHz / 2))
            throw new IllegalArgumentException("Band edges must increase and stay strictly between zero and Nyquist.");
        double low = Math.tan(Math.PI * (lowerHz / sampleRateHz));
        double high = Math.tan(Math.PI * (upperHz / sampleRateHz));
        double bandwidth = high - low;
        double centerSquared = low * high;
        if (!(bandwidth > 0 && centerSquared > 0))
            throw new IllegalArgumentException("The band is too small to represent at this sampling rate.");
        var sections = new ArrayList<Tensor>();
        if (order % 2 != 0) sections.add(bandSection(bandwidth, centerSquared, centerSquared, stop, outputType));

        // The band transforms have the same pole set: 1/p permutes the unit-circle prototype poles.
        for (int pair = order / 2 - 1; pair >= 0; pair--) {
            double angle = Math.PI * (2.0 * pair + 1) / (2.0 * order);
            double real = -bandwidth / 2 * Math.sin(angle);
            double imag = bandwidth / 2 * Math.cos(angle);
            double deltaReal = real * real - imag * imag - centerSquared;
            double deltaImag = 2 * real * imag;
            double modulus = Math.hypot(deltaReal, deltaImag);
            // Choose the non-cancelling quadratic root. The other follows from their product.
            double largeReal;
            double largeImag;
            if (deltaReal >= 0) {
                double root = Math.sqrt((modulus + deltaReal) / 2);
                largeReal = real - root;
                largeImag = root == 0 ? imag : imag - deltaImag / (2 * root);
            } else {
                double root = Math.sqrt((modulus - deltaReal) / 2);
                largeReal = real + deltaImag / (2 * root);
                largeImag = imag + root;
            }
            double radius = Math.hypot(largeReal, largeImag);
            double smallRadius = centerSquared / radius;
            double smallReal = smallRadius * (largeReal / radius);
            sections.add(bandSection(-2 * largeReal, radius * radius, centerSquared, stop, outputType));
            sections.add(bandSection(-2 * smallReal, smallRadius * smallRadius, centerSquared, stop, outputType));
        }
        return stack(sections);
    }

    private static Tensor bandSection(double damping, double radiusSquared, double centerSquared, boolean stop, DataType outputType) {
        // Bilinear transform of the analog biquad. Normalize each section at DC or the warped band center.
        double a0 = 1 + damping + radiusSquared;
        double a1 = 2 * (radiusSquared - 1) / a0;
        double a2 = (1 - damping + radiusSquared) / a0;
        if (stop) {
            double scale = (radiusSquared / centerSquared) / a0;
            double b0 = scale * (1 + centerSquared);
            return section(b0, 2 * scale * (centerSquared - 1), b0, a1, a2, outputType);
        }
        double center = Math.sqrt(centerSquared);
        double b0 = (Math.hypot(radiusSquared - centerSquared, damping * center) / center) / a0;
        return section(b0, 0, -b0, a1, a2, outputType);
    }

    private static Tensor section(double b0, double b1, double b2, double a1, double a2, DataType outputType) {
        return Zpk.tensor(new double[]{b0, b1, b2, 1, a1, a2}, outputType);
    }

    /** Filters a real vector through SOS rows {@code [b0,b1,b2,a0,a1,a2]} with nonzero {@code a0} and zero initial delays. */
    public static Tensor sosFilter(Tensor signal, Tensor sections) {
        var type = signalType(signal);
        long count = sectionCount(sections, type);
        var initial = Tensor.full(Shape.of(count, 2), ScalarValue.zero(type));
        return filter(signal, sections, initial, count, type).signal();
    }

    /** Filters with caller-supplied delays and returns output samples and final delays of shape {@code [sections,2]}. */
    public static SosResult sosFilter(Tensor signal, Tensor sections, Tensor initialDelays) {
        var type = signalType(signal);
        long count = sectionCount(sections, type);
        requireType(initialDelays, type);
        if (!initialDelays.descriptor().shape().equals(Shape.of(count, 2)))
            throw new IllegalArgumentException("Initial delays must have shape [sections,2].");
        return filter(signal, sections, initialDelays, count, type);
    }

    /** Filters in both directions using odd reflection of {@code padLength} samples and sections with finite DC steady states. */
    public static Tensor sosFilterZeroPhase(Tensor signal, Tensor sections, long padLength) {
        var type = signalType(signal);
        long count = sectionCount(sections, type);
        long length = signal.descriptor().shape().dimension(0).staticSize().orElse(0);
        if (padLength < 0 || padLength >= length)
            throw new IllegalArgumentException("Zero-phase filtering needs a positive static length and 0 <= padLength < length.");
        var extended = signal;
        if (padLength > 0) {
            var first = signal.select(0, 0);
            var last = signal.select(0, length - 1);
            var before = first.add(first).sub(signal.sliceAxis(0, 1, padLength + 1).flip(0));
            var after = last.add(last).sub(signal.sliceAxis(0, length - padLength - 1, length - 1).flip(0));
            extended = Tensor.concat(0, before, signal, after);
        }
        var steady = steadyState(sections, count, type);
        var forward = filter(extended, sections, steady.mul(extended.select(0, 0)), count, type).signal().flip(0);
        var back = filter(forward, sections, steady.mul(forward.select(0, 0)), count, type).signal().flip(0);
        return padLength == 0 ? back : back.sliceAxis(0, padLength, padLength + length);
    }

    /** Applies a cascade independently to each line along the given axis. */
    public static Tensor sosFilter(Tensor input, Tensor sections, int axis) {
        var timeFirst = moveAxis(input, axis, 0);
        var type = batchType(timeFirst);
        long count = sectionCount(sections, type);
        var dimensions = new ArrayList<>(delayShape(timeFirst, 2).dimensions());
        dimensions.addFirst(new StaticDimension(count));
        var delays = Tensor.full(Shape.ofDimensions(dimensions.toArray(Dimension[]::new)), ScalarValue.zero(type));
        return moveAxis(filter(timeFirst, sections, delays, count, type).signal(), 0, axis);
    }

    /** Filters in both directions along an axis, with caller-selected boundary extension. */
    public static Tensor sosFilterZeroPhase(Tensor input, Tensor sections, int axis, SignalBoundary boundary, long padLength) {
        var signal = moveAxis(input, axis, -1);
        var type = batchType(signal);
        long count = sectionCount(sections, type);
        long length = signal.descriptor().shape().dimension(-1).staticSize().orElse(0);
        var extended = extend(signal, length, padLength, boundary);
        var steady = steadyState(sections, count, type);
        var forward = filterSosFromSteadyState(extended, sections, count, type, steady).flip(-1);
        var back = filterSosFromSteadyState(forward, sections, count, type, steady).flip(-1);
        return moveAxis(back.sliceAxis(-1, padLength, padLength + length), -1, axis);
    }

    private static Tensor filterSosFromSteadyState(Tensor signal, Tensor sections, long count, DataType type, Tensor steady) {
        var timeFirst = moveAxis(signal, -1, 0);
        long[] shape = new long[timeFirst.descriptor().shape().rank() + 1];
        Arrays.fill(shape, 1);
        shape[0] = count;
        shape[shape.length - 1] = 2;
        var initial = steady.reshape(shape).mul(signal.select(-1, 0).expandDims(-1));
        return moveAxis(filter(timeFirst, sections, initial, count, type).signal(), 0, -1);
    }

    /** Signal and the final two delay values of each section. */
    public record SosResult(Tensor signal, Tensor finalDelays) {}

    /** Initial SOS delays for a constant unit input from the infinite past. */
    public static Tensor sosInitialState(Tensor sections) {
        var type = sections.descriptor().dataType();
        return steadyState(sections, sectionCount(sections, type), type);
    }

    /** Applies a transfer function specified by coefficients in ascending powers of z⁻¹. */
    public static Tensor directFilter(Tensor input, Tensor numerator, Tensor denominator) {
        var coefficients = directCoefficients(numerator, denominator);
        var type = signalType(input);
        return directFilter(input, coefficients, Tensor.full(Shape.of(coefficients.order()), ScalarValue.zero(type))).signal();
    }

    /** Applies the transposed direct form II with caller-supplied initial delays. */
    public static DirectResult directFilter(Tensor input, Tensor numerator, Tensor denominator, Tensor initialDelays) {
        return directFilter(input, directCoefficients(numerator, denominator), initialDelays);
    }

    /** Applies a transfer function independently to each line along the given axis. */
    public static Tensor directFilter(Tensor input, Tensor numerator, Tensor denominator, int axis) {
        var c = directCoefficients(numerator, denominator);
        var timeFirst = moveAxis(input, axis, 0);
        var delays = Tensor.full(delayShape(timeFirst, c.order()), ScalarValue.zero(batchType(input)));
        return moveAxis(directFilter(timeFirst, c, delays).signal(), 0, axis);
    }

    /** As above, with initial and final delays replacing the signal's filtered axis. */
    public static DirectResult directFilter(Tensor input, Tensor numerator, Tensor denominator, int axis, Tensor initialDelays) {
        var timeFirst = moveAxis(input, axis, 0);
        var delays = moveAxis(initialDelays, axis, -1);
        var result = directFilter(timeFirst, directCoefficients(numerator, denominator), delays);
        return new DirectResult(moveAxis(result.signal(), 0, axis), moveAxis(result.finalDelays(), -1, axis));
    }

    /** Applies a transfer function forward and backward with a padded, steady-state start. */
    public static Tensor directFilterZeroPhase(Tensor input, Tensor numerator, Tensor denominator,
                                               int axis, SignalBoundary boundary, long padLength) {
        var signal = moveAxis(input, axis, -1);
        var type = batchType(signal);
        long length = signal.descriptor().shape().dimension(-1).staticSize().orElse(0);
        signal = extend(signal, length, padLength, boundary);
        var c = directCoefficients(numerator, denominator);
        requireType(c.b(), type);
        var steady = directInitialState(numerator, denominator);
        var forward = filterFromSteadyState(signal, c, steady).flip(-1);
        var back = filterFromSteadyState(forward, c, steady).flip(-1);
        return moveAxis(back.sliceAxis(-1, padLength, padLength + length), -1, axis);
    }

    private static Tensor extend(Tensor signal, long length, long padLength, SignalBoundary boundary) {
        if (length < 1 || padLength < 0 || padLength >= length)
            throw new IllegalArgumentException("Expected 0 <= pad length < signal length.");
        if (padLength == 0) return signal;
        var indices = Tensor.iota(Shape.of(Math.addExact(length, Math.multiplyExact(2, padLength))), 0, DataType.INT64)
                .sub(ScalarValue.int64(padLength));
        return boundary.gather(signal, indices, length, 0);
    }

    private static Tensor filterFromSteadyState(Tensor signal, Coefficients coefficients, Tensor steady) {
        var delays = signal.select(-1, 0).expandDims(-1).mul(steady);
        return moveAxis(directFilter(moveAxis(signal, -1, 0), coefficients, delays).signal(), 0, -1);
    }

    /**
     * Applies Gustafsson's initial-state method. Set impulseLength to zero to use
     * the complete response, or supply an effective impulse length to correct the ends only.
     */
    public static Tensor directFilterGustafsson(Tensor input, Tensor numerator, Tensor denominator,
                                                int axis, long impulseLength) {
        var type = batchType(input);
        requireType(numerator, type);
        requireType(denominator, type);
        if (impulseLength < 0) throw new IllegalArgumentException("Impulse length must be nonnegative.");
        var signal = moveAxis(input, axis, 0);
        var shape = signal.descriptor().shape();
        long length = shape.dimension(0).staticSize().orElse(0);
        if (length < 1 || !shape.isFullyStatic()) throw new IllegalArgumentException("Expected a nonempty static signal.");
        var c = directCoefficients(numerator.cast(DataType.FLOAT64), denominator.cast(DataType.FLOAT64));
        long order = c.order();
        if (order == 0) {
            var gain = c.b().select(0, 0).cast(type);
            return input.mul(gain.mul(gain));
        }
        long m = impulseLength == 0 || impulseLength >= length - impulseLength ? length : impulseLength;

        // Each column is the zero-input impulse response to one filter delay.
        var obs = directFilter(Tensor.full(Shape.of(m, order), ScalarValue.float64(0)), c, Lti.identity(order)).signal();
        var obsReverse = obs.flip(0);
        var zero = Tensor.full(Shape.of(order, order), ScalarValue.float64(0));
        var s = directFilter(obsReverse, c, zero).signal();
        var sr = s.flip(0);
        var x = signal.cast(DataType.FLOAT64).reshape(length, -1);
        var delays = Tensor.full(delayShape(x, order), ScalarValue.float64(0));
        var fb = directFilter(directFilter(x, c, delays).signal().flip(0), c, delays).signal().flip(0);
        var bf = directFilter(directFilter(x.flip(0), c, delays).signal().flip(0), c, delays).signal();
        var difference = bf.sub(fb);
        var left = sr.sub(obs);
        var right = obsReverse.sub(s);
        Tensor correction;
        if (m == length) {
            var initial = LeastSquaresDiscretization.minimumNorm(Tensor.concat(1, left, right), difference);
            correction = Tensor.concat(1, sr, obsReverse).matmul(initial);
        } else {
            var matrixZero = Tensor.full(Shape.of(m, order), ScalarValue.float64(0));
            var system = Tensor.concat(0, Tensor.concat(1, left, matrixZero), Tensor.concat(1, matrixZero, right));
            var ends = Tensor.concat(0, difference.sliceAxis(0, 0, m), difference.sliceAxis(0, length - m, length));
            var initial = LeastSquaresDiscretization.minimumNorm(system, ends);
            var first = sr.matmul(initial.sliceAxis(0, 0, order));
            var last = obsReverse.matmul(initial.sliceAxis(0, order, 2 * order));
            correction = SignalShapes.padAxis(first, 0, 0, length - m).add(SignalShapes.padAxis(last, 0, length - m, 0));
        }
        return moveAxis(fb.add(correction).reshape(shape).cast(type), 0, axis);
    }

    public record DirectResult(Tensor signal, Tensor finalDelays) {}

    /** Direct-form delays for a constant unit input from the infinite past. */
    public static Tensor directInitialState(Tensor numerator, Tensor denominator) {
        var c = directCoefficients(numerator, denominator);
        var error = c.b().sub(c.a().mul(c.b().sum().div(c.a().sum())));
        return error.cumSum(0, false, true).sliceAxis(0, 1, c.order() + 1);
    }

    /** Direct-form delays from past samples ordered from most recent to oldest. */
    public static Tensor initialStateFromHistory(Tensor numerator, Tensor denominator, Tensor pastInputs, Tensor pastOutputs) {
        var coefficients = directCoefficients(numerator, denominator);
        var type = numerator.descriptor().dataType();
        requireType(pastInputs, type);
        requireType(pastOutputs, type);
        long n = coefficients.order();
        var input = SignalProcessing.history(pastInputs, n);
        var output = SignalProcessing.history(pastOutputs, n);
        if (n == 0) return input;
        var state = new ArrayList<Tensor>();
        for (long i = 0; i < n; i++) {
            long length = n - i;
            var value = coefficients.b().sliceAxis(0, i + 1, n + 1).mul(input.sliceAxis(0, 0, length))
                    .sub(coefficients.a().sliceAxis(0, i + 1, n + 1).mul(output.sliceAxis(0, 0, length))).sum();
            state.add(value);
        }
        return stack(state);
    }

    public record Deconvolution(Tensor quotient, Tensor remainder) {}

    /** Computes the polynomial quotient and remainder by inverse filtering. */
    public static Deconvolution deconvolve(Tensor signal, Tensor divisor) {
        var type = signalType(signal);
        requireType(divisor, type);
        var n = vectorLength(signal);
        var d = vectorLength(divisor);
        var unit = Tensor.full(Shape.of(1), ScalarValue.one(type));
        if (d > n) return new Deconvolution(Tensor.full(Shape.of(0), ScalarValue.zero(type)), signal);
        var quotient = directFilter(signal.sliceAxis(0, 0, n - d + 1), unit, divisor);
        return new Deconvolution(quotient, signal.sub(Convolution.convolve(divisor, quotient, Convolution.Mode.FULL)));
    }

    /** Forward and backward first-order IIR with symmetric boundary extension. */
    public static Tensor symmetricFirstOrder(Tensor input, double gain, double pole) {
        if (!Double.isFinite(gain) || !(Math.abs(pole) < 1))
            throw new IllegalArgumentException("Expected a finite gain and a pole strictly inside the unit circle");
        return symmetricIir(input, gain, new double[]{1, -pole});
    }

    /** Forward and backward symmetric IIR with a conjugate pole pair. */
    public static Tensor symmetricSecondOrder(Tensor input, double radius, double radians) {
        if (!(radius > 0 && radius < 1) || !Double.isFinite(radians))
            throw new IllegalArgumentException("Expected a pole radius in (0, 1) and finite phase");
        double a1 = -2 * radius * Math.cos(radians);
        double a2 = radius * radius;
        double gain = 1 + a1 + a2;
        return symmetricIir(input, gain * gain, new double[]{1, a1, a2});
    }

    private static Tensor symmetricIir(Tensor input, double gain, double[] a) {
        var type = signalType(input);
        long n = vectorLength(input);
        long length = Math.multiplyExact(n, 2);
        var work = input.cast(DataType.FLOAT64);
        var extension = Tensor.concat(0, work, work.flip(0));
        var spectrum = Fourier.transform(extension.expandDims(-1), 0, Fourier.Mode.RFFT);
        var response = new TransferFunction.Discrete(Zpk.tensor(new double[]{1}), Zpk.tensor(a), 1)
                .frequencyResponse(Fourier.rfftfreq(length));
        var power = response.real().mul(response.real()).add(response.imaginary().mul(response.imaginary())).mul(gain);
        return Fourier.transform(spectrum.mul(power.expandDims(-1)), 0, length, Fourier.Mode.IRFFT)
                .squeeze(-1).sliceAxis(0, 0, n).cast(type);
    }

    private record Coefficients(Tensor a, Tensor b, long order) {}

    private static Coefficients directCoefficients(Tensor numerator, Tensor denominator) {
        var type = signalType(numerator);
        requireType(denominator, type);
        long b = vectorLength(numerator), a = vectorLength(denominator);
        long size = Math.max(a, b);
        var leading = denominator.select(0, 0);
        var zero = ScalarValue.zero(type);
        return new Coefficients(denominator.pad(new long[]{0}, new long[]{size - a}, zero).div(leading),
                numerator.pad(new long[]{0}, new long[]{size - b}, zero).div(leading), size - 1);
    }

    private static DirectResult directFilter(Tensor input, Coefficients coefficients, Tensor delays) {
        var type = batchType(input);
        requireType(coefficients.b(), type);
        requireType(delays, type);
        long n = coefficients.order();
        var expected = delayShape(input, n);
        if (!delays.descriptor().shape().equals(expected)) throw new IllegalArgumentException("Wrong shape for filter delays");
        if (n == 0) return new DirectResult(input.mul(coefficients.b().select(0, 0)), delays);
        var nextInput = Tensor.input(type, sampleShape(input));
        var state = Tensor.input(type, expected);
        var a = Tensor.input(type, Shape.of(n + 1));
        var b = Tensor.input(type, Shape.of(n + 1));
        var out = b.select(0, 0).mul(nextInput).add(state.select(-1, 0));
        var tail = SignalShapes.padAxis(state, -1, 0, 1).sliceAxis(-1, 1, n + 1);
        var next = tail.add(b.sliceAxis(0, 1, n + 1).mul(nextInput.expandDims(-1)))
                .sub(a.sliceAxis(0, 1, n + 1).mul(out.expandDims(-1)));
        var body = new ScanBody(List.of(state), List.of(nextInput), List.of(a, b), List.of(next), List.of(out));
        var scan = ScanOps.apply(List.of(delays), List.of(input), List.of(coefficients.a(), coefficients.b()), body, false);
        return new DirectResult(scan.outputs().getFirst(), scan.finalCarry().getFirst());
    }

    private static DataType batchType(Tensor signal) {
        var descriptor = signal.descriptor();
        var type = descriptor.dataType();
        if (!descriptor.shape().isRanked() || descriptor.shape().rank() < 1 || descriptor.hasLogicalFormat()
                || type != DataType.FLOAT32 && type != DataType.FLOAT64)
            throw new IllegalArgumentException("Expected a ranked, dense FLOAT32 or FLOAT64 signal.");
        return type;
    }

    private static Shape sampleShape(Tensor timeFirst) {
        return Shape.ofDimensions(timeFirst.descriptor().shape().dimensions().stream().skip(1).toArray(Dimension[]::new));
    }

    private static Shape delayShape(Tensor timeFirst, long order) {
        var dimensions = timeFirst.descriptor().shape().dimensions().toArray(Dimension[]::new);
        System.arraycopy(dimensions, 1, dimensions, 0, dimensions.length - 1);
        dimensions[dimensions.length - 1] = new StaticDimension(order);
        return Shape.ofDimensions(dimensions);
    }

    private static long vectorLength(Tensor vector) {
        signalType(vector);
        var length = vector.descriptor().shape().dimension(0).staticSize().orElse(0);
        if (length < 1) throw new IllegalArgumentException("Expected a nonempty static vector");
        return length;
    }

    private static SosResult filter(Tensor signal, Tensor sections, Tensor delays, long count, DataType type) {
        var nextDelays = new ArrayList<Tensor>();
        var state = Tensor.input(type, delayShape(signal, 2));
        var input = Tensor.input(type, sampleShape(signal));
        var row = Tensor.input(type, Shape.of(6));
        var output = row.select(0, 0).mul(input).add(state.select(-1, 0));
        var next = Tensor.stack(-1, row.select(0, 1).mul(input).sub(row.select(0, 4).mul(output)).add(state.select(-1, 1)),
                row.select(0, 2).mul(input).sub(row.select(0, 5).mul(output)));
        var body = new ScanBody(List.of(state), List.of(input), List.of(row), List.of(next), List.of(output));
        for (long i = 0; i < count; i++) {
            var coefficients = sections.select(0, i);
            var scan = ScanOps.apply(List.of(delays.select(0, i)), List.of(signal),
                    List.of(coefficients.div(coefficients.select(0, 3))), body, false);
            nextDelays.add(scan.finalCarry().getFirst());
            signal = scan.outputs().getFirst();
        }
        return new SosResult(signal, stack(nextDelays));
    }

    private static Tensor steadyState(Tensor sections, long count, DataType type) {
        var initial = new ArrayList<Tensor>();
        var prefixGain = Tensor.scalar(ScalarValue.one(type));
        for (long i = 0; i < count; i++) {
            var row = sections.select(0, i);
            var a0 = row.select(0, 3);
            var dcGain = row.sliceAxis(0, 0, 3).sum().div(row.sliceAxis(0, 3, 6).sum());
            var first = dcGain.sub(row.select(0, 0).div(a0));
            var second = row.select(0, 2).sub(row.select(0, 5).mul(dcGain)).div(a0);
            initial.add(Tensor.stack(0, first, second).mul(prefixGain));
            prefixGain = prefixGain.mul(dcGain);
        }
        return stack(initial);
    }

    private static Tensor stack(List<Tensor> rows) { return Tensor.stack(0, rows.toArray(Tensor[]::new)); }

    private static DataType signalType(Tensor signal) {
        var descriptor = signal.descriptor();
        var type = descriptor.dataType();
        var shape = descriptor.shape();
        if (!shape.isRanked() || shape.rank() != 1 || descriptor.hasLogicalFormat()
                || type != DataType.FLOAT32 && type != DataType.FLOAT64)
            throw new IllegalArgumentException("Expected a real FLOAT32 or FLOAT64 vector.");
        return type;
    }

    private static long sectionCount(Tensor sections, DataType type) {
        requireType(sections, type);
        var shape = sections.descriptor().shape();
        if (!shape.isRanked() || shape.rank() != 2 || shape.dimension(1).staticSize().orElse(0) != 6
                || shape.dimension(0).staticSize().orElse(0) <= 0)
            throw new IllegalArgumentException("SOS coefficients must have a static shape [sections,6] with at least one row.");
        return shape.dimension(0).staticSize().orElseThrow();
    }

    private static void requireType(Tensor operand, DataType type) {
        var descriptor = operand.descriptor();
        if (descriptor.hasLogicalFormat() || descriptor.dataType() != type)
            throw new IllegalArgumentException("Signal, coefficients and delays must use the same dtype.");
    }
}
