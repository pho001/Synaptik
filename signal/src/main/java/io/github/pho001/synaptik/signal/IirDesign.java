package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.signal.Zpk.Root;

import java.util.ArrayList;
import java.util.List;
import java.util.function.DoubleFunction;
import java.util.function.Function;

/** Analog IIR prototypes, frequency transformations and digital filter design. */
public final class IirDesign {
    private IirDesign() {}

    public enum Band { LOW_PASS, HIGH_PASS, BAND_PASS, BAND_STOP }
    public enum BesselNormalization { PHASE, DELAY, MAGNITUDE }
    public enum Family { BUTTERWORTH, CHEBYSHEV_I, CHEBYSHEV_II, ELLIPTIC }

    /** Minimum prototype order and critical frequencies, in the units of the input edges. */
    public record Order(int order, Band band, double[] critical) {
        public Order { critical = critical.clone(); }
        @Override public double[] critical() { return critical.clone(); }
    }

    /** Selects a minimum order from digital passband and stopband edges in hertz. */
    public static Order digitalOrder(Family family, double[] passHz, double[] stopHz,
                                     double rippleDb, double attenuationDb, double sampleRate) {
        positive(sampleRate, "Sample rate");
        var result = selectOrder(family, prewarp(passHz, sampleRate), prewarp(stopHz, sampleRate), rippleDb, attenuationDb);
        var critical = result.critical();
        for (int i = 0; i < critical.length; i++) critical[i] = Math.atan(critical[i]) * sampleRate / Math.PI;
        return new Order(result.order(), result.band(), critical);
    }

    /** Selects a minimum order from analog passband and stopband edges in radians per second. */
    public static Order analogOrder(Family family, double[] pass, double[] stop, double rippleDb, double attenuationDb) {
        return selectOrder(family, pass.clone(), stop.clone(), rippleDb, attenuationDb);
    }

    /** Designs a minimum-order digital filter from its passband and stopband requirements. */
    public static Zpk.Discrete design(Family family, double[] passHz, double[] stopHz,
                                      double rippleDb, double attenuationDb, double sampleRate) {
        var result = digitalOrder(family, passHz, stopHz, rippleDb, attenuationDb, sampleRate);
        return digital(prototype(family, result.order(), rippleDb, attenuationDb), result.band(), sampleRate, result.critical());
    }

    /** Designs a minimum-order analog filter from its passband and stopband requirements. */
    public static Zpk.Continuous designAnalog(Family family, double[] pass, double[] stop,
                                              double rippleDb, double attenuationDb) {
        var result = analogOrder(family, pass, stop, rippleDb, attenuationDb);
        return analog(prototype(family, result.order(), rippleDb, attenuationDb), result.band(), result.critical());
    }

    /** Unrounded analog band-stop order when the specified passband edge is moved to the candidate. */
    public static double bandStopObjective(Family family, double candidate, int edge, double[] pass, double[] stop,
                                           double rippleDb, double attenuationDb) {
        if (pass.length != 2 || stop.length != 2 || edge < 0 || edge > 1)
            throw new IllegalArgumentException("Expected two edges per band and a passband index of 0 or 1");
        positive(rippleDb, "Ripple");
        positive(attenuationDb - rippleDb, "Attenuation above ripple");
        var trial = pass.clone();
        trial[edge] = candidate;
        if (!(0 < trial[0] && trial[0] < stop[0] && stop[0] < stop[1] && stop[1] < trial[1])
                || !Double.isFinite(trial[1])) throw new IllegalArgumentException("Expected strictly nested stopband edges");
        double natural = Math.min(naturalFrequency(Band.BAND_STOP, trial, stop[0]), naturalFrequency(Band.BAND_STOP, trial, stop[1]));
        return exactOrder(family, natural, attenuationRatio(rippleDb, attenuationDb));
    }

    /** Second-order notch filter centered at frequencyHz with the specified quality factor. */
    public static TransferFunction.Discrete notch(double frequencyHz, double quality, double sampleRate) {
        return resonator(frequencyHz, quality, sampleRate, true);
    }

    /** Second-order peak filter centered at frequencyHz with the specified quality factor. */
    public static TransferFunction.Discrete peak(double frequencyHz, double quality, double sampleRate) {
        return resonator(frequencyHz, quality, sampleRate, false);
    }

    /** Comb filter with equally spaced notches or peaks, optionally passing DC. */
    public static TransferFunction.Discrete comb(double spacingHz, double quality, double sampleRate,
                                                boolean notch, boolean passZero) {
        edge(spacingHz, sampleRate);
        double samples = sampleRate / spacingHz;
        if (samples > Integer.MAX_VALUE - 1 || Math.abs(samples - Math.rint(samples)) > 8 * Math.ulp(samples))
            throw new IllegalArgumentException("The sample rate must be a representable integer multiple of the comb spacing");
        int delay = (int) Math.rint(samples);
        double a = resonatorGain(Math.PI / (2 * quality), quality);
        double gain = notch ? a : 1 - a;
        double feedback = 2 * a - 1;
        var numerator = new double[delay + 1];
        var denominator = new double[delay + 1];
        numerator[0] = gain;
        double sign = notch != passZero ? -1 : 1;
        numerator[delay] = sign * (notch ? gain : -gain);
        denominator[0] = 1;
        denominator[delay] = sign * feedback;
        return new TransferFunction.Discrete(Zpk.tensor(numerator), Zpk.tensor(denominator), 1 / sampleRate);
    }

    private static TransferFunction.Discrete resonator(double frequencyHz, double quality, double sampleRate, boolean notch) {
        edge(frequencyHz, sampleRate);
        double angle = 2 * Math.PI * frequencyHz / sampleRate;
        double a = resonatorGain(angle / (2 * quality), quality);
        double cosine = -2 * Math.cos(angle);
        var numerator = notch ? new double[]{a, a * cosine, a} : new double[]{1 - a, 0, a - 1};
        return new TransferFunction.Discrete(Zpk.tensor(numerator), Zpk.tensor(new double[]{1, a * cosine, 2 * a - 1}),
                1 / sampleRate);
    }

    private static double resonatorGain(double angle, double quality) {
        positive(quality, "Quality factor");
        if (!(angle < Math.PI / 2)) throw new IllegalArgumentException("The filter bandwidth must be less than Nyquist");
        return 1 / (1 + Math.tan(angle));
    }

    private static Zpk.Continuous prototype(Family family, int order, double ripple, double attenuation) {
        return switch (family) {
            case BUTTERWORTH -> butterworthPrototype(order);
            case CHEBYSHEV_I -> chebyshev1Prototype(order, ripple);
            case CHEBYSHEV_II -> chebyshev2Prototype(order, attenuation);
            case ELLIPTIC -> ellipticPrototype(order, ripple, attenuation);
        };
    }

    private static double[] prewarp(double[] frequencies, double sampleRate) {
        var warped = frequencies.clone();
        for (int i = 0; i < warped.length; i++) {
            edge(warped[i], sampleRate);
            warped[i] = Math.tan(Math.PI * warped[i] / sampleRate);
        }
        return warped;
    }

    private static void edge(double frequency, double sampleRate) {
        positive(sampleRate, "Sample rate");
        if (!(frequency > 0 && frequency < sampleRate / 2))
            throw new IllegalArgumentException("Frequency must lie strictly between DC and Nyquist");
    }

    private static Order selectOrder(Family family, double[] pass, double[] stop, double ripple, double attenuation) {
        positive(ripple, "Ripple");
        positive(attenuation - ripple, "Attenuation above ripple");
        if (pass.length != stop.length || pass.length < 1 || pass.length > 2)
            throw new IllegalArgumentException("Expected one passband/stopband edge or two edges for each band");
        for (double value : pass) positive(value, "Passband edge");
        for (double value : stop) positive(value, "Stopband edge");
        Band band;
        if (pass.length == 1) band = pass[0] < stop[0] ? Band.LOW_PASS : Band.HIGH_PASS;
        else if (stop[0] < pass[0] && pass[0] < pass[1] && pass[1] < stop[1]) band = Band.BAND_PASS;
        else if (pass[0] < stop[0] && stop[0] < stop[1] && stop[1] < pass[1]) {
            band = Band.BAND_STOP;
            // Tighten one passband edge until both stopband edges have equal mapped magnitude.
            if (pass[0] * pass[1] < stop[0] * stop[1]) pass[0] = stop[0] * stop[1] / pass[1];
            else pass[1] = stop[0] * stop[1] / pass[0];
        } else throw new IllegalArgumentException("Passband and stopband edges must be strictly nested");
        double natural = naturalFrequency(band, pass, stop[0]);
        if (stop.length == 2) natural = Math.min(natural, naturalFrequency(band, pass, stop[1]));
        if (!(natural > 1)) throw new IllegalArgumentException("Passband and stopband edges must be distinct");
        double gp = Math.expm1(ripple * Math.log(10) / 10);
        double ratio = attenuationRatio(ripple, attenuation);
        double exactOrder = exactOrder(family, natural, ratio);
        if (!Double.isFinite(exactOrder) || exactOrder > Integer.MAX_VALUE)
            throw new IllegalArgumentException("Filter order is outside the representable range");
        int order = Math.max(1, (int) Math.ceil(exactOrder));
        double cutoff = switch (family) {
            case BUTTERWORTH -> Math.pow(gp, -.5 / order);
            case CHEBYSHEV_II -> Math.cosh(acosh(Math.sqrt(ratio)) / order);
            default -> 1;
        };
        double[] critical = switch (band) {
            case LOW_PASS -> new double[]{pass[0] * cutoff};
            case HIGH_PASS -> new double[]{pass[0] / cutoff};
            case BAND_PASS, BAND_STOP -> {
                double halfWidth = .5 * (pass[1] - pass[0]) * (band == Band.BAND_PASS ? cutoff : 1 / cutoff);
                double high = Math.hypot(halfWidth, Math.sqrt(pass[0]) * Math.sqrt(pass[1])) + halfWidth;
                yield new double[]{pass[0] / high * pass[1], high};
            }
        };
        return new Order(order, band, critical);
    }

    private static double naturalFrequency(Band band, double[] pass, double stop) {
        return switch (band) {
            case LOW_PASS -> stop / pass[0];
            case HIGH_PASS -> pass[0] / stop;
            case BAND_PASS -> Math.abs((stop - pass[0] * (pass[1] / stop)) / (pass[1] - pass[0]));
            case BAND_STOP -> Math.abs((pass[1] - pass[0]) / (stop - pass[0] * (pass[1] / stop)));
        };
    }

    private static double acosh(double x) { return Math.log(x + Math.sqrt(x - 1) * Math.sqrt(x + 1)); }

    private static double attenuationRatio(double ripple, double attenuation) {
        return Math.expm1(attenuation * Math.log(10) / 10) / Math.expm1(ripple * Math.log(10) / 10);
    }

    private static double exactOrder(Family family, double natural, double ratio) {
        double omega = 1 / natural;
        double m = omega * omega;
        double m1 = 1 / ratio;
        return switch (family) {
            case BUTTERWORTH -> Math.log(ratio) / (2 * Math.log(natural));
            case CHEBYSHEV_I, CHEBYSHEV_II -> acosh(Math.sqrt(ratio)) / acosh(natural);
            case ELLIPTIC -> ellipticK(m) * ellipticK(1 - m1) / (ellipticK(1 - m) * ellipticK(m1));
        };
    }

    /** Unit-cutoff analog Butterworth prototype. */
    public static Zpk.Continuous butterworthPrototype(int order) {
        return new Zpk.Continuous(List.of(), symmetric(order, angle -> new Root(-Math.sin(angle), Math.cos(angle))), 1);
    }

    /** Analog Chebyshev I prototype, with passband ripple in dB. */
    public static Zpk.Continuous chebyshev1Prototype(int order, double rippleDb) {
        positive(rippleDb, "Ripple");
        order(order);
        double epsilon = Math.sqrt(Math.expm1(rippleDb * Math.log(10) / 10));
        double mu = asinh(1 / epsilon) / order;
        var poles = symmetric(order, angle -> new Root(-Math.sinh(mu) * Math.sin(angle), Math.cosh(mu) * Math.cos(angle)));
        double gain = productAtZero(poles);
        if (order % 2 == 0) gain /= Math.hypot(1, epsilon);
        return new Zpk.Continuous(List.of(), poles, gain);
    }

    /** Analog Chebyshev II prototype, with stopband attenuation in dB. */
    public static Zpk.Continuous chebyshev2Prototype(int order, double attenuationDb) {
        positive(attenuationDb, "Attenuation");
        order(order);
        double mu = asinh(Math.sqrt(Math.expm1(attenuationDb * Math.log(10) / 10))) / order;
        var poles = symmetric(order, angle -> divide(new Root(1, 0),
                new Root(-Math.sinh(mu) * Math.sin(angle), -Math.cosh(mu) * Math.cos(angle))));
        var zeros = symmetricZeros(order, angle -> 1 / Math.cos(angle));
        return new Zpk.Continuous(zeros, poles, productAtZero(poles) / productAtZero(zeros));
    }

    /** Cauer elliptic prototype, with passband ripple and stopband attenuation in dB. */
    public static Zpk.Continuous ellipticPrototype(int order, double rippleDb, double attenuationDb) {
        order(order);
        positive(rippleDb, "Ripple");
        positive(attenuationDb - rippleDb, "Attenuation above ripple");
        double eps = Math.sqrt(Math.expm1(rippleDb * Math.log(10) / 10));
        if (order == 1) return new Zpk.Continuous(List.of(), List.of(new Root(-1 / eps, 0)), 1 / eps);
        double m1 = eps * eps / Math.expm1(attenuationDb * Math.log(10) / 10);
        double k1 = ellipticK(m1);
        double q = Math.exp(-Math.PI * ellipticK(1 - m1) / (order * k1));
        double numerator = 1, denominator = 1;
        for (int j = 1; j < 256; j++) {
            double term = Math.pow(q, (double) j * j);
            numerator += term * Math.pow(q, j);
            denominator += 2 * term;
            if (term < Math.ulp(1.0)) break;
        }
        double m = 16 * q * Math.pow(numerator / denominator, 4);
        double k = ellipticK(m);
        double low = 0, high = ellipticK(1 - m1);
        for (int i = 0; i < 60; i++) {
            double mid = (low + high) / 2;
            var value = jacobi(mid, 1 - m1);
            if (value.sn() < value.cn() / eps) low = mid;
            else high = mid;
        }
        var v = jacobi(k * (low + high) / (2 * order * k1), 1 - m);
        var poles = new ArrayList<Root>();
        var zeros = new ArrayList<Root>();
        for (int j = 1 - order % 2; j < order; j += 2) {
            var u = jacobi(j * k / order, m);
            double term = u.dn() * v.sn();
            double scale = 1 - term * term;
            double real = -u.cn() * v.cn() * term / scale;
            double imaginary = u.sn() * v.dn() / scale;
            if (j == 0) poles.add(new Root(real, 0));
            else {
                pair(poles, new Root(real, imaginary));
                pair(zeros, new Root(0, 1 / (Math.sqrt(m) * u.sn())));
            }
        }
        double gain = productAtZero(poles) / productAtZero(zeros);
        if (order % 2 == 0) gain /= Math.hypot(1, eps);
        return new Zpk.Continuous(zeros, poles, gain);
    }

    /** Analog Thomson/Bessel prototype with phase, delay, or −3 dB normalization. */
    public static Zpk.Continuous besselPrototype(int order, BesselNormalization normalization) {
        order(order);
        var coefficients = new double[order + 1];
        coefficients[0] = 1;
        for (int i = 1; i <= order; i++)
            coefficients[i] = coefficients[i - 1] * (order + (double) i) * (order - (double) i + 1) / (2 * i);
        var delay = Zpk.Continuous.fromTransferFunction(new double[]{coefficients[order]}, coefficients);
        double scale = switch (normalization) {
            case DELAY -> 1;
            case PHASE -> Math.exp(-Math.log(coefficients[order]) / order);
            case MAGNITUDE -> {
                double lo = 0, hi = 1;
                while (logBesselGain(delay.poles(), hi) > -.5 * Math.log(2)) hi *= 2;
                for (int i = 0; i < 60; i++) {
                    double mid = (lo + hi) / 2;
                    if (logBesselGain(delay.poles(), mid) > -.5 * Math.log(2)) lo = mid;
                    else hi = mid;
                }
                yield 2 / (lo + hi);
            }
        };
        return lowPass(delay, scale);
    }

    /** Scales an analog low-pass prototype to a new critical frequency in rad/s. */
    public static Zpk.Continuous lowPass(Zpk.Continuous prototype, double cutoff) {
        positive(cutoff, "Cutoff");
        Function<Root, List<Root>> transform = root -> List.of(new Root(root.real() * cutoff, root.imaginary() * cutoff));
        return new Zpk.Continuous(map(prototype.zeros(), transform), map(prototype.poles(), transform),
                prototype.gain() * Math.pow(cutoff, relativeDegree(prototype)));
    }

    /** Transforms a low-pass prototype into an analog high-pass filter. */
    public static Zpk.Continuous highPass(Zpk.Continuous prototype, double cutoff) {
        positive(cutoff, "Cutoff");
        Function<Root, List<Root>> transform = root -> List.of(divide(new Root(cutoff, 0), root));
        var zeros = map(prototype.zeros(), transform);
        zeros.addAll(java.util.Collections.nCopies(relativeDegree(prototype), new Root(0, 0)));
        return new Zpk.Continuous(zeros, map(prototype.poles(), transform), dcGain(prototype));
    }

    /** Transforms a low-pass prototype into an analog band-pass filter. */
    public static Zpk.Continuous bandPass(Zpk.Continuous prototype, double center, double bandwidth) {
        return band(prototype, center, bandwidth, false);
    }

    /** Transforms a low-pass prototype into an analog band-stop filter. */
    public static Zpk.Continuous bandStop(Zpk.Continuous prototype, double center, double bandwidth) {
        return band(prototype, center, bandwidth, true);
    }

    /** Frequency transformation directly on analog transfer coefficients, without factoring the polynomials. */
    public static TransferFunction.Continuous analog(TransferFunction.Continuous prototype, Band band, double... edges) {
        boolean single = band == Band.LOW_PASS || band == Band.HIGH_PASS;
        if (edges.length != (single ? 1 : 2) || !single && !(edges[1] > edges[0]))
            throw new IllegalArgumentException("Expected one cutoff or two increasing cutoffs");
        positive(edges[0], "Cutoff");
        if (!single) positive(edges[1], "Upper cutoff");
        var type = prototype.numerator().descriptor().dataType();
        double width = single ? 0 : edges[1] - edges[0];
        double centerSquared = single ? 0 : edges[0] * edges[1];
        var terms = switch (band) {
            case LOW_PASS -> new double[][]{{1, 0}, {edges[0]}};
            case HIGH_PASS -> new double[][]{{edges[0]}, {1, 0}};
            case BAND_PASS -> new double[][]{{1, 0, centerSquared}, {width, 0}};
            case BAND_STOP -> new double[][]{{width, 0}, {1, 0, centerSquared}};
        };
        var p = Zpk.tensor(terms[0]);
        var q = Zpk.tensor(terms[1]);
        long degree = Math.max(coefficientCount(prototype.numerator()), coefficientCount(prototype.denominator())) - 1;
        long outputDegree = Math.multiplyExact(degree, Math.max(terms[0].length, terms[1].length) - 1);
        return new TransferFunction.Continuous(substitute(prototype.numerator(), p, q, degree, outputDegree).cast(type),
                substitute(prototype.denominator(), p, q, degree, outputDegree).cast(type));
    }

    private static Tensor substitute(Tensor coefficients, Tensor p, Tensor q, long degree, long outputDegree) {
        var values = coefficients.cast(p.descriptor().dataType());
        var qPower = Zpk.tensor(new double[]{1});
        var sum = values.sliceAxis(0, 0, 1);
        long length = coefficientCount(values);
        for (long j = 1; j <= degree; j++) {
            qPower = Convolution.convolve(qPower, q, Convolution.Mode.FULL);
            if (j < length) {
                var leading = Convolution.convolve(sum, p, Convolution.Mode.FULL);
                var trailing = qPower.mul(values.select(0, j));
                long n = Math.max(coefficientCount(leading), coefficientCount(trailing));
                sum = leftPad(leading, n - coefficientCount(leading)).add(leftPad(trailing, n - coefficientCount(trailing)));
            } else {
                sum = Convolution.convolve(sum, q, Convolution.Mode.FULL);
            }
        }
        return leftPad(sum, outputDegree + 1 - coefficientCount(sum));
    }

    private static Tensor leftPad(Tensor values, long count) {
        return count == 0 ? values : values.pad(new long[]{count}, new long[]{0}, 0);
    }

    private static long coefficientCount(Tensor values) {
        return values.descriptor().shape().dimension(0).staticSize().orElseThrow();
    }

    /** Prewarps the specified edges in Hz and applies the bilinear transform. */
    public static Zpk.Discrete digital(Zpk.Continuous prototype, Band band, double sampleRate, double... criticalHz) {
        positive(sampleRate, "Sample rate");
        double[] edges = criticalHz.clone();
        for (int i = 0; i < edges.length; i++) {
            if (!(edges[i] > 0 && edges[i] < sampleRate / 2)) throw new IllegalArgumentException("Invalid digital filter edge");
            edges[i] = 2 * sampleRate * Math.tan(Math.PI * edges[i] / sampleRate);
        }
        return bilinear(analog(prototype, band, edges), sampleRate);
    }

    /** Applies the specified analog frequency transformation with edges in rad/s. */
    public static Zpk.Continuous analog(Zpk.Continuous prototype, Band band, double... edges) {
        boolean single = band == Band.LOW_PASS || band == Band.HIGH_PASS;
        if (edges.length != (single ? 1 : 2) || !single && !(edges[1] > edges[0]))
            throw new IllegalArgumentException("Expected one cutoff or two increasing cutoffs");
        positive(edges[0], "Cutoff");
        if (!single) positive(edges[1], "Upper cutoff");
        return switch (band) {
            case LOW_PASS -> lowPass(prototype, edges[0]);
            case HIGH_PASS -> highPass(prototype, edges[0]);
            case BAND_PASS -> bandPass(prototype, Math.sqrt(edges[0]) * Math.sqrt(edges[1]), edges[1] - edges[0]);
            case BAND_STOP -> bandStop(prototype, Math.sqrt(edges[0]) * Math.sqrt(edges[1]), edges[1] - edges[0]);
        };
    }

    /** Bilinear mapping of a proper analog ZPK transfer function. */
    public static Zpk.Discrete bilinear(Zpk.Continuous analog, double sampleRate) {
        positive(sampleRate, "Sample rate");
        double scale = 2 * sampleRate;
        Function<Root, List<Root>> transform = root -> List.of(divide(
                new Root(scale + root.real(), root.imaginary()), new Root(scale - root.real(), -root.imaginary())));
        var zeros = map(analog.zeros(), transform);
        zeros.addAll(java.util.Collections.nCopies(relativeDegree(analog), new Root(-1, 0)));
        double gain = analog.gain() * productAt(analog.zeros(), scale) / productAt(analog.poles(), scale);
        return new Zpk.Discrete(zeros, map(analog.poles(), transform), gain, 1 / sampleRate);
    }

    /** Logarithmic frequency axis spanning the analog poles and zeros, in radians per second. */
    public static Tensor frequencyGrid(Zpk.Continuous model, int count) {
        if (count < 1) throw new IllegalArgumentException("Expected a positive frequency count");
        var roots = new ArrayList<>(model.poles().isEmpty() ? List.of(new Root(-1000, 0)) : model.poles());
        model.zeros().stream().filter(root -> Math.hypot(root.real(), root.imaginary()) < 1e5).forEach(roots::add);
        double min = Double.POSITIVE_INFINITY, max = 0;
        for (var root : roots) {
            double y = Math.abs(root.imaginary());
            double x = Math.abs(Math.hypot(root.real(), y) < 1e-10 ? root.real() + 1 : root.real());
            min = Math.min(min, x + 2 * y);
            max = Math.max(max, 3 * x + 1.5 * y);
        }
        double lo = Math.rint(Math.log10(.1 * min) - .5), hi = Math.rint(Math.log10(max) + .5);
        var frequencies = new double[count];
        for (int i = 0; i < count; i++) frequencies[i] = Math.pow(10, lo + (hi - lo) * i / Math.max(1, count - 1));
        return Zpk.tensor(frequencies);
    }

    /** Eighth-order digital gammatone approximation in descending powers of z. */
    public static TransferFunction.Discrete gammatone(double frequencyHz, double sampleRate) {
        double width = gammatoneWidth(frequencyHz, sampleRate) / sampleRate;
        double angle = 2 * Math.PI * frequencyHz / sampleRate;
        double r = Math.exp(-width);
        double[] a = {1};
        for (int i = 0; i < 4; i++) {
            var next = new double[a.length + 2];
            for (int j = 0; j < a.length; j++) {
                next[j] += a[j];
                next[j + 1] -= 2 * r * Math.cos(angle) * a[j];
                next[j + 2] += r * r * a[j];
            }
            a = next;
        }
        double u = -Math.expm1(-width);
        double x = u + 2 * r * Math.pow(Math.sin(angle), 2), y = r * Math.sin(2 * angle);
        double re = x * x - y * y, im = 2 * x * y;
        double gain = 2 * Math.pow(u * Math.hypot(x, y), 4) / Math.hypot(Math.pow(u, 4) + re * re - im * im, 2 * re * im);
        var b = new double[]{gain, -4 * gain * r * Math.cos(angle), 6 * gain * r * r * Math.cos(2 * angle),
                -4 * gain * Math.pow(r, 3) * Math.cos(3 * angle), gain * Math.pow(r, 4) * Math.cos(4 * angle), 0, 0, 0, 0};
        return new TransferFunction.Discrete(Zpk.tensor(b), Zpk.tensor(a), 1 / sampleRate);
    }

    static double gammatoneWidth(double frequencyHz, double sampleRate) {
        edge(frequencyHz, sampleRate);
        return 2 * Math.PI * 1.019 * 24.7 * (1 + 4.37 * frequencyHz / 1000);
    }

    private static Zpk.Continuous band(Zpk.Continuous source, double center, double bandwidth, boolean stop) {
        positive(center, "Center frequency");
        positive(bandwidth, "Bandwidth");
        Function<Root, List<Root>> transform = root -> {
            var u = stop ? divide(new Root(bandwidth / 2, 0), root)
                    : new Root(root.real() * bandwidth / 2, root.imaginary() * bandwidth / 2);
            return quadratic(u, center);
        };
        var zeros = map(source.zeros(), transform);
        for (int i = 0; i < relativeDegree(source); i++) {
            if (stop) pair(zeros, new Root(0, center));
            else zeros.add(new Root(0, 0));
        }
        double gain = stop ? dcGain(source) : source.gain() * Math.pow(bandwidth, relativeDegree(source));
        return new Zpk.Continuous(zeros, map(source.poles(), transform), gain);
    }

    private static List<Root> quadratic(Root center, double frequency) {
        double x = center.real(), y = center.imaginary(), f2 = frequency * frequency;
        double real = x * x - y * y - f2;
        double imaginary = 2 * x * y;
        double size = Math.sqrt((Math.hypot(real, imaginary) + Math.abs(real)) / 2);
        double other = size == 0 ? 0 : imaginary / (2 * size);
        double a = real >= 0 ? size : Math.abs(other);
        double b = real >= 0 ? other : Math.copySign(size, imaginary);
        double sign = x * a + y * b >= 0 ? 1 : -1;
        var large = new Root(x + sign * a, y + sign * b);
        if (y == 0 && real < 0) return List.of(large, new Root(large.real(), -large.imaginary()));
        return List.of(large, divide(new Root(f2, 0), large));
    }

    private static ArrayList<Root> map(List<Root> source, Function<Root, List<Root>> transform) {
        var target = new ArrayList<Root>();
        for (var group : Zpk.realGroups(source)) {
            var mapped = transform.apply(group.getFirst());
            if (group.size() == 1) target.addAll(mapped);
            else for (var root : mapped) pair(target, root);
        }
        return target;
    }
    private static List<Root> symmetric(int order, DoubleFunction<Root> root) {
        order(order);
        var values = new ArrayList<Root>();
        for (int k = 0; k < order / 2; k++) pair(values, root.apply(Math.PI * (k + .5) / order));
        if (order % 2 != 0) values.add(new Root(root.apply(Math.PI / 2).real(), 0));
        return values;
    }
    private static List<Root> symmetricZeros(int order, java.util.function.DoubleUnaryOperator imaginary) {
        var zeros = new ArrayList<Root>();
        for (int k = 0; k < order / 2; k++) pair(zeros, new Root(0, imaginary.applyAsDouble(Math.PI * (k + .5) / order)));
        return zeros;
    }
    private static void pair(List<Root> values, Root root) {
        values.add(root);
        values.add(new Root(root.real(), -root.imaginary()));
    }
    private static Root divide(Root numerator, Root denominator) {
        double scale = Math.max(Math.abs(denominator.real()), Math.abs(denominator.imaginary()));
        if (scale == 0) throw new IllegalArgumentException("Frequency mapping is singular for this root");
        double c = denominator.real() / scale, d = denominator.imaginary() / scale;
        double a = numerator.real() / scale, b = numerator.imaginary() / scale;
        double norm = c * c + d * d;
        return new Root((a * c + b * d) / norm, (b * c - a * d) / norm);
    }
    private static int relativeDegree(Zpk.Continuous model) {
        int degree = model.poles().size() - model.zeros().size();
        if (degree < 0) throw new IllegalArgumentException("Expected a proper analog filter");
        return degree;
    }
    private static double dcGain(Zpk.Continuous model) {
        return model.gain() * productAtZero(model.zeros()) / productAtZero(model.poles());
    }
    private static double productAtZero(List<Root> roots) { return productAt(roots, 0); }
    private static double productAt(List<Root> roots, double value) {
        double product = 1;
        for (var group : Zpk.realGroups(roots)) {
            var root = group.getFirst();
            double real = value - root.real();
            product *= group.size() == 1 ? real : Math.fma(real, real, root.imaginary() * root.imaginary());
        }
        return product;
    }
    private static double logBesselGain(List<Root> poles, double omega) {
        double gain = 0;
        for (var p : poles) gain += Math.log(Math.hypot(p.real(), p.imaginary()) / Math.hypot(p.real(), omega - p.imaginary()));
        return gain;
    }
    private static double asinh(double x) { return Math.log(x + Math.hypot(x, 1)); }
    private static double ellipticK(double m) {
        if (!(m >= 0 && m < 1)) throw new IllegalArgumentException("Elliptic parameter is outside the representable range");
        double a = 1, b = Math.sqrt(1 - m);
        while (Math.abs(a - b) > Math.ulp(a) * 2) {
            double next = (a + b) / 2;
            b = Math.sqrt(a * b);
            a = next;
        }
        return Math.PI / (2 * a);
    }
    private record Jacobi(double sn, double cn, double dn) {}
    private static Jacobi jacobi(double u, double m) {
        double a = 1, b = Math.sqrt(1 - m);
        var ratios = new double[32];
        int n = 0;
        while (Math.abs(a - b) > Math.ulp(a) * 2) {
            double next = (a + b) / 2;
            ratios[n++] = (a - b) / (2 * next);
            b = Math.sqrt(a * b);
            a = next;
        }
        double phi = Math.scalb(a * u, n);
        while (n > 0) phi = (phi + Math.asin(ratios[--n] * Math.sin(phi))) / 2;
        double sn = Math.sin(phi);
        return new Jacobi(sn, Math.cos(phi), Math.sqrt(1 - m * sn * sn));
    }
    private static void order(int order) {
        if (order < 1) throw new IllegalArgumentException("Filter order must be positive");
    }
    private static void positive(double value, String name) {
        if (!(value > 0) || !Double.isFinite(value)) throw new IllegalArgumentException(name + " must be finite and positive");
    }
}
