package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;

import java.util.ArrayList;
import java.util.List;

/** Zeros, poles and real gain of a single-input single-output transfer function. */
public final class Zpk {
    private Zpk() {}

    /** A finite complex zero or pole. */
    public record Root(double real, double imaginary) {
        public Root {
            if (!Double.isFinite(real) || !Double.isFinite(imaginary))
                throw new IllegalArgumentException("Zeros and poles must be finite");
        }
    }

    /** Factorization in the complex s-plane. Nonreal roots occur in conjugate pairs. */
    public record Continuous(List<Root> zeros, List<Root> poles, double gain) {
        public Continuous {
            zeros = List.copyOf(zeros);
            poles = List.copyOf(poles);
            requireReal(zeros, poles, gain);
        }

        /** Factors descending-power coefficient vectors after their values are available on the host. */
        public static Continuous fromTransferFunction(double[] numerator, double[] denominator) {
            var factors = factor(numerator, denominator);
            return new Continuous(factors.zeros(), factors.poles(), factors.gain());
        }

        /** Expands the factors into FLOAT64 coefficients with a monic denominator. */
        public TransferFunction.Continuous toTransferFunction() {
            return new TransferFunction.Continuous(tensor(coefficients(zeros, gain)), tensor(coefficients(poles, 1)));
        }

        /** Factors a row-major analog SOS cascade with rows of six coefficients in descending powers of s. */
        public static Continuous fromSos(double[] sections) {
            var factors = SosConversion.factor(sections, false);
            return new Continuous(factors.zeros(), factors.poles(), factors.gain());
        }

        /** Expands into analog FLOAT64 rows [b0,b1,b2,a0,a1,a2] in descending powers of s. */
        public Tensor toSos() { return toSos(DataType.FLOAT64); }

        /** Expands into analog SOS rows in descending powers of s, rounded to FLOAT32 or FLOAT64. */
        public Tensor toSos(DataType outputType) { return SosConversion.sections(zeros, poles, gain, false, outputType); }

        /**
         * Discretizes a proper system by mapping finite roots with {@code z = exp(s * samplePeriod)}
         * and mapping each zero at infinity to -1. Matches the signed DC gain, or the leading
         * low-frequency coefficient when the continuous model has roots at the origin.
         * A non-origin root mapping to 1 prevents this normalization and raises an arithmetic error.
         */
        public Discrete discretizeMatched(double samplePeriod) {
            Lti.requirePeriod(samplePeriod);
            int zerosAtInfinity = poles.size() - zeros.size();
            if (gain != 0 && zerosAtInfinity < 0)
                throw new IllegalArgumentException("Matched pole–zero discretization requires a proper transfer function");
            var discretePoles = poles.stream().map(pole -> matchedRoot(pole, samplePeriod)).toList();
            if (gain == 0 || poles.isEmpty()) return new Discrete(List.of(), discretePoles, gain, samplePeriod);

            var discreteZeros = new ArrayList<>(zeros.stream().map(zero -> matchedRoot(zero, samplePeriod)).toList());
            double logGain = Math.log(Math.abs(gain)) + logDcRatio(poles, discretePoles, samplePeriod)
                    - logDcRatio(zeros, discreteZeros, samplePeriod) - zerosAtInfinity * Math.log(2);
            double discreteGain = Math.copySign(Math.exp(logGain), gain);
            if (!Double.isFinite(discreteGain) || discreteGain == 0)
                throw new ArithmeticException("Matched pole–zero gain is outside the FLOAT64 range");
            for (int i = 0; i < zerosAtInfinity; i++) discreteZeros.add(new Root(-1, 0));
            return new Discrete(discreteZeros, discretePoles, discreteGain, samplePeriod);
        }

        /**
         * Fits a real discrete numerator to the complex response on a uniform grid from DC to Nyquist.
         * The denominator keeps the exponentially mapped poles. The model must be proper and have
         * no poles on the imaginary axis. An ill-conditioned fit can produce NaN coefficients.
         */
        public TransferFunction.Discrete discretizeLeastSquares(double samplePeriod) {
            Lti.requirePeriod(samplePeriod);
            if (gain != 0 && zeros.size() > poles.size())
                throw new IllegalArgumentException("Least-squares discretization requires a proper transfer function");
            var discretePoles = poles.stream().map(pole -> matchedRoot(pole, samplePeriod)).toList();
            var denominator = tensor(coefficients(discretePoles, 1));
            if (gain == 0 || poles.isEmpty()) return new TransferFunction.Discrete(tensor(new double[]{gain}), denominator, samplePeriod);
            if (poles.stream().anyMatch(pole -> pole.real() == 0))
                throw new IllegalArgumentException("Least-squares discretization requires poles off the imaginary axis");
            return LeastSquaresDiscretization.fit(toTransferFunction(), denominator, poles.size(), samplePeriod);
        }
    }

    /** Factorization in the complex z-plane with a positive sample period in seconds. */
    public record Discrete(List<Root> zeros, List<Root> poles, double gain, double samplePeriod) {
        public Discrete {
            zeros = List.copyOf(zeros);
            poles = List.copyOf(poles);
            requireReal(zeros, poles, gain);
            Lti.requirePeriod(samplePeriod);
        }

        /** Factors descending-power coefficient vectors after their values are available on the host. */
        public static Discrete fromTransferFunction(double[] numerator, double[] denominator, double samplePeriod) {
            Lti.requirePeriod(samplePeriod);
            var factors = factor(numerator, denominator);
            return new Discrete(factors.zeros(), factors.poles(), factors.gain(), samplePeriod);
        }

        /** Expands the factors into FLOAT64 coefficients and preserves the sample period. */
        public TransferFunction.Discrete toTransferFunction() {
            return new TransferFunction.Discrete(tensor(coefficients(zeros, gain)), tensor(coefficients(poles, 1)), samplePeriod);
        }

        /** Factors evaluated, row-major digital SOS coefficients using the sample period in seconds. */
        public static Discrete fromSos(double[] sections, double samplePeriod) {
            Lti.requirePeriod(samplePeriod);
            var factors = SosConversion.factor(sections, true);
            return new Discrete(factors.zeros(), factors.poles(), factors.gain(), samplePeriod);
        }

        /** Expands a causal system into FLOAT64 SOS rows accepted by {@link Iir#sosFilter(Tensor, Tensor)}. */
        public Tensor toSos() { return toSos(DataType.FLOAT64); }

        /** Expands a causal system into digital SOS rows rounded to FLOAT32 or FLOAT64. */
        public Tensor toSos(DataType outputType) { return SosConversion.sections(zeros, poles, gain, true, outputType); }
    }

    record Factors(List<Root> zeros, List<Root> poles, double gain) {}

    private static Root matchedRoot(Root root, double period) {
        double radius = Math.exp(root.real() * period);
        double phase = root.imaginary() * period;
        if (!Double.isFinite(radius) || !Double.isFinite(phase))
            throw new ArithmeticException("Mapped pole or zero is outside the FLOAT64 range");
        if (phase % (2 * Math.PI) == 0) return new Root(radius, 0);
        return new Root(radius * Math.cos(phase), radius * Math.sin(phase));
    }

    private static double logDcRatio(List<Root> continuous, List<Root> discrete, double period) {
        double sum = 0;
        for (int i = 0; i < continuous.size(); i++) {
            var s = continuous.get(i);
            var z = discrete.get(i);
            if (s.real() == 0 && s.imaginary() == 0) {
                // lim (1 - exp(s * period)) / (-s) as s approaches zero.
                sum += Math.log(period);
            } else {
                if (z.real() == 1 && z.imaginary() == 0)
                    throw new ArithmeticException("A non-origin root mapped to z = 1, preventing DC normalization");
                sum += logMagnitude(1 - z.real(), z.imaginary()) - logMagnitude(s.real(), s.imaginary());
            }
        }
        return sum;
    }

    private static double logMagnitude(double real, double imaginary) {
        double larger = Math.max(Math.abs(real), Math.abs(imaginary));
        double ratio = Math.min(Math.abs(real), Math.abs(imaginary)) / larger;
        return Math.log(larger) + .5 * Math.log1p(ratio * ratio);
    }

    private static Factors factor(double[] numerator, double[] denominator) {
        int firstNumerator = firstNonzero(numerator);
        int firstDenominator = firstNonzero(denominator);
        if (firstDenominator == denominator.length) throw new IllegalArgumentException("Transfer denominator is zero");
        var poles = PolynomialRoots.solve(denominator, firstDenominator);
        if (firstNumerator == numerator.length) return new Factors(List.of(), poles, 0);
        double gain = numerator[firstNumerator] / denominator[firstDenominator];
        if (!Double.isFinite(gain) || gain == 0) throw new ArithmeticException("Transfer gain is outside the FLOAT64 range");
        return new Factors(PolynomialRoots.solve(numerator, firstNumerator), poles, gain);
    }

    static int firstNonzero(double[] coefficients) {
        if (coefficients.length == 0) throw new IllegalArgumentException("Coefficient vectors must be nonempty");
        int first = coefficients.length;
        for (int i = 0; i < coefficients.length; i++) {
            if (!Double.isFinite(coefficients[i])) throw new IllegalArgumentException("Coefficients must be finite");
            if (first == coefficients.length && coefficients[i] != 0) first = i;
        }
        return first;
    }

    private static void requireReal(List<Root> zeros, List<Root> poles, double gain) {
        if (!Double.isFinite(gain)) throw new IllegalArgumentException("Transfer gain must be finite");
        realGroups(zeros);
        realGroups(poles);
    }

    static List<List<Root>> realGroups(List<Root> roots) {
        var groups = new ArrayList<List<Root>>();
        var paired = new boolean[roots.size()];
        for (int i = 0; i < roots.size(); i++) {
            if (paired[i]) continue;
            var root = roots.get(i);
            if (root.imaginary() == 0) {
                groups.add(List.of(root));
                continue;
            }
            int j = i + 1;
            for (; j < roots.size(); j++) {
                var other = roots.get(j);
                if (!paired[j] && other.real() == root.real() && other.imaginary() == -root.imaginary()) break;
            }
            if (j == roots.size()) throw new IllegalArgumentException("Nonreal roots must occur in complex conjugate pairs");
            paired[j] = true;
            groups.add(List.of(root, roots.get(j)));
        }
        return groups;
    }

    static double[] quadratic(Root root) {
        return new double[]{1, -2 * root.real(), Math.fma(root.real(), root.real(), root.imaginary() * root.imaginary())};
    }

    static double[] coefficients(List<Root> roots, double gain) {
        if (gain == 0) return new double[]{0};
        var coefficients = new double[]{gain};
        for (var group : realGroups(roots)) {
            var root = group.getFirst();
            var factor = group.size() == 1 ? new double[]{1, -root.real()} : quadratic(root);
            var product = new double[coefficients.length + factor.length - 1];
            for (int i = 0; i < coefficients.length; i++) {
                for (int j = 0; j < factor.length; j++)
                    product[i + j] = Math.fma(coefficients[i], factor[j], product[i + j]);
            }
            coefficients = product;
        }
        for (double coefficient : coefficients) {
            if (!Double.isFinite(coefficient)) throw new ArithmeticException("Transfer coefficients are outside the FLOAT64 range");
        }
        return coefficients;
    }

    static Tensor tensor(double[] coefficients) {
        return tensor(coefficients, DataType.FLOAT64);
    }

    static Tensor tensor(double[] coefficients, DataType outputType) {
        if (outputType != DataType.FLOAT32 && outputType != DataType.FLOAT64)
            throw new IllegalArgumentException("Filter coefficients require FLOAT32 or FLOAT64 output.");
        var values = new Tensor[coefficients.length];
        for (int i = 0; i < values.length; i++) {
            double value = coefficients[i];
            values[i] = Tensor.scalar(outputType == DataType.FLOAT32
                    ? ScalarValue.float32((float) value) : ScalarValue.float64(value));
        }
        return Tensor.stack(0, values);
    }
}
