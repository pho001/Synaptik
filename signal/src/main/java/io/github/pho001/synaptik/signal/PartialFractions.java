package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.signal.Zpk.Root;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.List;

/** Partial-fraction representations of real rational filters. */
public final class PartialFractions {
    private PartialFractions() {}

    public enum Representative { MEAN, MINIMUM, MAXIMUM }

    public record Cluster(Root root, int multiplicity) {}

    /** Repeated poles are represented by residues in increasing denominator power. */
    public record Expansion(List<Root> residues, List<Root> poles, double[] direct) {
        public Expansion {
            residues = List.copyOf(residues);
            poles = List.copyOf(poles);
            direct = direct.clone();
            if (residues.size() != poles.size()) throw new IllegalArgumentException("Expected one pole for every residue");
        }
        @Override public double[] direct() { return direct.clone(); }
    }

    private static final Comparator<Root> ORDER = Comparator.comparingDouble(Root::real).thenComparingDouble(Root::imaginary);
    private static final Root ZERO = new Root(0, 0);
    private static final Root ONE = new Root(1, 0);

    /** Groups roots within an absolute distance from the first root of each cluster. */
    public static List<Cluster> uniqueRoots(List<Root> roots, double tolerance, Representative representative) {
        if (!(tolerance >= 0) || !Double.isFinite(tolerance)) throw new IllegalArgumentException("Invalid root tolerance");
        var groups = new ArrayList<Cluster>();
        var visited = new boolean[roots.size()];
        for (int i = 0; i < roots.size(); i++) {
            if (visited[i]) continue;
            var anchor = roots.get(i);
            var choice = anchor;
            int count = 0;
            double real = 0, imaginary = 0;
            for (int j = i; j < roots.size(); j++) {
                var next = roots.get(j);
                if (visited[j] || magnitude(subtract(anchor, next)) > tolerance) continue;
                visited[j] = true;
                count++;
                real += (next.real() - real) / count;
                imaginary += (next.imaginary() - imaginary) / count;
                int order = ORDER.compare(next, choice);
                if (representative == Representative.MINIMUM && order < 0 || representative == Representative.MAXIMUM && order > 0)
                    choice = next;
            }
            groups.add(new Cluster(representative == Representative.MEAN ? new Root(real, imaginary) : choice, count));
        }
        return List.copyOf(groups);
    }

    /** Decomposes a rational function with coefficients in descending powers of s. */
    public static Expansion continuous(double[] numerator, double[] denominator, double tolerance) {
        return expand(normalized(numerator, denominator), tolerance, false);
    }

    /** Decomposes a filter with coefficients in increasing powers of the unit delay z⁻¹. */
    public static Expansion discrete(double[] numerator, double[] denominator, double tolerance) {
        var fraction = normalized(reverse(numerator), reverse(denominator));
        if (fraction[1][fraction[1].length - 1] == 0) throw new IllegalArgumentException("Leading delay denominator must be nonzero");
        return expand(fraction, tolerance, true);
    }

    /** Reconstructs a continuous-time transfer function from its partial fractions. */
    public static TransferFunction.Continuous inverseContinuous(Expansion expansion) {
        var coefficients = inverse(expansion, false);
        return new TransferFunction.Continuous(Zpk.tensor(coefficients[0]), Zpk.tensor(coefficients[1]));
    }

    /** Reconstructs a discrete-time transfer function in descending powers of z, aligning degrees. */
    public static TransferFunction.Discrete inverseDiscrete(Expansion expansion, double samplePeriod) {
        var coefficients = inverse(expansion, true);
        int length = Math.max(coefficients[0].length, coefficients[1].length);
        return new TransferFunction.Discrete(Zpk.tensor(Arrays.copyOf(coefficients[0], length)),
                Zpk.tensor(Arrays.copyOf(coefficients[1], length)), samplePeriod);
    }

    /** Trims leading zeros and makes the analog denominator monic. */
    public static TransferFunction.Continuous normalize(double[] numerator, double[] denominator) {
        var coefficients = normalized(numerator, denominator);
        return new TransferFunction.Continuous(Zpk.tensor(coefficients[0]), Zpk.tensor(coefficients[1]));
    }

    private static double[][] normalized(double[] numerator, double[] denominator) {
        int first = Zpk.firstNonzero(denominator);
        if (first == denominator.length) throw new IllegalArgumentException("Expected a nonzero denominator");
        var a = Arrays.copyOfRange(denominator, first, denominator.length);
        var b = Arrays.copyOfRange(numerator, Math.min(numerator.length - 1, Zpk.firstNonzero(numerator)), numerator.length);
        double scale = a[0];
        for (int i = 0; i < a.length; i++) a[i] /= scale;
        for (int i = 0; i < b.length; i++) b[i] /= scale;
        return new double[][]{b, a};
    }

    private static Expansion expand(double[][] coefficients, double tolerance, boolean delay) {
        var a = coefficients[1];
        var remainder = coefficients[0].clone();
        var direct = new double[Math.max(0, remainder.length - a.length + 1)];
        for (int i = 0; i < direct.length; i++) {
            direct[i] = remainder[i];
            for (int j = 0; j < a.length; j++) remainder[i + j] -= direct[i] * a[j];
        }
        remainder = Arrays.copyOfRange(remainder, direct.length, remainder.length);
        var poles = new ArrayList<Root>();
        var residues = new ArrayList<Root>();
        var roots = PolynomialRoots.solve(a, 0);
        var values = delay ? roots.stream().map(root -> divide(ONE, root)).toList() : roots;
        var clusters = new ArrayList<>(uniqueRoots(values, tolerance, Representative.MEAN));
        clusters.sort(Comparator.comparingDouble(group -> magnitude(group.root())));
        for (var group : clusters) {
            Root pole = delay ? divide(ONE, group.root()) : group.root();
            int count = group.multiplicity();
            var denominator = new Root[count];
            Arrays.fill(denominator, ZERO);
            denominator[0] = ONE;
            for (var other : clusters) {
                if (other == group) continue;
                Root difference = subtract(pole, delay ? divide(ONE, other.root()) : other.root());
                for (int k = 0; k < other.multiplicity(); k++) {
                    for (int j = count - 1; j > 0; j--)
                        denominator[j] = add(times(denominator[j], difference), denominator[j - 1]);
                    denominator[0] = times(denominator[0], difference);
                }
            }
            var series = new Root[count];
            Arrays.fill(series, ZERO);
            for (double value : remainder) {
                for (int j = count - 1; j > 0; j--) series[j] = add(times(series[j], pole), series[j - 1]);
                series[0] = add(times(series[0], pole), new Root(value, 0));
            }
            for (int i = 0; i < count; i++) {
                for (int j = 0; j < i; j++) series[i] = subtract(series[i], times(series[j], denominator[i - j]));
                series[i] = divide(series[i], denominator[0]);
            }
            Root scale = ONE;
            Root step = new Root(-group.root().real(), -group.root().imaginary());
            for (int i = 1; i <= count; i++) {
                if (delay) scale = times(scale, step);
                residues.add(times(series[count - i], scale));
                poles.add(group.root());
            }
        }
        return new Expansion(residues, poles, delay ? reverse(direct) : direct);
    }

    private static double[][] inverse(Expansion expansion, boolean delay) {
        var poles = expansion.poles();
        var factors = new Root[poles.size()][];
        var a = new Root[]{ONE};
        for (int i = 0; i < poles.size(); i++) {
            var p = poles.get(i);
            var neg = new Root(-p.real(), -p.imaginary());
            factors[i] = delay ? new Root[]{ONE, neg} : new Root[]{neg, ONE};
            a = multiply(a, factors[i]);
        }
        var direct = expansion.direct();
        if (!delay) direct = reverse(direct);
        var b = new Root[a.length + Math.max(0, direct.length - 1)];
        Arrays.fill(b, ZERO);
        if (direct.length != 0) {
            var polynomial = Arrays.stream(direct).mapToObj(value -> new Root(value, 0)).toArray(Root[]::new);
            b = multiply(a, polynomial);
        }
        int first = 0;
        for (int i = 0; i < poles.size(); i++) {
            if (i == 0 || !poles.get(i).equals(poles.get(i - 1))) first = i;
            var term = new Root[]{expansion.residues().get(i)};
            for (int j = 0; j < factors.length; j++)
                if (j < first || j > i) term = multiply(term, factors[j]);
            for (int j = 0; j < term.length; j++) b[j] = add(b[j], term[j]);
        }
        var numerator = real(b);
        var denominator = real(a);
        if (delay) return new double[][]{numerator, denominator};
        numerator = reverse(numerator);
        int start = Math.min(numerator.length - 1, Zpk.firstNonzero(numerator));
        return new double[][]{Arrays.copyOfRange(numerator, start, numerator.length), reverse(denominator)};
    }

    private static Root[] multiply(Root[] a, Root[] b) {
        var result = new Root[a.length + b.length - 1];
        Arrays.fill(result, ZERO);
        for (int i = 0; i < a.length; i++)
            for (int j = 0; j < b.length; j++) result[i + j] = add(result[i + j], times(a[i], b[j]));
        return result;
    }

    private static double[] real(Root[] coefficients) {
        double scale = Arrays.stream(coefficients).mapToDouble(PartialFractions::magnitude).max().orElse(0);
        var result = new double[coefficients.length];
        for (int i = 0; i < result.length; i++) {
            if (Math.abs(coefficients[i].imaginary()) > 1e-10 * scale)
                throw new IllegalArgumentException("Partial fractions must describe a real rational function");
            result[i] = coefficients[i].real();
        }
        return result;
    }

    private static double[] reverse(double[] input) {
        var result = new double[input.length];
        for (int i = 0; i < result.length; i++) result[i] = input[result.length - i - 1];
        return result;
    }

    private static Root add(Root a, Root b) { return new Root(a.real() + b.real(), a.imaginary() + b.imaginary()); }
    private static Root subtract(Root a, Root b) { return new Root(a.real() - b.real(), a.imaginary() - b.imaginary()); }
    private static Root times(Root a, Root b) {
        return new Root(a.real() * b.real() - a.imaginary() * b.imaginary(), a.real() * b.imaginary() + a.imaginary() * b.real());
    }
    private static double magnitude(Root a) { return Math.hypot(a.real(), a.imaginary()); }
    private static Root divide(Root a, Root b) {
        double m = magnitude(b);
        return times(new Root(a.real() / m, a.imaginary() / m), new Root(b.real() / m, -b.imaginary() / m));
    }
}
