package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.stream.IntStream;

/** Parks–McClellan equiripple FIR design. */
public final class Equiripple {
    private Equiripple() {}

    public enum Type { BAND_PASS, DIFFERENTIATOR, HILBERT }

    /** Designs a weighted minimax FIR over the specified closed frequency bands in hertz. */
    public static Tensor design(int taps, double[] bandsHz, double[] desired, double[] weights,
                                double sampleRate, Type type) {
        if (taps < 2 || weights.length == 0 || bandsHz.length != 2 * weights.length || desired.length != weights.length
                || !(sampleRate > 0) || !Double.isFinite(sampleRate))
            throw new IllegalArgumentException("Expected at least two taps, band edge pairs, per-band gains, and a positive sample rate");
        boolean odd = taps % 2 == 1;
        boolean symmetric = type == Type.BAND_PASS;
        int coefficients = symmetric && odd ? taps / 2 + 1 : taps / 2;
        double step = Math.PI / (32. * coefficients);
        var points = new ArrayList<Point>();
        double previous = -1;
        for (int band = 0; band < weights.length; band++) {
            double lo = 2 * Math.PI * (bandsHz[2 * band] / sampleRate);
            double hi = 2 * Math.PI * (bandsHz[2 * band + 1] / sampleRate);
            if (!(lo >= 0 && lo > previous && hi > lo && hi <= Math.PI) || !Double.isFinite(desired[band])
                    || !(weights[band] > 0) || !Double.isFinite(weights[band]))
                throw new IllegalArgumentException("Expected separated positive-width bands within DC and Nyquist with finite gains and positive weights");
            previous = hi;
            if (!symmetric) lo = Math.max(lo, step);
            if (symmetric != odd) hi = Math.min(hi, Math.PI - step);
            if (hi < lo) throw new IllegalArgumentException("Band lies outside the design grid");
            int count = Math.max(1, (int) Math.ceil((hi - lo) / step));
            for (int i = 0; i <= count; i++) {
                if (hi == lo && i > 0) break;
                double omega = lo + (hi - lo) * i / count;
                double factor = symmetric ? odd ? 1 : Math.cos(omega / 2) : Math.sin(odd ? omega : omega / 2);
                double target = desired[band];
                double weight = weights[band];
                if (type == Type.DIFFERENTIATOR) {
                    if (target != 0) weight /= omega / (2 * Math.PI);
                    target *= omega / (2 * Math.PI);
                }
                points.add(new Point(omega, target / factor, weight * factor, band));
            }
        }
        if (points.size() < coefficients + 1) throw new IllegalArgumentException("Frequency grid has too few design points");
        if (Arrays.stream(desired).allMatch(gain -> gain == 0)) return Zpk.tensor(new double[taps]);
        var grid = points.toArray(Point[]::new);
        var extremal = IntStream.rangeClosed(0, coefficients).map(i -> (int) ((long) i * (grid.length - 1) / coefficients)).toArray();
        var error = new double[grid.length];
        for (int iteration = 0; iteration < 50; iteration++) {
            var polynomial = fit(grid, extremal);
            for (int i = 0; i < grid.length; i++) {
                var point = grid[i];
                error[i] = point.weight() * (series(polynomial, point.frequency()) - point.target());
            }
            int[] next = extrema(grid, error, extremal.length);
            if (Arrays.equals(extremal, next) || Arrays.stream(error).map(Math::abs).max().orElse(0) < 1e-13)
                return Zpk.tensor(impulse(polynomial, taps, symmetric));
            if (next.length != extremal.length) break;
            extremal = next;
        }
        throw new ArithmeticException("Remez exchange failed to converge on the design grid");
    }

    private record Point(double frequency, double target, double weight, int band) {}

    private static double[] fit(Point[] grid, int[] indices) {
        int n = indices.length;
        var matrix = new double[n][n + 1];
        for (int i = 0; i < n; i++) {
            var p = grid[indices[i]];
            for (int j = 0; j < n - 1; j++) matrix[i][j] = Math.cos(p.frequency() * j);
            matrix[i][n - 1] = (i % 2 == 0 ? 1 : -1) / p.weight();
            matrix[i][n] = p.target();
        }
        // shortcut: the exchange uses a binary64 cosine solve; a barycentric form is better for large orders.
        for (int col = 0; col < n; col++) {
            int pivot = col;
            for (int i = col + 1; i < n; i++)
                if (Math.abs(matrix[i][col]) > Math.abs(matrix[pivot][col])) pivot = i;
            var row = matrix[pivot];
            matrix[pivot] = matrix[col];
            matrix[col] = row;
            if (row[col] == 0) throw new ArithmeticException("Singular Remez exchange");
            for (int i = col + 1; i < n; i++) {
                double ratio = matrix[i][col] / row[col];
                for (int j = col + 1; j <= n; j++) matrix[i][j] -= ratio * row[j];
            }
        }
        var result = new double[n];
        for (int i = n - 1; i >= 0; i--) {
            double value = matrix[i][n];
            for (int j = i + 1; j < n; j++) value -= matrix[i][j] * result[j];
            result[i] = value / matrix[i][i];
        }
        return Arrays.copyOf(result, n - 1);
    }

    private static double series(double[] polynomial, double frequency) {
        double value = polynomial[0];
        for (int i = 1; i < polynomial.length; i++) value = Math.fma(polynomial[i], Math.cos(frequency * i), value);
        return value;
    }

    private static int[] extrema(Point[] grid, double[] error, int length) {
        var active = new ArrayList<Integer>();
        for (int i = 0; i < error.length; i++) {
            double magnitude = Math.abs(error[i]);
            boolean positive = error[i] > 0;
            if (magnitude == 0 || !Double.isFinite(magnitude)) continue;
            double sign = positive ? 1 : -1;
            if (i > 0 && grid[i - 1].band() == grid[i].band() && sign * error[i - 1] >= magnitude) continue;
            if (i + 1 < error.length && grid[i + 1].band() == grid[i].band() && sign * error[i + 1] > magnitude) continue;
            if (active.isEmpty() || (error[active.getLast()] > 0) != positive) active.add(i);
            else if (magnitude > Math.abs(error[active.getLast()])) active.set(active.size() - 1, i);
        }
        while (active.size() > length) {
            if (active.size() == length + 1) {
                active.remove(Math.abs(error[active.getFirst()]) <= Math.abs(error[active.getLast()]) ? 0 : active.size() - 1);
                break;
            }
            int weakest = 0;
            for (int i = 1; i < active.size(); i++)
                if (Math.abs(error[active.get(i)]) < Math.abs(error[active.get(weakest)])) weakest = i;
            int last = active.size() - 1;
            if (weakest == 0 || weakest == last) active.remove(weakest);
            else {
                int first = Math.abs(error[active.get(weakest - 1)]) <= Math.abs(error[active.get(weakest + 1)])
                        ? weakest - 1 : weakest;
                active.subList(first, first + 2).clear();
            }
        }
        return active.stream().mapToInt(Integer::intValue).toArray();
    }

    private static double[] impulse(double[] polynomial, int taps, boolean symmetric) {
        var result = new double[taps];
        boolean odd = taps % 2 == 1;
        for (int i = 0; i < polynomial.length; i++) {
            double value = polynomial[i];
            if (symmetric && odd) addHarmonic(result, 2 * i, value, true);
            else {
                int shift = !symmetric && odd ? 2 : 1;
                addHarmonic(result, shift + 2 * i, value / 2, symmetric);
                addHarmonic(result, shift - 2 * i, value / 2, symmetric);
            }
        }
        return result;
    }

    private static void addHarmonic(double[] impulse, int twiceDistance, double value, boolean symmetric) {
        int distance = Math.abs(twiceDistance);
        if (distance == 0) {
            if (symmetric) impulse[impulse.length / 2] += value;
            return;
        }
        int left = (impulse.length - 1 - distance) / 2;
        double coefficient = twiceDistance < 0 && !symmetric ? -value / 2 : value / 2;
        impulse[left] += coefficient;
        impulse[impulse.length - 1 - left] += symmetric ? coefficient : -coefficient;
    }
}
