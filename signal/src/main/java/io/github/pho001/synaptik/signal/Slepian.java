package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;

import java.util.ArrayList;
import java.util.Arrays;

final class Slepian {
    private Slepian() {}

    static Windows.Dpss dpss(int length, double timeBandwidth, int count, boolean periodic) {
        if (length < 1 || !(timeBandwidth > 0 && timeBandwidth < length * .5)
                || count < 1 || count > length) throw new IllegalArgumentException("Invalid DPSS length, bandwidth or taper count");
        int n = periodic ? Math.addExact(length, 1) : length;
        double bandwidth = timeBandwidth / n;
        if (length == 1)
            return new Windows.Dpss(Zpk.tensor(new double[]{1}).reshape(1, 1), Zpk.tensor(new double[]{2 * bandwidth}));
        double cosine = Math.cos(2 * Math.PI * bandwidth);
        var diagonal = new double[n];
        var off = new double[n - 1];
        for (int i = 0; i < n; i++) {
            double coordinate = (n - 1) * .5 - i;
            diagonal[i] = coordinate * coordinate * cosine;
            if (i < n - 1) off[i] = .5 * (i + 1) * (n - i - 1);
        }
        double lower = Double.POSITIVE_INFINITY, upper = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < n; i++) {
            double radius = (i == 0 ? 0 : off[i - 1]) + (i == n - 1 ? 0 : off[i]);
            lower = Math.min(lower, diagonal[i] - radius);
            upper = Math.max(upper, diagonal[i] + radius);
        }
        double precision = Math.ulp(Math.max(Math.abs(lower), Math.abs(upper)));
        var vectors = new double[count][];
        var tapers = new ArrayList<Tensor>();
        var ratios = new double[count];
        for (int k = 0; k < count; k++) {
            double lo = lower, hi = upper;
            for (int iteration = 0; iteration < 80 && hi - lo > precision; iteration++) {
                double mid = lo + (hi - lo) * .5;
                if (below(diagonal, off, mid, precision) <= n - 1 - k) lo = mid;
                else hi = mid;
            }
            double eigenvalue = lo + (hi - lo) * .5;
            var vector = new double[n];
            for (int i = 0; i < n; i++) vector[i] = Math.sin(Math.PI * (i + .5) * (k + 1) / n);
            for (int iteration = 0; iteration < 8; iteration++) {
                vector = shiftedSolve(diagonal, off, eigenvalue + 8 * precision, vector, precision);
                for (int j = 0; j < k; j++) {
                    double projection = dot(vector, vectors[j]);
                    for (int i = 0; i < n; i++) vector[i] -= projection * vectors[j][i];
                }
                double norm = Math.sqrt(dot(vector, vector));
                if (!(norm > 0) || !Double.isFinite(norm)) throw new ArithmeticException("Unable to resolve a DPSS taper");
                for (int i = 0; i < n; i++) vector[i] /= norm;
            }
            // The tridiagonal matrix commutes with reversal, so the tapers alternate in parity.
            int parity = k % 2 == 0 ? 1 : -1;
            for (int i = 0; i < n / 2; i++) {
                double value = .5 * (vector[i] + parity * vector[n - 1 - i]);
                vector[i] = value;
                vector[n - 1 - i] = parity * value;
            }
            if (n % 2 != 0 && parity < 0) vector[n / 2] = 0;
            double error = 0;
            for (int i = 0; i < n; i++) {
                double residual = (diagonal[i] - eigenvalue) * vector[i]
                        + (i == 0 ? 0 : off[i - 1] * vector[i - 1])
                        + (i == n - 1 ? 0 : off[i] * vector[i + 1]);
                error = Math.hypot(error, residual);
            }
            double norm = Math.sqrt(dot(vector, vector));
            if (!(norm > .5) || error > 4096 * precision)
                throw new ArithmeticException("DPSS eigenvector did not converge");
            double direction = 0;
            if (parity > 0) for (double value : vector) direction += value;
            else for (double value : vector) {
                if (Math.abs(value) > 1e-12) {
                    direction = value;
                    break;
                }
            }
            for (int i = 0; i < n; i++) vector[i] /= Math.copySign(norm, direction);
            vectors[k] = vector;
            var taper = vector;
            if (periodic) {
                taper = Arrays.copyOf(vector, length);
                double taperNorm = Math.sqrt(dot(taper, taper));
                for (int i = 0; i < length; i++) taper[i] /= taperNorm;
            }
            double ratio = 2 * bandwidth;
            for (int lag = 1; lag < length; lag++) {
                double correlation = 0;
                for (int i = 0; i < length - lag; i++) correlation += taper[i] * taper[i + lag];
                ratio += 2 * correlation * Math.sin(2 * Math.PI * bandwidth * lag) / (Math.PI * lag);
            }
            ratios[k] = Math.max(0, Math.min(1, ratio));
            tapers.add(Zpk.tensor(taper));
        }
        return new Windows.Dpss(Tensor.stack(0, tapers.toArray(Tensor[]::new)), Zpk.tensor(ratios));
    }

    private static int below(double[] diagonal, double[] off, double point, double precision) {
        double value = diagonal[0] - point;
        int count = value < 0 ? 1 : 0;
        for (int i = 1; i < diagonal.length; i++) {
            value = diagonal[i] - point - off[i - 1] * off[i - 1] / stabilized(value, precision);
            if (value < 0) count++;
        }
        return count;
    }
    private static double[] shiftedSolve(double[] diagonal, double[] off, double shift, double[] rhs, double precision) {
        int n = diagonal.length;
        var values = rhs.clone();
        var pivots = new double[n];
        pivots[0] = stabilized(diagonal[0] - shift, precision);
        for (int i = 1; i < n; i++) {
            double ratio = off[i - 1] / pivots[i - 1];
            pivots[i] = stabilized(diagonal[i] - shift - off[i - 1] * ratio, precision);
            values[i] -= ratio * values[i - 1];
        }
        values[n - 1] /= pivots[n - 1];
        for (int i = n - 2; i >= 0; i--) values[i] = (values[i] - off[i] * values[i + 1]) / pivots[i];
        return values;
    }
    private static double stabilized(double value, double precision) { return Math.copySign(Math.max(Math.abs(value), precision), value); }
    private static double dot(double[] a, double[] b) {
        double result = 0;
        for (int i = 0; i < a.length; i++) result = Math.fma(a[i], b[i], result);
        return result;
    }
}
