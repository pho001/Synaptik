package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.signal.Zpk.Root;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;

final class PolynomialRoots {
    private static final double EPSILON = Math.ulp(1.0);

    private PolynomialRoots() {}

    static List<Root> solve(double[] coefficients, int first) {
        int last = coefficients.length - 1;
        var result = new ArrayList<Root>();
        while (last > first && coefficients[last] == 0) {
            result.add(new Root(0, 0));
            last--;
        }
        int degree = last - first;
        if (degree == 0) return result;

        int leadingExponent = exponent(coefficients[first]);
        int scale = Integer.MIN_VALUE;
        for (int i = 1; i <= degree; i++) {
            double coefficient = coefficients[first + i];
            if (coefficient != 0) {
                int upper = exponent(coefficient) - leadingExponent + 1;
                scale = Math.max(scale, -Math.floorDiv(-upper, i));
            }
        }
        // Change variables by a power of two to bound the monic coefficients before root finding.
        double leading = Math.scalb(coefficients[first], -leadingExponent);
        var normalized = new double[degree + 1];
        normalized[0] = 1;
        for (int i = 1; i <= degree; i++) {
            double coefficient = coefficients[first + i];
            if (coefficient == 0) continue;
            int exponent = exponent(coefficient);
            long shift = exponent - leadingExponent - (long) i * scale;
            normalized[i] = Math.scalb(Math.scalb(coefficient, -exponent) / leading, (int) Math.max(-1075L, shift));
            if (normalized[i] == 0) throw new ArithmeticException("Polynomial coefficient range is too wide to factor");
        }

        var roots = new ArrayList<Root>();
        var active = normalized;
        // shortcut: binary64 deflation loses precision for tight root clusters; use higher precision if those roots must be resolved.
        while (active.length > 3) {
            var root = laguerre(active);
            if (Math.abs(root.imaginary()) <= 32 * EPSILON * Math.abs(root.real())) {
                roots.add(new Root(root.real(), 0));
                active = divide(active, new double[]{1, -root.real()});
            } else {
                addPair(roots, root.real(), Math.abs(root.imaginary()));
                active = divide(active, Zpk.quadratic(new Root(root.real(), root.imaginary())));
            }
        }
        if (active.length == 2) roots.add(new Root(-active[1], 0));
        if (active.length == 3) quadratic(active[1], active[2], roots);

        var rebuilt = Zpk.coefficients(roots, 1);
        for (int i = 0; i < normalized.length; i++) {
            if (Math.abs(normalized[i] - rebuilt[i]) > 1e-10)
                throw new ArithmeticException("Root factorization lost coefficient accuracy");
        }
        for (var root : roots) result.add(new Root(rescale(root.real(), scale), rescale(root.imaginary(), scale)));
        result.sort(Comparator.comparingDouble(Root::real).thenComparingDouble(Root::imaginary));
        return result;
    }

    private static int exponent(double value) {
        int exponent = Math.getExponent(value);
        if (exponent != Double.MIN_EXPONENT - 1) return exponent;
        return Math.getExponent(Math.scalb(value, 52)) - 52;
    }

    private static double rescale(double value, int scale) {
        double restored = Math.scalb(value, scale);
        if (!Double.isFinite(restored) || (value != 0 && restored == 0))
            throw new ArithmeticException("Polynomial root is outside the FLOAT64 range");
        return restored;
    }

    private static void quadratic(double b, double c, List<Root> roots) {
        double half = b / 2;
        double discriminant = Math.fma(half, half, -c);
        if (discriminant < 0) {
            addPair(roots, -half, Math.sqrt(-discriminant));
        } else {
            double root = -half - Math.copySign(Math.sqrt(discriminant), half);
            roots.add(new Root(root, 0));
            roots.add(new Root(root == 0 ? 0 : c / root, 0));
        }
    }

    private static void addPair(List<Root> roots, double real, double imaginary) {
        roots.add(new Root(real, imaginary));
        roots.add(new Root(real, -imaginary));
    }

    private static double[] divide(double[] coefficients, double[] factor) {
        var quotient = new double[coefficients.length - factor.length + 1];
        for (int i = 0; i < quotient.length; i++) {
            double value = coefficients[i];
            for (int j = 1; j < factor.length && j <= i; j++) value = Math.fma(-factor[j], quotient[i - j], value);
            quotient[i] = value;
        }
        return quotient;
    }

    private static Complex laguerre(double[] coefficients) {
        int n = coefficients.length - 1;
        for (int attempt = 0; attempt < 9; attempt++) {
            double angle = (attempt - 1) * (Math.PI / 4) + Math.PI / 16;
            var x = attempt == 0 ? new Complex(0, 0) : new Complex(Math.cos(angle), Math.sin(angle));
            for (int iteration = 0; iteration < 80; iteration++) {
                var p = new Complex(coefficients[0], 0);
                var derivative = new Complex(0, 0);
                var halfSecond = derivative;
                double radius = x.abs();
                double magnitude = Math.abs(coefficients[0]);
                for (int i = 1; i <= n; i++) {
                    halfSecond = halfSecond.times(x).add(derivative);
                    derivative = derivative.times(x).add(p);
                    p = p.times(x).add(new Complex(coefficients[i], 0));
                    magnitude = Math.fma(magnitude, radius, Math.abs(coefficients[i]));
                }
                if (!Double.isFinite(magnitude)) break;
                if (p.abs() <= 8 * EPSILON * magnitude) return x;
                // This form of the Laguerre step avoids dividing the derivatives by p near a root.
                var radical = derivative.times(derivative).scale(n - 1)
                        .sub(p.times(halfSecond).scale(2.0 * n)).scale(n - 1).sqrt();
                var plus = derivative.add(radical);
                var minus = derivative.sub(radical);
                var denominator = plus.abs() >= minus.abs() ? plus : minus;
                var next = x.sub(p.scale(n).divide(denominator));
                if (!Double.isFinite(next.real()) || !Double.isFinite(next.imaginary()) || next.equals(x)) break;
                x = next;
            }
        }
        throw new ArithmeticException("Polynomial root search did not converge");
    }

    private record Complex(double real, double imaginary) {
        double abs() { return Math.hypot(real, imaginary); }
        Complex add(Complex value) { return new Complex(real + value.real, imaginary + value.imaginary); }
        Complex sub(Complex value) { return new Complex(real - value.real, imaginary - value.imaginary); }
        Complex scale(double value) { return new Complex(real * value, imaginary * value); }
        Complex times(Complex value) {
            return new Complex(Math.fma(real, value.real, -imaginary * value.imaginary),
                    Math.fma(real, value.imaginary, imaginary * value.real));
        }
        Complex divide(Complex value) {
            double scale = Math.max(Math.abs(value.real), Math.abs(value.imaginary));
            double r = value.real / scale;
            double i = value.imaginary / scale;
            double a = real / scale;
            double b = imaginary / scale;
            double power = r * r + i * i;
            return new Complex((a * r + b * i) / power, (b * r - a * i) / power);
        }
        Complex sqrt() {
            double size = Math.sqrt(abs() / 2 + Math.abs(real) / 2);
            if (size == 0) return new Complex(0, 0);
            double small = imaginary / (2 * size);
            if (real >= 0) return new Complex(size, small);
            return new Complex(Math.abs(small), Math.copySign(size, imaginary));
        }
    }
}
