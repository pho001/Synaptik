package io.github.pho001.synaptik.signal;

final class PositiveDefinite {
    private PositiveDefinite() {}

    static double[] solve(double[][] matrix, double[] rhs) {
        int n = rhs.length;
        var result = rhs.clone();
        var lower = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j <= i; j++) {
                double value = matrix[i][j];
                for (int k = 0; k < j; k++) value = Math.fma(-lower[i][k], lower[j][k], value);
                if (i == j) {
                    if (!(value > 0) || !Double.isFinite(value)) throw new ArithmeticException("Singular least-squares design");
                    lower[i][i] = Math.sqrt(value);
                } else lower[i][j] = value / lower[j][j];
            }
            for (int j = 0; j < i; j++) result[i] = Math.fma(-lower[i][j], result[j], result[i]);
            result[i] /= lower[i][i];
        }
        for (int i = n - 1; i >= 0; i--) {
            for (int j = i + 1; j < n; j++) result[i] = Math.fma(-lower[j][i], result[j], result[i]);
            result[i] /= lower[i][i];
        }
        return result;
    }
}
