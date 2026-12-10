package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Conv1dAttrs;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;

import static io.github.pho001.synaptik.signal.SignalShapes.moveAxis;

import java.util.ArrayList;
import java.util.Arrays;

/** Local polynomial smoothing and differentiation with interpolated ends. */
public final class SavitzkyGolay {
    private SavitzkyGolay() {}

    /** Returns FLOAT64 coefficients in dot-product order, for evaluation at a position inside the window. */
    public static Tensor coefficients(int window, int order, int derivative, double spacing, double position) {
        return coefficients(window, order, derivative, spacing, position, DataType.FLOAT64);
    }

    /** Fits the polynomial in double precision and returns dot-product weights rounded to FLOAT32 or FLOAT64. */
    public static Tensor coefficients(int window, int order, int derivative, double spacing, double position, DataType outputType) {
        if (!(position >= 0 && position <= window - 1))
            throw new IllegalArgumentException("Expected a position inside the window");
        return new PolynomialFit(window, order, derivative, spacing).weights(position, outputType);
    }

    /** QR of the sampled polynomial basis, shared by every evaluation position in a window. */
    private static final class PolynomialFit {
        final int window;
        final int derivative;
        final double spacing;
        final double halfWidth;
        final double scale;
        final double[][] basis; // Orthonormal polynomials evaluated on the sample grid.
        final double[][] recurrence;

        PolynomialFit(int window, int order, int derivative, double spacing) {
            if (window < 1 || order < 0 || order >= window || derivative < 0 || !(spacing > 0) || !Double.isFinite(spacing))
                throw new IllegalArgumentException("Invalid Savitzky–Golay window, derivative, or spacing");
            this.window = window;
            this.derivative = derivative;
            this.spacing = spacing;
            halfWidth = (window - 1) / 2.0;
            scale = Math.max(1, halfWidth);
            int columns = derivative > order ? 0 : order + 1;
            basis = new double[columns][window];
            recurrence = new double[columns][];
            if (columns == 0) return;
            Arrays.fill(basis[0], 1 / Math.sqrt(window));
            // Arnoldi QR builds q_k by orthogonalizing x * q_(k-1) on the sample grid.
            for (int k = 1; k < columns; k++) {
                double[] q = basis[k];
                recurrence[k] = new double[k + 1];
                for (int i = 0; i < window; i++) q[i] = ((i - halfWidth) / scale) * basis[k - 1][i];
                // A second pass preserves orthogonality when the order approaches the window size.
                for (int pass = 0; pass < 2; pass++) {
                    for (int j = 0; j < k; j++) {
                        double projection = dot(q, basis[j]);
                        recurrence[k][j] += projection;
                        for (int i = 0; i < window; i++) q[i] = Math.fma(-projection, basis[j][i], q[i]);
                    }
                }
                double norm = Math.sqrt(dot(q, q));
                recurrence[k][k] = norm;
                for (int i = 0; i < window; i++) q[i] /= norm;
            }
        }

        private static double dot(double[] a, double[] b) {
            double sum = 0;
            for (int i = 0; i < a.length; i++) sum = Math.fma(a[i], b[i], sum);
            return sum;
        }

        Tensor weights(double position, DataType outputType) {
            var weights = new double[window];
            if (basis.length == 0) return Zpk.tensor(weights, outputType);
            var values = new double[basis.length][derivative + 1];
            values[0][0] = basis[0][0];
            double x = (position - halfWidth) / scale;
            int sample = (int) position;
            boolean onGrid = sample == position;
            for (int k = 1; k < basis.length; k++) {
                if (onGrid) values[k][0] = basis[k][sample];
                // Differentiate the same recurrence using (x q)^(d) = x q^(d) + d x' q^(d-1).
                for (int d = onGrid ? 1 : 0; d <= Math.min(k, derivative); d++) {
                    double value = x * values[k - 1][d];
                    if (d > 0) value += (d / scale / spacing) * values[k - 1][d - 1];
                    for (int j = d; j < k; j++) value = Math.fma(-recurrence[k][j], values[j][d], value);
                    values[k][d] = value / recurrence[k][k];
                }
            }
            // The fitted coefficient of q_k is its dot product with the input samples.
            for (int k = derivative; k < basis.length; k++) {
                for (int i = 0; i < window; i++) weights[i] = Math.fma(values[k][derivative], basis[k][i], weights[i]);
            }
            return Zpk.tensor(weights, outputType);
        }
    }

    /** Applies a centered filter with polynomial interpolation at the ends. */
    public static Tensor filter(Tensor signal, int window, int order, int derivative, double spacing) {
        return filter(signal, -1, window, order, derivative, spacing, null, 0);
    }

    /** Filters along the given axis in the input dtype, including under autocast. A null boundary uses polynomial interpolation. */
    public static Tensor filter(Tensor signal, int axis, int window, int order, int derivative, double spacing,
                                SignalBoundary boundary, double constant) {
        var input = moveAxis(signal, axis, -1);
        var shape = Convolution.dimensions(input);
        long n = shape[shape.length - 1];
        if (boundary == null && window > n)
            throw new IllegalArgumentException("The interpolation window must fit inside the signal.");
        var type = input.descriptor().dataType();
        var fit = new PolynomialFit(window, order, derivative, spacing);
        var weights = fit.weights(fit.halfWidth, type);
        int half = window / 2;
        if (boundary != null) {
            var positions = Tensor.iota(Shape.of(n), 0, DataType.INT64).expandDims(1);
            var offsets = Tensor.iota(Shape.of(window), 0, DataType.INT64).sub(ScalarValue.int64((window - 1) / 2));
            var centered = boundary.gather(input, positions.add(offsets), n, constant).mul(weights).sum(-1);
            return moveAxis(centered, -1, axis);
        }
        if (window == 1) return signal.mul(weights.squeeze(0));

        var first = input.sliceAxis(-1, 0, window);
        var last = input.sliceAxis(-1, n - window, n);
        var left = new ArrayList<Tensor>();
        var right = new ArrayList<Tensor>();
        for (int i = 0; i < half; i++) {
            left.add(first.mul(fit.weights(i, type)).sum(-1));
            right.add(last.mul(fit.weights(window - half + i, type)).sum(-1));
        }
        var leftEdge = Tensor.stack(-1, left.toArray(Tensor[]::new));
        var rightEdge = Tensor.stack(-1, right.toArray(Tensor[]::new));
        long interiorLength = n - 2L * half;
        if (interiorLength == 0) return moveAxis(Tensor.concat(-1, leftEdge, rightEdge), -1, axis);

        var batches = input.reshape(-1, 1, n);
        // For even windows, the first interior output at index half is evaluated at half + 0.5.
        var aligned = window % 2 == 0 ? batches.sliceAxis(-1, 1, n) : batches;
        shape[shape.length - 1] = interiorLength;
        var interior = Autocast.disabled().call(() ->
                aligned.conv1d(weights.reshape(1, 1, window), Conv1dAttrs.defaults())).reshape(shape);
        return moveAxis(Tensor.concat(-1, leftEdge, interior, rightEdge), -1, axis);
    }
}
