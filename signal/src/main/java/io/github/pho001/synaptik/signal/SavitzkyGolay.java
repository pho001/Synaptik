package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;

import static io.github.pho001.synaptik.signal.SignalShapes.moveAxis;

import java.util.ArrayList;

/** Local polynomial smoothing and differentiation with interpolated ends. */
public final class SavitzkyGolay {
    private SavitzkyGolay() {}

    /** Returns coefficients in dot-product order, for evaluation at a position inside the window. */
    public static Tensor coefficients(int window, int order, int derivative, double spacing, double position) {
        if (window < 1 || order < 0 || order >= window || derivative < 0
                || !(spacing > 0) || !Double.isFinite(spacing) || !(position >= 0 && position <= window - 1))
            throw new IllegalArgumentException("Invalid Savitzky–Golay window, derivative, spacing or position");
        var weights = new double[window];
        if (derivative > order) return Zpk.tensor(weights);
        double scale = Math.max(1, window - 1);
        var normal = new double[order + 1][order + 1];
        var powers = new double[2 * order + 1];
        for (int i = 0; i < window; i++) {
            double coordinate = (i - position) / scale;
            powers[0] = 1;
            for (int j = 1; j < powers.length; j++) powers[j] = powers[j - 1] * coordinate;
            for (int j = 0; j <= order; j++) for (int k = 0; k <= j; k++) normal[j][k] += powers[j + k];
        }
        var rhs = new double[order + 1];
        rhs[derivative] = 1;
        for (int i = 1; i <= derivative; i++) rhs[derivative] *= i / (scale * spacing);
        var polynomial = PositiveDefinite.solve(normal, rhs);
        for (int i = 0; i < window; i++) {
            double coordinate = (i - position) / scale;
            for (int j = order; j >= 0; j--) weights[i] = Math.fma(weights[i], coordinate, polynomial[j]);
        }
        return Zpk.tensor(weights);
    }

    /** Applies a centered filter with polynomial interpolation at the ends. */
    public static Tensor filter(Tensor signal, int window, int order, int derivative, double spacing) {
        return filter(signal, -1, window, order, derivative, spacing, null, 0);
    }

    /** Filters along the given axis. A null boundary uses polynomial interpolation. */
    public static Tensor filter(Tensor signal, int axis, int window, int order, int derivative, double spacing,
                                SignalBoundary boundary, double constant) {
        var input = moveAxis(signal, axis, -1);
        var shape = Convolution.dimensions(input);
        long n = shape[shape.length - 1];
        if (boundary == null && window > n)
            throw new IllegalArgumentException("The interpolation window must fit inside the signal.");
        var type = input.descriptor().dataType();
        var weights = coefficients(window, order, derivative, spacing, (window - 1) / 2.0).cast(type);
        int half = window / 2;
        var positions = Tensor.iota(Shape.of(n), 0, DataType.INT64).expandDims(1);
        var offsets = Tensor.iota(Shape.of(window), 0, DataType.INT64).sub(ScalarValue.int64((window - 1) / 2));
        var samples = positions.add(offsets);
        var extension = boundary == null ? SignalBoundary.EDGE : boundary;
        var centered = extension.gather(input, samples, n, constant).mul(weights).sum(-1);
        if (boundary != null || half == 0) return moveAxis(centered, -1, axis);

        var first = input.sliceAxis(-1, 0, window);
        var last = input.sliceAxis(-1, n - window, n);
        var left = new ArrayList<Tensor>();
        var right = new ArrayList<Tensor>();
        for (int i = 0; i < half; i++) {
            left.add(first.mul(coefficients(window, order, derivative, spacing, i).cast(type)).sum(-1));
            right.add(last.mul(coefficients(window, order, derivative, spacing, window - half + i).cast(type)).sum(-1));
        }
        var result = Tensor.concat(-1, Tensor.stack(-1, left.toArray(Tensor[]::new)),
                centered.sliceAxis(-1, half, n - half), Tensor.stack(-1, right.toArray(Tensor[]::new)));
        return moveAxis(result, -1, axis);
    }
}
