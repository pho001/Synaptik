package io.github.pho001.synaptik.tensor.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;

/** Sin and cos of bounded phases in turns, without requiring a double-precision libm. */
public final class SignalPhase {
    private static final double[] SIN = {-1. / 6, 1. / 120, -1. / 5040, 1. / 362880,
            -1. / 39916800, 1. / 6227020800., -1. / 1307674368000., 1. / 355687428096000.};
    private static final double[] COS = {-1. / 2, 1. / 24, -1. / 720, 1. / 40320,
            -1. / 3628800, 1. / 479001600, -1. / 87178291200., 1. / 20922789888000.};

    private SignalPhase() {}

    public record Pair(Tensor cosine, Tensor sine) {}

    public static Pair ofTurns(Tensor turns) {
        var quarters = turns.mul(4.0);
        var nearest = quarters.add(.5).floor();
        // Reduce to +/- pi/4 first. Integer quarter turns have an exactly zero residual.
        var angle = quarters.sub(nearest).mul(Math.PI / 2);
        var square = angle.mul(angle);
        var sine = polynomial(square, true, TENSOR).mul(angle);
        var cosine = polynomial(square, false, TENSOR);
        var quadrant = nearest.sub(nearest.mul(.25).floor().mul(4.0));
        var q0 = quadrant.equalTo(number(0));
        var q2 = quadrant.equalTo(number(2));
        var even = q0.logicalOr(q2);
        var real = Tensor.where(even, cosine, sine);
        var imaginary = Tensor.where(even, sine, cosine);
        return new Pair(Tensor.where(q2.logicalOr(quadrant.equalTo(number(1))), real.neg(), real),
                Tensor.where(quadrant.greaterOrEqual(number(2)), imaginary.neg(), imaginary));
    }

    public interface Horner<V> {
        V constant(double value);
        V multiplyAdd(V value, V x, double coefficient);
    }

    // The first omitted terms on the reduced interval are below binary64 rounding error.
    public static <V> V polynomial(V square, boolean sine, Horner<V> math) {
        var coefficients = sine ? SIN : COS;
        var result = math.constant(coefficients[coefficients.length - 1]);
        for (int i = coefficients.length - 2; i >= 0; --i)
            result = math.multiplyAdd(result, square, coefficients[i]);
        return math.multiplyAdd(result, square, 1);
    }

    private static final Horner<Tensor> TENSOR = new Horner<>() {
        @Override public Tensor constant(double value) { return number(value); }
        @Override public Tensor multiplyAdd(Tensor value, Tensor x, double coefficient) {
            return value.mul(x).add(coefficient);
        }
    };

    private static Tensor number(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
}
