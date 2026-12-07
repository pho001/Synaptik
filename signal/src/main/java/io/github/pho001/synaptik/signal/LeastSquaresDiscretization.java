package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.SignalPhase;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.List;

import static io.github.pho001.synaptik.signal.SignalShapes.integer;

final class LeastSquaresDiscretization {
    private LeastSquaresDiscretization() {}

    static TransferFunction.Discrete fit(TransferFunction.Continuous target, Tensor denominator, int order, double period) {
        double nyquist = .5 / period;
        if (!Double.isFinite(Math.PI / period)) throw new ArithmeticException("Angular Nyquist frequency is outside the FLOAT64 range");
        long samples = Math.max(257, 4L * (order + 1) + 1);
        var index = indices(samples).cast(DataType.FLOAT64);
        var frequency = index.mul(nyquist / (samples - 1));
        var reference = target.frequencyResponse(frequency);
        var inverseDenominator = new TransferFunction.Discrete(Zpk.tensor(new double[]{1}), denominator, period)
                .frequencyResponse(frequency);

        // Column k is z^(order-k) / A(z). Stack real and imaginary parts to fit real coefficients.
        var power = indices(order + 1L).cast(DataType.FLOAT64).neg().add(order);
        var turns = index.mul(.5 / (samples - 1)).expandDims(1).mul(power);
        var phase = SignalPhase.ofTurns(turns.sub(turns.floor()));
        var real = inverseDenominator.real().expandDims(1);
        var imaginary = inverseDenominator.imaginary().expandDims(1);
        var matrix = Tensor.concat(0,
                phase.cosine().mul(real).sub(phase.sine().mul(imaginary)),
                phase.cosine().mul(imaginary).add(phase.sine().mul(real)));
        var rhs = Tensor.concat(0, reference.real(), reference.imaginary());
        var numerator = solve(matrix, rhs, order + 1L, 2 * samples);
        return new TransferFunction.Discrete(numerator, denominator, period);
    }

    private static Tensor solve(Tensor matrix, Tensor rhs, long columns, long rows) {
        var augmented = Tensor.concat(1, matrix, rhs.expandDims(1));
        var rowIndices = indices(rows);
        var zero = scalar(0);
        var invalid = scalar(Double.NaN);
        var tolerance = matrix.abs().max().mul(rows * Math.ulp(1.0));
        // Householder QR avoids squaring the condition number with normal equations.
        for (long column = 0; column < columns; column++) {
            var current = augmented.select(1, column);
            var tail = Tensor.where(rowIndices.greaterOrEqual(integer(column)), current, zero);
            var scale = tail.abs().max();
            var scaled = tail.div(Tensor.where(scale.greaterThan(zero), scale, invalid));
            var unit = scaled.div(scaled.mul(scaled).sum().sqrt());
            var sign = Tensor.where(current.select(0, column).lessThan(zero), scalar(-1), scalar(1));
            var reflector = unit.add(Tensor.where(rowIndices.equalTo(integer(column)), sign, zero));
            var projection = reflector.matmul(augmented).mul(2).div(reflector.mul(reflector).sum());
            augmented = augmented.sub(reflector.expandDims(1).mul(projection));
        }

        var columnIndices = indices(columns);
        var solution = Tensor.full(Shape.of(columns), ScalarValue.float64(0));
        for (long row = columns - 1; row >= 0; row--) {
            var equation = augmented.select(0, row);
            var diagonal = equation.select(0, row);
            var known = equation.sliceAxis(0, 0, columns).mul(solution).sum();
            var pivot = Tensor.where(diagonal.abs().greaterThan(tolerance), diagonal, invalid);
            var value = equation.select(0, columns).sub(known).div(pivot);
            solution = Tensor.where(columnIndices.equalTo(integer(row)), value, solution);
        }
        return solution;
    }

    /** Minimum-norm solution for a small, possibly rank-deficient system with multiple right sides. */
    static Tensor minimumNorm(Tensor matrix, Tensor rhs) {
        var shape = matrix.descriptor().shape();
        long rows = shape.dimension(0).staticSize().orElseThrow();
        long columns = shape.dimension(1).staticSize().orElseThrow();
        var columnIndices = indices(columns);
        var initial = List.of(matrix, Lti.identity(columns), integer(0), integer(1), integer(0));
        // One-sided Jacobi rotations avoid squaring the condition number in MᵀM.
        var rotated = Lti.iterate(initial, List.of(columnIndices),
                args -> args.get(4).lessThan(integer(32)), args -> {
                    var zero = scalar(0);
                    var one = scalar(1);
                    var work = args.get(0);
                    var vectors = args.get(1);
                    var p = args.get(2);
                    var q = args.get(3);
                    var a = work.gather(p, 1);
                    var b = work.gather(q, 1);
                    var alpha = a.mul(a).sum();
                    var beta = b.mul(b).sum();
                    var gamma = a.mul(b).sum();
                    var active = gamma.abs().greaterThan(alpha.sqrt().mul(beta.sqrt()).mul(2 * Math.ulp(1.0)))
                            .logicalAnd(alpha.greaterThan(zero)).logicalAnd(beta.greaterThan(zero));
                    var delta = beta.sub(alpha).mul(.5);
                    var scale = delta.abs().maximum(gamma.abs());
                    var denom = Tensor.where(scale.equalTo(zero), one, scale);
                    var d = delta.div(denom);
                    var g = gamma.div(denom);
                    var norm = d.mul(d).add(g.mul(g)).sqrt().add(d.abs());
                    var signed = Tensor.where(d.lessThan(zero), g.neg(), g);
                    var tangent = Tensor.where(active, signed.div(Tensor.where(active, norm, one)), zero);
                    var cosine = one.add(tangent.mul(tangent)).rsqrt();
                    var sine = cosine.mul(tangent);
                    var pMask = args.get(5).equalTo(p);
                    var qMask = args.get(5).equalTo(q);
                    var end = q.equalTo(integer(columns - 1));
                    var last = end.logicalAnd(p.equalTo(integer(columns - 2)));
                    var nextP = Tensor.where(last, integer(0), Tensor.where(end, p.add(integer(1)), p));
                    var nextQ = Tensor.where(end, nextP.add(integer(1)), q.add(integer(1)));
                    return List.of(rotateColumns(work, a, b, pMask, qMask, cosine, sine),
                            rotateColumns(vectors, vectors.gather(p, 1), vectors.gather(q, 1), pMask, qMask, cosine, sine),
                            nextP, nextQ, args.get(4).add(last.cast(DataType.INT64)));
                });
        var zero = scalar(0);
        var one = scalar(1);
        var work = rotated.get(0);
        var squares = work.mul(work).sum(0);
        double rcond = Math.ulp(1.0) * Math.max(rows, columns);
        var keep = squares.greaterThan(squares.max().mul(rcond * rcond));
        var inverse = Tensor.where(keep, one.div(Tensor.where(keep, squares, one)), zero);
        return rotated.get(1).matmul(work.transpose().matmul(rhs).mul(inverse.expandDims(1)));
    }

    private static Tensor rotateColumns(Tensor matrix, Tensor a, Tensor b, Tensor p, Tensor q,
                                        Tensor cosine, Tensor sine) {
        return Tensor.where(p, a.mul(cosine).sub(b.mul(sine)).expandDims(1),
                Tensor.where(q, a.mul(sine).add(b.mul(cosine)).expandDims(1), matrix));
    }

    private static Tensor indices(long size) { return Tensor.iota(Shape.of(size), 0, DataType.INT64); }
    private static Tensor scalar(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
}
