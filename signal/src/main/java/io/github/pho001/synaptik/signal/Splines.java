package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ScanOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import static io.github.pho001.synaptik.signal.SignalShapes.integer;

/** Uniform-grid B-splines and penalized least-squares smoothers. */
public final class Splines {
    private Splines() {}

    public enum Degree { QUADRATIC, CUBIC }

    /** Gaussian approximation of a cardinal B-spline basis function. */
    public static Tensor gaussianBasis(Tensor coordinates, int order) {
        if (order < 0 || !coordinates.descriptor().dataType().isFloating())
            throw new IllegalArgumentException("Expected a nonnegative order and floating point coordinates");
        double variance = (order + 1.) / 12;
        return coordinates.mul(coordinates).div(-2 * variance).exp().div(Math.sqrt(2 * Math.PI * variance));
    }

    /** One-dimensional spline coefficients with mirror boundary conditions. */
    public static Tensor coefficients(Tensor samples, Degree degree, double smoothing) {
        long[] shape = Convolution.dimensions(samples);
        if (shape.length != 1) throw new IllegalArgumentException("Expected a vector");
        return coefficientColumns(samples.expandDims(1), Math.toIntExact(shape[0]), degree, smoothing).squeeze(1);
    }

    /** Separable spline coefficients for a two-dimensional array. */
    public static Tensor coefficients2d(Tensor samples, Degree degree, double smoothing) {
        long[] shape = Convolution.dimensions(samples);
        if (shape.length != 2) throw new IllegalArgumentException("Expected a rank-two array");
        var vertical = coefficientColumns(samples, Math.toIntExact(shape[0]), degree, smoothing);
        return coefficientColumns(vertical.transpose(), Math.toIntExact(shape[1]), degree, smoothing).transpose();
    }

    /** Cubic spline smoothing of a two-dimensional array at its original sample coordinates. */
    public static Tensor filter2d(Tensor samples, double smoothing) {
        var coefficients = coefficients2d(samples, Degree.CUBIC, smoothing);
        var type = samples.descriptor().dataType();
        var kernel = Zpk.tensor(new double[]{1. / 6, 2. / 3, 1. / 6}).cast(type);
        return Convolution.separableFir2d(coefficients, kernel, kernel);
    }

    /** Evaluates uniform-grid spline coefficients at floating coordinates using mirrored extrapolation.
     * The result has the coefficient dtype. */
    public static Tensor evaluate(Tensor coefficients, Tensor coordinates, Degree degree, double spacing, double origin) {
        long[] shape = Convolution.dimensions(coefficients);
        if (shape.length != 1 || !Double.isFinite(spacing) || spacing == 0 || !Double.isFinite(origin)
                || !coordinates.descriptor().dataType().isFloating())
            throw new IllegalArgumentException("Expected a coefficient vector, floating point coordinates and a finite nonzero spacing");
        long length = shape[0];
        var values = coefficients.cast(DataType.FLOAT64);
        var x = coordinates.cast(DataType.FLOAT64).sub(origin).div(spacing);
        double period = 2. * (length - 1);
        if (length == 1) return x.mul(0).add(values.select(0, 0)).cast(coefficients.descriptor().dataType());
        x = x.sub(x.div(period).floor().mul(period));
        x = x.minimum(f64(period).sub(x));
        boolean cubic = degree == Degree.CUBIC;
        var base = x.add(cubic ? -1 : -.5).floor().cast(DataType.INT64);
        var result = x.mul(0);
        for (int i = 0; i < (cubic ? 4 : 3); i++) {
            var knot = base.add(integer(i));
            var distance = x.sub(knot.cast(DataType.FLOAT64)).abs();
            Tensor weight;
            if (cubic) {
                var middle = distance.mul(distance).mul(distance.mul(.5).sub(1)).add(2. / 3);
                var edge = f64(2).sub(distance).maximum(f64(0));
                weight = Tensor.where(distance.lessThan(f64(1)), middle, edge.mul(edge).mul(edge).div(6));
            } else {
                var edge = f64(1.5).sub(distance).maximum(f64(0));
                weight = Tensor.where(distance.lessThan(f64(.5)), f64(.75).sub(distance.mul(distance)), edge.mul(edge).mul(.5));
            }
            result = result.add(values.gather(knot.maximum(integer(0)).minimum(integer(length - 1)), 0).mul(weight));
        }
        return result.cast(coefficients.descriptor().dataType());
    }

    /** Weighted Whittaker–Henderson smoothing with an explicit penalty and finite difference order. */
    public static Tensor whittakerHenderson(Tensor samples, double smoothing, int order, double... weights) {
        if (!(smoothing >= 0)) throw new IllegalArgumentException("Expected a nonnegative penalty.");
        var weight = smoothingWeights(samples, order, weights);
        if (smoothing == 0) return samples;
        if (smoothing == Double.POSITIVE_INFINITY) {
            double max = Arrays.stream(weight).max().orElseThrow();
            if (max == 0) throw new IllegalArgumentException("Expected at least one positive weight.");
            for (int i = 0; i < weight.length; i++) weight[i] /= max;
            var w = Zpk.tensor(weight);
            var measured = Tensor.where(w.greaterThan(f64(0)), samples.cast(DataType.FLOAT64), f64(0));
            return polynomialFit(measured, w, weight, order).signal().cast(samples.descriptor().dataType());
        }
        var band = penaltyBand(weight.length, differenceStencil(order));
        for (int i = 0; i < band.length; i++) {
            for (int j = 0; j < band[i].length; j++) band[i][j] *= smoothing;
            band[i][0] += weight[i];
        }
        var rhs = samples.cast(DataType.FLOAT64);
        var w = bandVector(weight);
        rhs = Tensor.where(w.greaterThan(f64(0)), rhs.mul(w), f64(0));
        return solveBand(band, rhs.expandDims(1)).squeeze(1).cast(samples.descriptor().dataType());
    }

    /** Fitted samples and the data-selected penalty. */
    public record WhittakerResult(Tensor signal, Tensor penalty) {}

    /**
     * Selects the Whittaker–Henderson penalty by restricted maximum likelihood (REML).
     * Zero weights mark missing observations. Positive-weight observations must be finite.
     * Also evaluates the polynomial limit at infinite penalty to avoid ill-conditioned band solves.
     */
    public static WhittakerResult whittakerHendersonAuto(Tensor samples, int order, double... weights) {
        var weight = smoothingWeights(samples, order, weights);
        int observations = 0;
        double weightScale = 0;
        for (double value : weight) {
            if (value > 0) observations++;
            weightScale = Math.max(weightScale, value);
        }
        if (observations <= order) throw new IllegalArgumentException("REML needs more positive-weight observations than the difference order");
        for (int i = 0; i < weight.length; i++) weight[i] /= weightScale;
        var w = Zpk.tensor(weight);
        var valid = w.greaterThan(f64(0));
        var measured = Tensor.where(valid, samples.cast(DataType.FLOAT64), f64(0));
        var scale = measured.abs().max().maximum(f64(Double.MIN_NORMAL));
        var scaled = measured.div(scale);
        var mean = scaled.mul(w).sum().div(w.sum());
        var y = Tensor.where(valid, scaled.sub(mean), f64(0));
        var difference = differenceStencil(order);
        var coefficients = penaltyBand(weight.length, difference);

        double maxDiagonal = 0;
        for (var row : coefficients) maxDiagonal = Math.max(maxDiagonal, row[0]);
        if (!Double.isFinite(maxDiagonal)) throw new IllegalArgumentException("Difference penalty exceeds FLOAT64 range");
        var band = Zpk.tensor(Arrays.stream(coefficients).flatMapToDouble(Arrays::stream).toArray())
                .reshape(weight.length, difference.length);
        // shortcut: the search stops before the banded solve loses precision near the polynomial limit.
        double lower = -24 - Math.log(maxDiagonal), upper = Math.log(1e11 / maxDiagonal);
        double step = (upper - lower) / 48;
        var grid = Tensor.iota(Shape.of(49), 0, DataType.INT64).cast(DataType.FLOAT64).mul(step).add(lower);
        var best = grid.gather(reml(y, w, observations, difference, band, grid).argMin(0), 0);
        var lo = best.sub(step).maximum(f64(lower));
        var hi = best.add(step).minimum(f64(upper));
        var logPenalty = refinePenalty(y, w, observations, difference, band, lo, hi);
        var fitted = fitPenalty(y, w, band, logPenalty.exp().expandDims(0), order);
        var polynomial = polynomialFit(y, w, weight, order);
        var error = y.sub(polynomial.signal());
        var residual = error.mul(error).mul(w).sum().maximum(f64(Double.MIN_NORMAL));
        var limit = residual.log().mul(observations - order)
                .add(logDifferenceDeterminant(weight.length, order) + polynomial.logWeightDeterminant());
        var finite = reml(y, w, observations, difference, band, logPenalty.expandDims(0)).squeeze(0);
        // Compare with the infinite-penalty model when the finite minimum reaches the numerical limit.
        var useLimit = logPenalty.greaterThan(f64(upper - 2 * step)).logicalAnd(limit.lessOrEqual(finite.add(1e-5)));
        var result = Tensor.where(useLimit, polynomial.signal(), fitted.values().squeeze(1))
                .add(mean).mul(scale).cast(samples.descriptor().dataType());
        var penalty = Tensor.where(useLimit, f64(Double.POSITIVE_INFINITY), logPenalty.exp().mul(weightScale));
        return new WhittakerResult(result, Tensor.where(measured.isFinite().all().logicalAnd(result.isFinite().all()),
                penalty, f64(Double.NaN)));
    }

    private record PolynomialFit(Tensor signal, double logWeightDeterminant) {}

    private static PolynomialFit polynomialFit(Tensor samples, Tensor weights, double[] weight, int order) {
        var baseline = new double[weight.length];
        Arrays.fill(baseline, 1);
        var orthogonal = orthogonalPolynomials(weight, order);
        var reference = orthogonalPolynomials(baseline, order);
        var predictions = samples.mul(0);
        for (var values : orthogonal.basis()) {
            var basis = Zpk.tensor(values);
            predictions = predictions.add(basis.mul(samples.mul(basis).mul(weights).sum()));
        }
        return new PolynomialFit(predictions, orthogonal.logDeterminant() - reference.logDeterminant());
    }

    private record PolynomialBasis(double[][] basis, double logDeterminant) {}

    private static PolynomialBasis orthogonalPolynomials(double[] weights, int order) {
        var basis = new double[order][weights.length];
        var coordinate = new double[weights.length];
        var monomial = new double[weights.length];
        Arrays.fill(monomial, 1);
        for (int i = 0; i < coordinate.length; i++) coordinate[i] = 2.0 * i / (coordinate.length - 1) - 1;
        double logDet = 0;
        for (int i = 0; i < order; i++) {
            var vector = monomial.clone();
            for (int repeat = 0; repeat < 2; repeat++) {
                for (int j = 0; j < i; j++) {
                    double dot = weightedDot(weights, vector, basis[j]);
                    for (int k = 0; k < vector.length; k++) vector[k] = Math.fma(-dot, basis[j][k], vector[k]);
                }
            }
            double square = weightedDot(weights, vector, vector);
            if (!(square > 0) || !Double.isFinite(square))
                throw new IllegalArgumentException("Positive weights do not span the polynomial limit.");
            logDet += Math.log(square);
            double norm = Math.sqrt(square);
            for (int k = 0; k < vector.length; k++) {
                basis[i][k] = vector[k] / norm;
                monomial[k] *= coordinate[k];
            }
        }
        return new PolynomialBasis(basis, logDet);
    }

    private static double weightedDot(double[] weights, double[] left, double[] right) {
        double dot = 0;
        for (int i = 0; i < weights.length; i++) dot = Math.fma(weights[i] * left[i], right[i], dot);
        return dot;
    }

    private static double logDifferenceDeterminant(int n, int order) {
        double result = 0;
        for (int i = 1; i <= order; i++) {
            result += logBinomial((long) n + i - 1, 2 * i - 1);
            if (i < order) result -= logBinomial(2L * i, i);
        }
        return result;
    }

    private static double logBinomial(long n, int k) {
        double sum = 0;
        for (int i = 1; i <= k; i++) sum += Math.log((n - i + 1) / (double) i);
        return sum;
    }

    private static double[] smoothingWeights(Tensor samples, int order, double[] weights) {
        long[] shape = Convolution.dimensions(samples);
        if (shape.length != 1 || order < 1 || order >= shape[0] || weights.length != 0 && weights.length != shape[0])
            throw new IllegalArgumentException("Expected a vector, an in-range difference order, and matching weights");
        int n = Math.toIntExact(shape[0]);
        var weight = new double[n];
        for (int i = 0; i < n; i++) {
            weight[i] = weights.length == 0 ? 1 : weights[i];
            if (!(weight[i] >= 0) || !Double.isFinite(weight[i])) throw new IllegalArgumentException("Weights must be finite and nonnegative");
        }
        return weight;
    }

    private static double[] differenceStencil(int order) {
        var difference = new double[order + 1];
        difference[0] = 1;
        for (int j = 1; j <= order; j++) difference[j] = -difference[j - 1] * (order - j + 1) / j;
        return difference;
    }

    private static double[][] penaltyBand(int length, double[] difference) {
        var band = new double[length][difference.length];
        for (int i = 0; i <= length - difference.length; i++) addSquare(band, i, difference, 1);
        return band;
    }

    private static Tensor refinePenalty(Tensor y, Tensor w, int observations, double[] difference,
                                        Tensor band, Tensor lo, Tensor hi) {
        var lower = Tensor.input(lo.descriptor());
        var upper = Tensor.input(hi.descriptor());
        var iteration = Tensor.input(DataType.INT64, Shape.scalar());
        var samples = Tensor.input(y.descriptor());
        var weight = Tensor.input(w.descriptor());
        var coefficient = Tensor.input(band.descriptor());
        var signature = List.of(lower, upper, iteration, samples, weight, coefficient);
        var condSignature = signature.stream().map(tensor -> Tensor.input(tensor.descriptor())).toList();
        var stop = FunctionBody.recomputing(condSignature, List.of(condSignature.get(2).lessThan(integer(24))));
        var interval = upper.sub(lower).mul((3 - Math.sqrt(5)) / 2);
        var a = lower.add(interval);
        var b = upper.sub(interval);
        var scores = reml(samples, weight, observations, difference, coefficient, Tensor.stack(0, a, b));
        var keepLeft = scores.select(0, 0).lessOrEqual(scores.select(0, 1));
        var step = FunctionBody.recomputing(signature, List.of(Tensor.where(keepLeft, lower, a),
                Tensor.where(keepLeft, b, upper), iteration.add(integer(1))));
        var intervalEnds = While.apply(List.of(lo, hi, integer(0)), List.of(y, w, band), stop, step);
        return intervalEnds.get(0).add(intervalEnds.get(1)).mul(.5);
    }

    private static Tensor reml(Tensor y, Tensor weight, int observations, double[] stencil,
                               Tensor band, Tensor logPenalty) {
        var penalty = logPenalty.exp();
        var fit = fitPenalty(y, weight, band, penalty, stencil.length - 1);
        var error = fit.values().sub(y.expandDims(1));
        var residual = error.mul(error).mul(weight.expandDims(1)).sum(0);
        long length = y.descriptor().shape().dimension(0).staticSize().orElseThrow();
        long dof = length - stencil.length + 1;
        var differences = fit.values().sliceAxis(0, 0, dof);
        for (int i = 1; i < stencil.length; i++)
            differences = differences.add(fit.values().sliceAxis(0, i, dof + i).mul(stencil[i]));
        var energy = residual.div(penalty).add(differences.mul(differences).sum(0));
        // Missing samples contribute to the penalty matrix, but only measured samples count toward residual degrees of freedom.
        var score = energy.maximum(f64(Double.MIN_NORMAL)).log().mul(observations - stencil.length + 1)
                .add(fit.logDeterminant()).sub(logPenalty.mul(length - observations));
        return Tensor.where(score.isFinite(), score, f64(Double.POSITIVE_INFINITY));
    }

    private record PenaltyFit(Tensor values, Tensor logDeterminant) {}

    private static PenaltyFit fitPenalty(Tensor y, Tensor weight, Tensor band, Tensor penalty, int width) {
        long candidates = penalty.descriptor().shape().dimension(0).staticSize().orElseThrow();
        var factorShape = Shape.of(width, width + 1, candidates);
        var historyShape = Shape.of(width, candidates);
        var history = Tensor.full(historyShape, ScalarValue.float64(0));
        var identityRows = Tensor.iota(factorShape, 1, DataType.INT64).equalTo(integer(0)).cast(DataType.FLOAT64);
        var factors = Tensor.input(DataType.FLOAT64, factorShape);
        var solved = Tensor.input(DataType.FLOAT64, historyShape);
        var coefficients = Tensor.input(DataType.FLOAT64, Shape.of(width + 1));
        var w = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var rhs = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var lambda = Tensor.input(penalty.descriptor());
        var row = new Tensor[width + 1];
        var value = rhs;
        for (int d = width; d > 0; d--) {
            var previous = factors.select(0, width - d);
            var entry = lambda.mul(coefficients.select(0, d));
            for (int k = d + 1; k <= width; k++) entry = entry.sub(row[k].mul(previous.select(0, k - d)));
            row[d] = entry.div(previous.select(0, 0));
            value = value.sub(row[d].mul(solved.select(0, width - d)));
        }
        var diagonal = lambda.mul(coefficients.select(0, 0)).add(w);
        for (int d = 1; d <= width; d++) diagonal = diagonal.sub(row[d].mul(row[d]));
        row[0] = diagonal.sqrt();
        var next = value.div(row[0]);
        var rowTensor = Tensor.stack(0, row);
        var forward = new ScanBody(List.of(factors, solved), List.of(coefficients, w, rhs), List.of(lambda),
                List.of(appendHistory(factors, rowTensor, width), appendHistory(solved, next, width)), List.of(rowTensor, next));
        var factored = ScanOps.apply(List.of(identityRows, history), List.of(band, weight, y.mul(weight)), List.of(penalty), forward, false);

        var futureFactors = Tensor.input(DataType.FLOAT64, factorShape);
        var futureValues = Tensor.input(DataType.FLOAT64, historyShape);
        var factorRow = Tensor.input(DataType.FLOAT64, Shape.of(width + 1, candidates));
        var forwardValue = Tensor.input(penalty.descriptor());
        var solution = forwardValue;
        for (int d = 1; d <= width; d++) {
            var entry = futureFactors.select(0, width - d).select(0, d);
            solution = solution.sub(entry.mul(futureValues.select(0, width - d)));
        }
        solution = solution.div(factorRow.select(0, 0));
        var backward = new ScanBody(List.of(futureFactors, futureValues), List.of(factorRow, forwardValue), List.of(),
                List.of(appendHistory(futureFactors, factorRow, width), appendHistory(futureValues, solution, width)),
                List.of(solution));
        var fit = ScanOps.apply(List.of(identityRows, history), factored.outputs(), List.of(), backward, true).outputs().getFirst();
        var logDet = factored.outputs().getFirst().select(1, 0).log().sum(0).mul(2);
        return new PenaltyFit(fit, logDet);
    }

    private static Tensor appendHistory(Tensor history, Tensor row, int width) {
        var next = row.expandDims(0);
        return width == 1 ? next : Tensor.concat(0, history.sliceAxis(0, 1, width), next);
    }

    private static Tensor coefficientColumns(Tensor samples, int length, Degree degree, double smoothing) {
        if (!(smoothing >= 0) || !Double.isFinite(smoothing) || degree == Degree.QUADRATIC && smoothing != 0)
            throw new IllegalArgumentException("Expected a finite nonnegative penalty, or zero for quadratic splines");
        var type = samples.descriptor().dataType();
        double edge = degree == Degree.CUBIC ? 1. / 6 : 1. / 8;
        double center = 1 - 2 * edge;
        int width = smoothing == 0 ? 1 : 2;
        var band = new double[length][width + 1];
        var work = samples.cast(DataType.FLOAT64);
        if (length == 1) return samples;
        var before = Tensor.concat(0, work.sliceAxis(0, 0, 1), work.sliceAxis(0, 0, length - 1));
        var after = Tensor.concat(0, work.sliceAxis(0, 1, length), work.sliceAxis(0, length - 1, length));
        for (int i = 0; i < length; i++) {
            int lo = Math.max(0, i - 1), hi = Math.min(length - 1, i + 1);
            var basis = i == 0 ? new double[]{center + edge, edge}
                    : i == length - 1 ? new double[]{edge, center + edge} : new double[]{edge, center, edge};
            if (smoothing == 0) {
                band[i][0] = basis[i - lo];
                if (i > 0) band[i][1] = edge;
            } else {
                addSquare(band, lo, basis, 1);
                var difference = new double[hi - lo + 1];
                difference[i - lo] = -(hi - lo);
                if (i > lo) difference[0] = 1;
                if (i < hi) difference[difference.length - 1] = 1;
                addSquare(band, lo, difference, smoothing);
            }
        }
        var rhs = smoothing == 0 ? work : work.mul(center).add(before.add(after).mul(edge));
        return solveBand(band, rhs).cast(type);
    }

    private static void addSquare(double[][] band, int row, double[] vector, double weight) {
        for (int i = 0; i < vector.length; i++)
            for (int j = 0; j <= i; j++) band[row + i][i - j] += weight * vector[i] * vector[j];
    }

    private static Tensor solveBand(double[][] band, Tensor rhs) {
        int width = band[0].length - 1;
        for (int i = 0; i < band.length; i++) {
            for (int j = Math.max(0, i - width); j <= i; j++) {
                double value = band[i][i - j];
                for (int k = Math.max(0, i - width); k < j; k++) value -= band[i][i - k] * band[j][j - k];
                if (i == j && (!(value > 0) || !Double.isFinite(value)))
                    throw new IllegalArgumentException("Spline or smoothing system is singular");
                band[i][i - j] = i == j ? Math.sqrt(value) : value / band[j][0];
            }
        }
        // The transpose uses the same diagonals, shifted to their destination rows.
        var lower = new Tensor[width + 1];
        var upper = new Tensor[width + 1];
        for (int d = 0; d <= width; d++) {
            double[] diagonal = new double[band.length];
            for (int i = d; i < band.length; i++) diagonal[i] = band[i][d];
            lower[d] = bandVector(diagonal);
            upper[d] = d == 0 ? lower[d] : SignalShapes.padAxis(lower[d].sliceAxis(0, d, band.length), 0, 0, d);
        }

        long columns = rhs.descriptor().shape().dimension(1).staticSize().orElseThrow();
        var initial = Tensor.full(Shape.of(width, columns), ScalarValue.float64(0));
        var history = Tensor.input(initial.descriptor());
        var row = Tensor.input(DataType.FLOAT64, Shape.of(width + 1));
        var rhsRow = Tensor.input(DataType.FLOAT64, Shape.of(columns));
        var next = rhsRow;
        for (int d = 1; d <= width; d++) next = next.sub(history.select(0, width - d).mul(row.select(0, d)));
        next = next.div(row.select(0, 0));
        var step = new ScanBody(List.of(history), List.of(row, rhsRow), List.of(),
                List.of(appendHistory(history, next, width)), List.of(next));
        var forward = ScanOps.apply(List.of(initial), List.of(Tensor.stack(1, lower), rhs), List.of(), step, false);
        return ScanOps.apply(List.of(initial), List.of(Tensor.stack(1, upper), forward.outputs().getFirst()),
                List.of(), step, true).outputs().getFirst();
    }

    // Uniform weights and the interiors of factored diagonals often repeat for thousands of samples.
    private static Tensor bandVector(double[] values) {
        var runs = new ArrayList<Tensor>();
        for (int start = 0; start < values.length;) {
            int end = start + 1;
            while (end < values.length && Double.compare(values[end], values[start]) == 0) end++;
            runs.add(Tensor.full(Shape.of(end - start), ScalarValue.float64(values[start])));
            start = end;
        }
        return runs.size() == 1 ? runs.getFirst() : Tensor.concat(0, runs.toArray(Tensor[]::new));
    }

    private static Tensor f64(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
}
