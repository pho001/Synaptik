package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

/** Independent scalar reference formulas check zero and exceptional-value derivative policies. */
class ReductionNumericalTest {
    @Test
    void productsUseExcludedFactorProductsAcrossSingleAndMultipleZeros() {
        for (double[] values : samples()) {
            Tensor input = input(values.length);
            Tensor product = input.prod();
            assertValues(product, input, values, product(values, -1));
            double[] expected = new double[values.length];
            for (int index = 0; index < expected.length; index++) expected[index] = product(values, index);
            assertValues(product.backward().get(input), input, values, expected);
        }
        Tensor matrix = input(2, 3);
        double[] values = {0, 2, 3, 4, 5, 6};
        Tensor reduced = matrix.prod(new int[]{1, 0}, false);
        assertValues(reduced.backward().get(matrix), matrix, values, 720, 0, 0, 0, 0, 0);
        assertValues(matrix.prod(1).sum().backward().get(matrix), matrix, values, 6, 0, 0, 30, 24, 20);
    }

    @Test
    void everyCumulativeProductModeMatchesIndependentPrefixMembershipDerivatives() {
        for (boolean exclusive : new boolean[]{false, true}) {
            for (boolean reverse : new boolean[]{false, true}) {
                for (double[] values : samples()) {
                    Tensor input = input(values.length);
                    Tensor weights = input(values.length);
                    double[] coefficients = {2, -1, 3, 0.5};
                    Tensor scan = input.cumProd(0, exclusive, reverse);
                    Tensor gradient = scan.mul(weights).sum().backward().get(input);
                    double[] forward = new double[values.length];
                    double[] expected = new double[values.length];
                    for (int output = 0; output < values.length; output++) {
                        forward[output] = 1;
                        for (int factor = 0; factor < values.length; factor++) {
                            if (member(factor, output, exclusive, reverse)) forward[output] *= values[factor];
                        }
                        for (int differentiated = 0; differentiated < values.length; differentiated++) {
                            if (!member(differentiated, output, exclusive, reverse)) continue;
                            double derivative = coefficients[output];
                            for (int factor = 0; factor < values.length; factor++) {
                                if (factor != differentiated && member(factor, output, exclusive, reverse)) derivative *= values[factor];
                            }
                            expected[differentiated] += derivative;
                        }
                    }
                    Map<Tensor, double[]> bindings = Map.of(input, values, weights, coefficients);
                    assertArrayEquals(forward, TensorEvaluator.evaluate(scan, bindings), 1e-12);
                    assertArrayEquals(expected, TensorEvaluator.evaluate(gradient, bindings), 1e-12,
                            "exclusive=" + exclusive + ", reverse=" + reverse + ", values=" + java.util.Arrays.toString(values));
                }
            }
        }
    }

    @Test
    void extremaShareNumericTiesIncludingSignedZeroAndSelectZeroForNaN() {
        Tensor input = input(2, 4);
        double[] maximum = {2, 2, 1, -3, -0.0, 0.0, -0.0, 0.0};
        assertValues(input.max(1).sum().backward().get(input), input, maximum,
                0.5, 0.5, 0, 0, 0.25, 0.25, 0.25, 0.25);
        double[] minimum = {-3, -3, 1, 2, -0.0, 0.0, -0.0, 0.0};
        assertValues(input.min(1).sum().backward().get(input), input, minimum,
                0.5, 0.5, 0, 0, 0.25, 0.25, 0.25, 0.25);
        Tensor vector = input(4);
        double[] nan = {Double.NaN, 1, 2, Double.NaN};
        assertValues(vector.min().backward().get(vector), vector, nan, 0, 0, 0, 0);
        assertValues(vector.max().backward().get(vector), vector, nan, 0, 0, 0, 0);
    }

    @Test
    void correctedStatisticsUseOriginalDenominatorAndStandardDeviationGuards() {
        Tensor input = input(3);
        double[] values = {1, 2, 4};
        Tensor variance = input.variance(new int[]{0}, false, 1);
        Tensor deviation = input.standardDeviation(new int[]{0}, false, 1);
        double sigma = Math.sqrt(7.0 / 3);
        assertValues(variance, input, values, 7.0 / 3);
        assertValues(deviation, input, values, sigma);
        assertValues(variance.backward().get(input), input, values, -4.0 / 3, -1.0 / 3, 5.0 / 3);
        assertValues(deviation.backward().get(input), input, values,
                -4.0 / (6 * sigma), -1.0 / (6 * sigma), 5.0 / (6 * sigma));
        double[] constant = {2, 2, 2};
        assertValues(variance.backward().get(input), input, constant, 0, 0, 0);
        assertValues(deviation.backward().get(input), input, constant, 0, 0, 0);
        double[] nan = {1, Double.NaN, 4};
        assertValues(variance, input, nan, Double.NaN);
        assertValues(deviation, input, nan, Double.NaN);
        assertValues(variance.backward().get(input), input, nan, Double.NaN, Double.NaN, Double.NaN);
        assertValues(deviation.backward().get(input), input, nan, 0, 0, 0);
        assertValues(deviation.backward().get(input), input, new double[]{1, Double.POSITIVE_INFINITY, 4}, 0, 0, 0);
        assertThrows(IllegalArgumentException.class, () -> input.variance(new int[]{0}, false, 3));
        assertThrows(IllegalArgumentException.class, () -> input.variance(new int[]{0}, false, 4));
        assertThrows(IllegalArgumentException.class, () -> input.standardDeviation(new int[]{0}, false, 3));
        assertThrows(IllegalArgumentException.class, () -> input.standardDeviation(new int[]{0}, false, 4));
    }

    @Test
    void normsRetainSignedZeroAndNaNFirstOrderPolicies() {
        Tensor input = input(4);
        Tensor l1 = input.l1Norm(0);
        Tensor l2 = input.l2Norm(0);
        assertValues(l1.backward().get(input), input, new double[]{-2, -0.0, 0.0, Double.NaN}, -1, 0, 0, 0);
        assertValues(l2, input, new double[]{3, 4, 0, 0}, 5);
        assertValues(l2.backward().get(input), input, new double[]{3, 4, 0, 0}, 0.6, 0.8, 0, 0);
        assertValues(l2.backward().get(input), input, new double[]{-0.0, 0, 0, 0}, 0, 0, 0, 0);
        assertValues(l2.backward().get(input), input, new double[]{3, 4, Double.NaN, 0}, 0, 0, 0, 0);
        assertValues(l2.backward().get(input), input, new double[]{3, 4, Double.POSITIVE_INFINITY, 0}, 0, 0, Double.NaN, 0);
    }

    @Test
    void emptyDomainsHaveForwardIdentitiesAndEmptyCotangentsButRejectStatistics() {
        Tensor input = input(0);
        double[] empty = {};
        assertValues(input.prod(), input, empty, 1);
        assertValues(input.min(), input, empty, Double.POSITIVE_INFINITY);
        assertValues(input.max(), input, empty, Double.NEGATIVE_INFINITY);
        assertValues(input.mean(), input, empty, Double.NaN);
        assertValues(input.l1Norm(0), input, empty, 0);
        assertValues(input.l2Norm(0), input, empty, 0);
        assertValues(input.prod().backward().get(input), input, empty);
        assertValues(input.mean().backward().get(input), input, empty);
        for (boolean exclusive : new boolean[]{false, true}) {
            for (boolean reverse : new boolean[]{false, true}) {
                Tensor scan = input.cumProd(0, exclusive, reverse);
                assertValues(scan, input, empty);
                assertValues(scan.sum().backward().get(input), input, empty);
            }
        }
        assertThrows(IllegalArgumentException.class, () -> input.variance(0));
        assertThrows(IllegalArgumentException.class, () -> input.standardDeviation(0));
        Tensor noSlices = input(0, 3);
        assertValues(noSlices.variance(1), noSlices, empty);
        assertValues(noSlices.standardDeviation(1), noSlices, empty);
    }

    private static List<double[]> samples() {
        return List.of(new double[]{1, 2, 3, 4}, new double[]{0, 2, 3, 4},
                new double[]{1, 2, 0, 4}, new double[]{0, 2, 0, 4},
                new double[]{1, 1, 1, 1}, new double[]{-0.0, -2, 3, 4});
    }

    private static boolean member(int input, int output, boolean exclusive, boolean reverse) {
        return reverse ? (exclusive ? input > output : input >= output)
                : (exclusive ? input < output : input <= output);
    }

    private static double product(double[] values, int excluded) {
        double result = 1;
        for (int index = 0; index < values.length; index++) if (index != excluded) result *= values[index];
        return result;
    }

    private static Tensor input(long... dimensions) {
        return Tensor.input(DataType.FLOAT64, Shape.of(dimensions));
    }

    private static void assertValues(Tensor actual, Tensor input, double[] values, double... expected) {
        assertArrayEquals(expected, TensorEvaluator.evaluate(actual, Map.of(input, values)), 1e-12);
    }
}
