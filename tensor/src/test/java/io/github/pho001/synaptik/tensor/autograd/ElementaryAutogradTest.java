package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

/** Elementary-function gradient formulas; this interpreter does not qualify a backend's accuracy. */
class ElementaryAutogradTest {
    @ParameterizedTest
    @ValueSource(doubles = {-2, -0.5, 0, 0.75, 2})
    void exponentialSupportsThreeDerivativeOrders(double value) {
        Tensor x = input();
        Tensor output = x.exp();
        var values = Map.of(x, new double[] {value});
        double expected = StrictMath.exp(value);

        assertValues(output, values, expected);
        for (int order = 1; order <= 3; order++) {
            output = output.backward().get(x);
            assertValues(output, values, expected);
        }
    }

    @ParameterizedTest
    @ValueSource(doubles = {0.25, 0.5, 1, 2, 4})
    void logarithmSupportsThreeDerivativeOrders(double value) {
        Tensor x = input();
        Tensor logarithm = x.log();
        Tensor first = logarithm.backward().get(x);
        Tensor second = first.backward().get(x);
        Tensor third = second.backward().get(x);
        var values = Map.of(x, new double[] {value});

        assertValues(logarithm, values, StrictMath.log(value));
        assertValues(first, values, 1 / value);
        assertValues(second, values, -1 / (value * value));
        assertValues(third, values, 2 / (value * value * value));
    }

    @ParameterizedTest
    @ValueSource(doubles = {0.25, 1, 4, 9, 16})
    void squareRootSupportsThreeDerivativeOrders(double value) {
        Tensor x = input();
        Tensor root = x.sqrt();
        Tensor first = root.backward().get(x);
        Tensor second = first.backward().get(x);
        Tensor third = second.backward().get(x);
        double expected = StrictMath.sqrt(value);
        var values = Map.of(x, new double[] {value});

        assertValues(root, values, expected);
        assertValues(first, values, 1 / (2 * expected));
        assertValues(second, values, -1 / (4 * value * expected));
        assertValues(third, values, 3 / (8 * value * value * expected));
    }

    @Test
    void euclideanNormHasTheExpectedGradientAndHessianColumnSums() {
        Tensor x = input(2);
        Tensor norm = x.mul(x).sum().sqrt();
        Tensor derivative = norm.backward().get(x);
        var values = Map.of(x, new double[] {3, 4});

        assertValues(norm, values, 5);
        assertValues(derivative, values, 0.6, 0.8);
        assertValues(derivative.sum().backward().get(x), values, 0.032, -0.024);
    }

    @Test
    void composedFunctionsAndBroadcastGradientsAgreeWithIndependentFiniteDifferences() {
        Tensor x = input(2, 3);
        Tensor bias = input(3);
        Tensor shifted = x.add(bias);
        Tensor one = Tensor.scalar(ScalarValue.float64(1));
        Tensor loss = shifted.mul(shifted).add(one).sqrt().add(shifted.exp()).log().sum();
        double[] xv = {-0.75, 0.5, 2, 3, -1.25, 0.125};
        double[] bv = {0.25, -0.5, 0.75};
        var values = Map.of(x, xv, bias, bv);
        var gradients = loss.backward();
        double[] dx = TensorEvaluator.evaluate(gradients.get(x), values);
        double[] db = TensorEvaluator.evaluate(gradients.get(bias), values);
        double step = 1e-5;

        assertValues(loss, values, independentLoss(xv, bv));
        for (int index = 0; index < xv.length; index++) {
            double[] plus = xv.clone();
            double[] minus = xv.clone();
            plus[index] += step;
            minus[index] -= step;
            assertEquals((independentLoss(plus, bv) - independentLoss(minus, bv)) / (2 * step), dx[index], 1e-8);
        }
        for (int index = 0; index < bv.length; index++) {
            double[] plus = bv.clone();
            double[] minus = bv.clone();
            plus[index] += step;
            minus[index] -= step;
            assertEquals((independentLoss(xv, plus) - independentLoss(xv, minus)) / (2 * step), db[index], 1e-8);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"}, mode = EnumSource.Mode.EXCLUDE)
    void gradientsAndTheirHigherDerivativesPreserveEveryFloatingTypeAtExactPoints(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(2));
        Tensor exponential = x.exp();
        Tensor logarithm = x.log();
        Tensor root = x.sqrt();
        Tensor dexp = exponential.sum().backward().get(x);
        Tensor dlog = logarithm.sum().backward().get(x);
        Tensor droot = root.sum().backward().get(x);
        var zeroValues = Map.of(x, new double[] {0, 0});
        var oneValues = Map.of(x, new double[] {1, 1});
        var fourValues = Map.of(x, new double[] {4, 4});

        assertEquals(x.descriptor(), dexp.descriptor());
        assertEquals(x.descriptor(), dlog.descriptor());
        assertEquals(x.descriptor(), droot.descriptor());
        assertValues(exponential, zeroValues, 1, 1);
        assertValues(dexp, zeroValues, 1, 1);
        assertValues(dexp.sum().backward().get(x), zeroValues, 1, 1);
        assertValues(logarithm, oneValues, 0, 0);
        assertValues(dlog, oneValues, 1, 1);
        assertValues(dlog.sum().backward().get(x), oneValues, -1, -1);
        assertValues(root, fourValues, 2, 2);
        assertValues(droot, fourValues, 0.25, 0.25);
        assertValues(droot.sum().backward().get(x), fourValues, -0.03125, -0.03125);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"}, mode = EnumSource.Mode.EXCLUDE)
    void weightedElementaryGradientsAndHigherDerivativesRetainTheirTypes(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(2));
        Tensor weight = Tensor.input(type, Shape.of(2));
        Tensor dexp = x.exp().mul(weight).sum().backward().get(x);
        Tensor droot = x.sqrt().mul(weight).sum().backward().get(x);
        var zeroValues = Map.of(x, new double[] {0, 0}, weight, new double[] {2, 4});
        var rootValues = Map.of(x, new double[] {4, 16}, weight, new double[] {2, 4});

        assertEquals(x.descriptor(), dexp.descriptor());
        assertEquals(x.descriptor(), droot.descriptor());
        assertValues(dexp, zeroValues, 2, 4);
        assertValues(dexp.sum().backward().get(x), zeroValues, 2, 4);
        assertValues(droot, rootValues, 0.5, 0.5);
        assertValues(droot.sum().backward().get(x), rootValues, -0.0625, -0.015625);
    }

    @Test
    void squareRootRetainsFiniteWeightedGradientsAcrossExtremeScales() {
        Tensor x = input(3);
        Tensor weight = input(3);
        Tensor derivative = x.sqrt().mul(weight).sum().backward().get(x);
        var values = Map.of(x, new double[] {Math.scalb(1.0, -1022), Math.scalb(1.0, 1022), 0.25},
                weight, new double[] {Double.MIN_VALUE, 1, Double.MAX_VALUE});

        assertArrayEquals(new double[] {Math.scalb(1.0, -564), Math.scalb(1.0, -512), Double.MAX_VALUE},
                TensorEvaluator.evaluate(derivative, values));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"})
    void elementaryFunctionsKeepDiscreteCastBoundariesAndIndependentFloatingPaths(DataType type) {
        Tensor x = input(2);
        Tensor discrete = x.cast(type).cast(DataType.FLOAT64);
        Tensor loss = discrete.exp().log().sqrt().sum().add(x.mul(x).sum());
        var values = Map.of(x, new double[] {2, -4});
        Tensor derivative = loss.backward().get(x);

        assertValues(derivative, values, 4, -8);
        assertValues(derivative.sum().backward().get(x), values, 2, 2);
    }

    @Test
    void doubleFormulaSpecialValuesRemainUnmaskedAndKeepSignedZeros() {
        Tensor x = input(7);
        var values = Map.of(x, new double[] {0.0, -0.0, Double.POSITIVE_INFINITY,
                Double.NEGATIVE_INFINITY, Double.NaN, -1, 1});
        Tensor exponential = x.exp();
        Tensor logarithm = x.log();
        Tensor root = x.sqrt();
        double[] expectedExp = {1, 1, Double.POSITIVE_INFINITY, 0.0, Double.NaN,
                StrictMath.exp(-1), StrictMath.exp(1)};

        assertArrayEquals(expectedExp, TensorEvaluator.evaluate(exponential, values));
        assertArrayEquals(expectedExp, TensorEvaluator.evaluate(exponential.sum().backward().get(x), values));
        assertArrayEquals(new double[] {Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY,
                Double.POSITIVE_INFINITY, Double.NaN, Double.NaN, Double.NaN, 0.0},
                TensorEvaluator.evaluate(logarithm, values));
        assertArrayEquals(new double[] {Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                0.0, -0.0, Double.NaN, -1, 1},
                TensorEvaluator.evaluate(logarithm.sum().backward().get(x), values));
        double[] roots = TensorEvaluator.evaluate(root, values);
        assertArrayEquals(new double[] {0.0, -0.0, Double.POSITIVE_INFINITY, Double.NaN,
                Double.NaN, Double.NaN, 1}, roots);
        assertArrayEquals(new double[] {Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                0.0, Double.NaN, Double.NaN, Double.NaN, 0.5},
                TensorEvaluator.evaluate(root.sum().backward().get(x), values));
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(roots[1]));
    }

    @Test
    void emptyFunctionsAndTheEmptyNormConstructAndEvaluateEmptyGradients() {
        Tensor x = input(0, 3);
        var values = Map.of(x, new double[0]);
        Tensor norm = x.mul(x).sum().sqrt();
        Tensor composed = x.exp().log().sqrt().sum();

        assertValues(norm, values, 0);
        assertValues(norm.backward().get(x), values);
        assertValues(composed, values, 0);
        assertValues(composed.backward().get(x), values);
    }

    @Test
    void elementaryHigherDerivativesSupportSymbolicAndHugeShapesWithoutElementCounts() {
        Shape symbolic = Shape.ofDimensions(new DynamicDimension("N"), new StaticDimension(3));
        for (Shape shape : new Shape[] {symbolic, Shape.of(Long.MAX_VALUE, 3)}) {
            Tensor x = Tensor.input(DataType.FLOAT32, shape);
            Tensor loss = x.exp().log().sqrt().sum();
            Tensor derivative = loss.backward().get(x);

            assertEquals(x.descriptor(), derivative.descriptor());
            assertEquals(x.descriptor(), derivative.sum().backward().get(x).descriptor());
        }
    }

    private static Tensor input(long... dimensions) {
        return Tensor.input(DataType.FLOAT64, Shape.of(dimensions));
    }

    private static void assertValues(Tensor tensor, Map<Tensor, double[]> inputs, double... expected) {
        assertArrayEquals(expected, TensorEvaluator.evaluate(tensor, inputs), 1e-12);
    }

    private static double independentLoss(double[] input, double[] bias) {
        double result = 0;
        for (int index = 0; index < input.length; index++) {
            double shifted = input[index] + bias[index % bias.length];
            result += StrictMath.log(StrictMath.sqrt(shifted * shifted + 1) + StrictMath.exp(shifted));
        }
        return result;
    }
}
