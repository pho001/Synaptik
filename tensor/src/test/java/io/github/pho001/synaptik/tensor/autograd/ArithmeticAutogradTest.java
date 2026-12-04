package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.Arrays;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** Formula checks for migrated arithmetic; the interpreter is not a backend precision model. */
class ArithmeticAutogradTest {
    @Test
    void differentiatesBroadcastSquaredErrorsAndTheirMixedDerivatives() {
        Tensor prediction = input(2, 3);
        Tensor target = input(3);
        Tensor error = prediction.sub(target);
        Tensor loss = error.mul(error).sum();
        var values = Map.of(prediction, new double[] {1, 2, 3, 4, 5, 6},
                target, new double[] {2, 1, 4});
        var gradients = loss.backward();
        Tensor dp = gradients.get(prediction);
        Tensor dt = gradients.get(target);

        assertValues(loss, values, 27);
        assertValues(dp, values, -2, 2, -2, 4, 8, 4);
        assertValues(dt, values, -2, -10, -2);
        assertValues(dp.sum().backward().get(prediction), values, 2, 2, 2, 2, 2, 2);
        assertValues(dp.sum().backward().get(target), values, -4, -4, -4);
        assertValues(dt.sum().backward().get(prediction), values, -2, -2, -2, -2, -2, -2);
    }

    @Test
    void divisionReducesBothBroadcastOperandsAndSupportsSecondAndMixedDerivatives() {
        Tensor left = input(2, 1);
        Tensor right = input(1, 3);
        Tensor loss = left.div(right).sum();
        var values = Map.of(left, new double[] {1.25, -2}, right, new double[] {0.5, -1.25, 2});
        var gradients = loss.backward();
        Tensor dl = gradients.get(left);
        Tensor dr = gradients.get(right);

        assertEquals(left.descriptor(), dl.descriptor());
        assertEquals(right.descriptor(), dr.descriptor());
        assertValues(dl, values, 1.7, 1.7);
        assertValues(dr, values, 3, 0.48, 0.1875);
        assertValues(dl.sum().backward().get(left), values, 0, 0);
        assertValues(dl.sum().backward().get(right), values, -8, -1.28, -0.5);
        assertValues(dr.sum().backward().get(right), values, -12, 0.768, -0.1875);
    }

    @Test
    void composedArithmeticGradientsAgreeWithIndependentFiniteDifferences() {
        Tensor left = input(2, 1);
        Tensor right = input(1, 3);
        Tensor transformed = left.sub(right).div(right).neg().reciprocal();
        Tensor loss = transformed.mul(transformed).sum();
        double[] lv = {-0.5, 1.5};
        double[] rv = {-2, 3, 4};
        var values = Map.of(left, lv, right, rv);
        var gradients = loss.backward();
        double[] dl = TensorEvaluator.evaluate(gradients.get(left), values);
        double[] dr = TensorEvaluator.evaluate(gradients.get(right), values);
        double step = 1e-5;

        assertValues(loss, values, independentLoss(lv, rv));
        for (int index = 0; index < lv.length; index++) {
            double[] plus = lv.clone();
            double[] minus = lv.clone();
            plus[index] += step;
            minus[index] -= step;
            assertEquals((independentLoss(plus, rv) - independentLoss(minus, rv)) / (2 * step), dl[index], 1e-7);
        }
        for (int index = 0; index < rv.length; index++) {
            double[] plus = rv.clone();
            double[] minus = rv.clone();
            plus[index] += step;
            minus[index] -= step;
            assertEquals((independentLoss(lv, plus) - independentLoss(lv, minus)) / (2 * step), dr[index], 1e-7);
        }
    }

    @ParameterizedTest
    @ValueSource(doubles = {-3, -0.5, 0.5, 2, 4})
    void reciprocalSupportsThreeDerivativeOrders(double value) {
        Tensor x = input();
        Tensor reciprocal = x.reciprocal();
        Tensor first = reciprocal.backward().get(x);
        Tensor second = first.backward().get(x);
        Tensor third = second.backward().get(x);
        var values = Map.of(x, new double[] {value});

        assertValues(reciprocal, values, 1 / value);
        assertValues(first, values, -1 / (value * value));
        assertValues(second, values, 2 / (value * value * value));
        assertValues(third, values, -6 / (value * value * value * value));
    }

    static Stream<Arguments> floatingPairs() {
        return Arrays.stream(DataType.values()).filter(DataType::isFloating)
                .flatMap(left -> Arrays.stream(DataType.values()).filter(DataType::isFloating)
                        .map(right -> Arguments.of(left, right)));
    }

    @ParameterizedTest
    @MethodSource("floatingPairs")
    void normalizesSubtractionAndDivisionGradientsForEveryFloatingPair(DataType leftType, DataType rightType) {
        Tensor left = Tensor.input(leftType, Shape.of(2, 1));
        Tensor right = Tensor.input(rightType, Shape.of(1, 2));
        Tensor loss = left.div(right).sub(left).sum();
        var values = Map.of(left, new double[] {2, 4}, right, new double[] {2, 4});
        var gradients = loss.backward();
        Tensor dl = gradients.get(left);
        Tensor dr = gradients.get(right);

        assertEquals(left.descriptor(), dl.descriptor());
        assertEquals(right.descriptor(), dr.descriptor());
        assertValues(dl, values, -1.25, -1.25);
        assertValues(dr, values, -1.5, -0.375);
        assertValues(dl.sum().backward().get(right), values, -0.5, -0.125);
        assertValues(dr.sum().backward().get(right), values, 1.5, 0.1875);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"}, mode = EnumSource.Mode.EXCLUDE)
    void unaryGradientsRetainEachFloatingType(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(2));
        var values = Map.of(input, new double[] {2, 4});
        Tensor negativeGradient = input.neg().sum().backward().get(input);
        Tensor reciprocalGradient = input.reciprocal().sum().backward().get(input);

        assertEquals(input.descriptor(), negativeGradient.descriptor());
        assertEquals(input.descriptor(), reciprocalGradient.descriptor());
        assertValues(negativeGradient, values, -1, -1);
        assertValues(negativeGradient.sum().backward().get(input), values, 0, 0);
        assertValues(reciprocalGradient, values, -0.25, -0.0625);
        assertValues(reciprocalGradient.sum().backward().get(input), values, 0.25, 0.03125);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"})
    void divisionKeepsDiscreteCastBoundariesWhileDifferentiatingItsDirectOperand(DataType type) {
        Tensor x = input(2);
        Tensor discrete = x.cast(type).cast(DataType.FLOAT64);
        Tensor loss = discrete.div(x).sub(discrete).sum();
        var values = Map.of(x, new double[] {2, 4});
        Tensor derivative = loss.backward().get(x);

        if (type == DataType.BOOL) {
            assertValues(derivative, values, -0.25, -0.0625);
            assertValues(derivative.sum().backward().get(x), values, 0.25, 0.03125);
        } else {
            assertValues(derivative, values, -0.5, -0.25);
            assertValues(derivative.sum().backward().get(x), values, 0.5, 0.125);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64"})
    void integralNegationWrapsAtTheMinimumAndStillStopsGradients(DataType type) {
        Tensor x = input(3);
        Tensor integral = x.cast(type);
        Tensor negative = integral.neg();
        Tensor floating = negative.cast(DataType.FLOAT64);
        Tensor loss = floating.add(x.mul(x)).sum();
        double minimum = type == DataType.INT32 ? Integer.MIN_VALUE : Long.MIN_VALUE;
        var values = Map.of(x, new double[] {minimum, 2, -4});
        var gradients = loss.backward();
        Tensor dx = gradients.get(x);

        assertValues(floating, values, minimum, -2, 4);
        assertValues(dx, values, 2 * minimum, 4, -8);
        assertValues(dx.sum().backward().get(x), values, 2, 2, 2);
        assertFalse(gradients.asMap().containsKey(integral));
        assertFalse(gradients.asMap().containsKey(negative));
        assertThrows(IllegalArgumentException.class, () -> gradients.get(negative));
        assertThrows(IllegalArgumentException.class, () -> Autograd.grad(loss, negative));
        assertThrows(IllegalArgumentException.class, () -> negative.sum().backward());
    }

    @Test
    void ordinaryDoubleFormulasPreserveSignedZerosAndExceptionalArithmetic() {
        Tensor x = input(5);
        var values = Map.of(x, new double[] {0.0, -0.0, Double.POSITIVE_INFINITY,
                Double.NEGATIVE_INFINITY, Double.NaN});
        double[] negative = TensorEvaluator.evaluate(x.neg(), values);
        double[] reciprocal = TensorEvaluator.evaluate(x.reciprocal(), values);
        double[] derivative = TensorEvaluator.evaluate(x.reciprocal().sum().backward().get(x), values);

        assertArrayEquals(new double[] {-0.0, 0.0, Double.NEGATIVE_INFINITY,
                Double.POSITIVE_INFINITY, Double.NaN}, negative);
        assertArrayEquals(new double[] {Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                0.0, -0.0, Double.NaN}, reciprocal);
        assertArrayEquals(new double[] {Double.NEGATIVE_INFINITY, Double.NEGATIVE_INFINITY,
                -0.0, -0.0, Double.NaN}, derivative);
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(negative[0]));
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(reciprocal[3]));
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(derivative[2]));
    }

    @ParameterizedTest
    @ValueSource(doubles = {1e200, -1e200, 1e-200, -1e-200})
    void divisionRetainsFiniteGradientsForLargeAndSmallDenominators(double value) {
        Tensor left = input();
        Tensor right = input();
        var values = Map.of(left, new double[] {value}, right, new double[] {value});
        var gradients = left.div(right).backward();
        double expected = 1 / value;

        assertEquals(expected, TensorEvaluator.evaluate(gradients.get(left), values)[0],
                Math.abs(expected) * 1e-14);
        assertEquals(-expected, TensorEvaluator.evaluate(gradients.get(right), values)[0],
                Math.abs(expected) * 1e-14);
    }

    @ParameterizedTest
    @ValueSource(doubles = {1e160, -1e160})
    void reciprocalRetainsRepresentableSubnormalGradients(double value) {
        Tensor x = input();
        Tensor derivative = x.reciprocal().backward().get(x);
        double expected = -1e-320;

        assertEquals(expected, TensorEvaluator.evaluate(derivative,
                Map.of(x, new double[] {value}))[0], 2 * Math.ulp(expected));
    }

    @Test
    void weightedReciprocalRetainsFiniteGradientsForTinyInputs() {
        Tensor x = input();
        Tensor weight = input();
        Tensor derivative = x.reciprocal().mul(weight).backward().get(x);
        var values = Map.of(x, new double[] {1e-160}, weight, new double[] {1e-160});

        assertEquals(-1e160, TensorEvaluator.evaluate(derivative, values)[0], 1e146);
    }

    @Test
    void emptyDivisionDomainsHaveZeroScalarLossAndZeroDenominatorGradient() {
        Tensor empty = input(0, 3);
        Tensor denominator = input(3);
        Tensor loss = empty.div(denominator).sum();
        var values = Map.of(empty, new double[0], denominator,
                new double[] {0, Double.NaN, Double.POSITIVE_INFINITY});
        var gradients = loss.backward();

        assertValues(loss, values, 0);
        assertValues(gradients.get(empty), values);
        assertValues(gradients.get(denominator), values, 0, 0, 0);
    }

    @Test
    void newArithmeticConstructsSymbolicAndHugeHigherDerivativesWithoutCountingElements() {
        Shape symbolic = Shape.ofDimensions(new DynamicDimension("N"), new StaticDimension(3));
        for (Shape shape : new Shape[] {symbolic, Shape.of(Long.MAX_VALUE, 3)}) {
            Tensor input = Tensor.input(DataType.FLOAT32, shape);
            Tensor bias = Tensor.input(DataType.FLOAT64, Shape.of(3));
            Tensor loss = input.neg().reciprocal().sub(bias).div(bias).sum();
            var gradients = loss.backward();
            Tensor dx = gradients.get(input);
            Tensor db = gradients.get(bias);

            assertEquals(input.descriptor(), dx.descriptor());
            assertEquals(bias.descriptor(), db.descriptor());
            assertEquals(input.descriptor(), dx.sum().backward().get(input).descriptor());
            assertEquals(bias.descriptor(), dx.sum().backward().get(bias).descriptor());
        }
    }

    private static Tensor input(long... dimensions) {
        return Tensor.input(DataType.FLOAT64, Shape.of(dimensions));
    }

    private static void assertValues(Tensor tensor, Map<Tensor, double[]> inputs, double... expected) {
        assertArrayEquals(expected, TensorEvaluator.evaluate(tensor, inputs), 1e-12);
    }

    private static double independentLoss(double[] left, double[] right) {
        double result = 0;
        for (double x : left) {
            for (double y : right) {
                double ratio = y / (y - x);
                result += ratio * ratio;
            }
        }
        return result;
    }
}
