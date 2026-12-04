package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.Arrays;
import java.util.Map;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import static io.github.pho001.synaptik.tensor.autograd.Autograd.grad;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;

/** Numerical formula checks for broadcast gradients and the migrated logical transforms. */
class TensorAutogradTest {
    @Test
    void differentiatesBroadcastLossWithRespectToMatrixAndBiasRepeatedly() {
        Tensor x = input(2, 3);
        Tensor bias = input(3);
        Tensor loss = x.add(bias).mul(x).sum();
        Tensor dx = grad(loss, x);
        Tensor db = grad(loss, bias);
        var values = Map.of(x, new double[] {1, 2, 3, 4, 5, 6}, bias, new double[] {10, 20, 30});

        assertEquals(551, TensorEvaluator.evaluate(loss, values)[0]);
        assertValues(dx, values, 12, 24, 36, 18, 30, 42);
        assertValues(db, values, 5, 7, 9);
        assertEquals(x.descriptor(), dx.descriptor());
        assertEquals(bias.descriptor(), db.descriptor());
        Tensor d2x = grad(dx.sum(), x);
        assertValues(d2x, values, 2, 2, 2, 2, 2, 2);
        assertValues(grad(dx.sum(), bias), values, 2, 2, 2);
        assertValues(grad(db.sum(), x), values, 1, 1, 1, 1, 1, 1);
        assertValues(grad(d2x.sum(), x), values, 0, 0, 0, 0, 0, 0);
    }

    @Test
    void broadcastGradientsAgreeWithFiniteDifferencesOfAnIndependentLoss() {
        Tensor x = input(2, 3);
        Tensor bias = input(3);
        Tensor loss = x.add(bias).mul(x).sum();
        double[] xv = {-0.75, 0.5, 2, 3, -1.25, 0.125};
        double[] bv = {0.25, -2, 1.5};
        double step = 1e-5;
        var values = Map.of(x, xv, bias, bv);
        double[] dx = TensorEvaluator.evaluate(grad(loss, x), values);
        double[] db = TensorEvaluator.evaluate(grad(loss, bias), values);

        for (int index = 0; index < xv.length; index++) {
            double[] plus = xv.clone();
            double[] minus = xv.clone();
            plus[index] += step;
            minus[index] -= step;
            assertEquals((lossValue(plus, bv) - lossValue(minus, bv)) / (2 * step), dx[index], 1e-8);
        }
        for (int index = 0; index < bv.length; index++) {
            double[] plus = bv.clone();
            double[] minus = bv.clone();
            plus[index] += step;
            minus[index] -= step;
            assertEquals((lossValue(xv, plus) - lossValue(xv, minus)) / (2 * step), db[index], 1e-8);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void restoresNonAdjacentAxesAndTheirHigherDerivatives(boolean keepDimensions) {
        Tensor x = input(2, 3, 4);
        Tensor reduced = x.sum(new int[] {-1, -3}, keepDimensions);
        Tensor loss = reduced.mul(reduced).sum();
        double[] sequence = new double[24];
        Arrays.setAll(sequence, index -> index + 1);
        var values = Map.of(x, sequence);

        assertValues(reduced, values, 68, 100, 132);
        Tensor dx = grad(loss, x);
        double[] expected = new double[24];
        double[] channelGradients = {136, 200, 264};
        Arrays.setAll(expected, index -> channelGradients[(index / 4) % 3]);
        assertArrayEquals(expected, TensorEvaluator.evaluate(dx, values));
        assertArrayEquals(filled(24, 16), TensorEvaluator.evaluate(grad(dx.sum(), x), values));
        assertEquals(x.descriptor(), dx.descriptor());
    }

    @Test
    void reducesDifferentBroadcastAxesForBothInputsAndScalarTargets() {
        Tensor left = input(2, 1, 3);
        Tensor right = input(1, 4, 1);
        Tensor scalar = input();
        Tensor loss = left.mul(right).add(scalar).sum();
        var values = Map.of(left, new double[] {1, 2, 3, 4, 5, 6},
                right, new double[] {1, 2, 3, 4}, scalar, new double[] {7});

        assertValues(grad(loss, left), values, 10, 10, 10, 10, 10, 10);
        assertValues(grad(loss, right), values, 21, 21, 21, 21);
        assertValues(grad(loss, scalar), values, 24);
        assertValues(grad(grad(loss, left).sum(), right), values, 6, 6, 6, 6);
    }

    @Test
    void reversesReshapeWithoutChangingElementOrder() {
        Tensor x = input(2, 3);
        Tensor reshaped = x.reshape(3, 2);
        Tensor loss = reshaped.mul(reshaped).sum();
        var values = Map.of(x, new double[] {1, -2, 3, -4, 5, -6});
        Tensor dx = grad(loss, x);

        assertValues(dx, values, 2, -4, 6, -8, 10, -12);
        assertValues(grad(dx.sum(), x), values, 2, 2, 2, 2, 2, 2);
        assertSame(x.descriptor().shape(), dx.descriptor().shape());
    }

    @Test
    void reversesSingletonInsertionRemovalAndExpansion() {
        Tensor x = input(2, 1, 3);
        Tensor expanded = x.squeeze(1).expandDims(-2).expand(2, 4, 3);
        Tensor loss = expanded.mul(expanded).sum();
        var values = Map.of(x, new double[] {1, 2, 3, 4, 5, 6});
        Tensor dx = grad(loss, x);

        assertValues(dx, values, 8, 16, 24, 32, 40, 48);
        assertValues(grad(dx.sum(), x), values, 8, 8, 8, 8, 8, 8);
        assertEquals(x.descriptor(), dx.descriptor());
    }

    @Test
    void reversesSumToShapeAndDifferentiatesTheResultAgain() {
        Tensor x = input(2, 3);
        Tensor rows = x.sumToShape(Shape.of(1, 3));
        Tensor loss = rows.mul(rows).sum();
        var values = Map.of(x, new double[] {1, 2, 3, 4, 5, 6});
        Tensor dx = grad(loss, x);

        assertValues(rows, values, 5, 7, 9);
        assertValues(dx, values, 10, 14, 18, 10, 14, 18);
        assertValues(grad(dx.sum(), x), values, 4, 4, 4, 4, 4, 4);
    }

    @Test
    void emptyBroadcastDomainsProduceZeroBiasGradients() {
        Tensor x = input(0, 3);
        Tensor bias = input(3);
        Tensor loss = x.add(bias).mul(x).sum();
        var values = Map.of(x, new double[0], bias, new double[] {Double.NaN, 1, 2});
        Tensor dx = grad(loss, x);
        Tensor db = grad(loss, bias);

        assertValues(loss, values, 0);
        assertValues(dx, values);
        assertValues(db, values, 0, 0, 0);
        assertValues(grad(db.sum(), bias), values, 0, 0, 0);
        assertValues(grad(db.sum(), x), values);
        assertEquals(x.descriptor(), dx.descriptor());
        assertEquals(bias.descriptor(), db.descriptor());
    }

    @Test
    void reversesExpansionToZeroAndReductionFromZero() {
        Tensor singleton = input(1);
        Tensor empty = input(0);
        var values = Map.of(singleton, new double[] {Double.NaN}, empty, new double[0]);
        Tensor loss = singleton.expand(0).sum();

        assertValues(loss, values, 0);
        assertValues(grad(loss, singleton), values, 0);
        assertValues(empty.sumToShape(Shape.of(1)), values, 0);
        assertValues(grad(empty.sumToShape(Shape.of(1)).sum(), empty), values);
    }

    @Test
    void handlesExplicitEmptyAxesAndRankZeroSums() {
        Tensor x = input(2, 3);
        Tensor scalar = input();
        var values = Map.of(x, new double[] {1, 2, 3, 4, 5, 6}, scalar, new double[] {3});

        assertValues(grad(x.sum(new int[0], true).sum(), x), values, 1, 1, 1, 1, 1, 1);
        assertValues(grad(scalar.sum().mul(scalar).sum(), scalar), values, 6);
    }

    @Test
    void buildsSymbolicAndHugeGradientsWithoutBindingOrCountingDimensions() {
        Shape symbolic = Shape.ofDimensions(new DynamicDimension("N"), new StaticDimension(3));
        Tensor x = Tensor.input(DataType.FLOAT32, symbolic);
        Tensor bias = Tensor.input(DataType.FLOAT64, Shape.of(3));
        Tensor loss = x.add(bias).mul(x).sum();
        Tensor dx = grad(loss, x);
        Tensor db = grad(loss, bias);

        assertEquals(x.descriptor(), dx.descriptor());
        assertEquals(bias.descriptor(), db.descriptor());
        assertEquals(x.descriptor(), grad(dx.sum(), x).descriptor());
        assertEquals(bias.descriptor(), grad(dx.sum(), bias).descriptor());

        Tensor huge = input(Long.MAX_VALUE, 2, 3);
        Tensor hugeGradient = grad(huge.sum(2).sum(), huge);
        assertEquals(huge.descriptor(), hugeGradient.descriptor());
        assertEquals(huge.descriptor(), grad(hugeGradient.sum(), huge).descriptor());
    }

    @Test
    void acceptsTensorIntermediatesAsDifferentiationTargets() {
        Tensor x = input(2, 3);
        Tensor square = x.mul(x);
        Tensor dsquare = grad(square.mul(square).sum(), square);
        var values = Map.of(x, new double[] {1, 2, 3, 4, 5, 6});

        assertValues(dsquare, values, 2, 8, 18, 32, 50, 72);
        assertValues(grad(dsquare.sum(), x), values, 4, 8, 12, 16, 20, 24);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"}, mode = EnumSource.Mode.EXCLUDE)
    void retainsEachFloatingTargetsTypeThroughBroadcastReduction(DataType type) {
        Tensor x = Tensor.input(type, Shape.of(2, 2));
        Tensor bias = Tensor.input(DataType.FLOAT64, Shape.of(2));
        Tensor loss = x.add(bias).mul(x).sum();
        var values = Map.of(x, new double[] {1, 2, 3, 4}, bias, new double[] {2, 4});
        Tensor dx = grad(loss, x);

        assertValues(dx, values, 4, 8, 8, 12);
        assertValues(grad(loss, bias), values, 4, 6);
        assertEquals(new TensorDescriptor(type, Shape.of(2, 2)), dx.descriptor());
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"})
    void tensorCastBoundariesStopGradientsWithoutSuppressingDirectBranches(DataType discreteType) {
        Tensor x = input(2, 3);
        Tensor discrete = x.cast(discreteType).cast(DataType.FLOAT64);
        var values = Map.of(x, new double[] {1, 2, 3, 4, 5, 6});

        assertValues(grad(discrete.sum(), x), values, 0, 0, 0, 0, 0, 0);
        assertValues(grad(discrete.add(x.mul(x)).sum(), x), values, 2, 4, 6, 8, 10, 12);
    }

    @Test
    void disconnectedTensorReceivesItsOwnTypedZero() {
        Tensor x = input(2, 3);
        Tensor other = Tensor.input(DataType.FLOAT16, Shape.of(2, 0, 4));
        Tensor gradient = grad(x.mul(x).sum(), other);

        assertEquals(other.descriptor(), gradient.descriptor());
        assertValues(gradient, Map.of());
        assertEquals(other.descriptor(), grad(gradient.sum(), other).descriptor());
    }

    private static Tensor input(long... dimensions) {
        return Tensor.input(DataType.FLOAT64, Shape.of(dimensions));
    }

    private static void assertValues(Tensor tensor, Map<Tensor, double[]> inputs, double... expected) {
        assertArrayEquals(expected, TensorEvaluator.evaluate(tensor, inputs));
    }

    private static double[] filled(int size, double value) {
        double[] result = new double[size];
        Arrays.fill(result, value);
        return result;
    }

    private static double lossValue(double[] x, double[] bias) {
        double result = 0;
        for (int index = 0; index < x.length; index++) {
            result += (x[index] + bias[index % bias.length]) * x[index];
        }
        return result;
    }
}
