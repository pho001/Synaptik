package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.Program;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;

import static org.junit.jupiter.api.Assertions.*;

/** Consumer-visible regressions executed by the real native CPU backend. */
class ElementwiseLossRegressionTest {
    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void denseTargetGradientRetainsTheLogNormalizerAtHugeEqualLogits(DataType type) {
        Tensor logits = Tensor.input(type, Shape.of(2));
        Tensor target = Tensor.input(type, Shape.of(2));
        Tensor loss = logits.categoricalCrossEntropyWithLogits(target, 0, LossReduction.SUM);
        var derivatives = loss.backward();
        var module = lower(List.of(loss, derivatives.get(logits), derivatives.get(target)), List.of(logits, target));
        var ordinary = NativeExecution.execute(module, List.of(pack(type, 0, 0), pack(type, 1, 0)));
        var shifted = NativeExecution.execute(module, List.of(pack(type, 1e20, 1e20), pack(type, 1, 0)));
        for (var result : List.of(ordinary, shifted)) {
            assertNumbers(type, result.get(0), Math.log(2));
            assertNumbers(type, result.get(1), -.5, .5);
            assertNumbers(type, result.get(2), Math.log(2), Math.log(2));
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void denseLossAndBothGradientsAreInvariantToRepresentableRowShifts(DataType type) {
        Tensor logits = Tensor.input(type, Shape.of(2, 2));
        Tensor target = Tensor.input(type, Shape.of(2, 2));
        Tensor loss = logits.categoricalCrossEntropyWithLogits(target, 1, LossReduction.SUM);
        var derivatives = loss.backward();
        var module = lower(List.of(loss, derivatives.get(logits), derivatives.get(target)), List.of(logits, target));
        double shift = type == DataType.FLOAT64 ? 0x1.0p40 : 0x1.0p20;
        double a = Math.log1p(Math.exp(-2)), p = 1 / (1 + Math.exp(2));
        for (double offset : new double[]{0, shift, -shift}) {
            var result = NativeExecution.execute(module, List.of(pack(type, offset, offset + 2, offset + 2, offset),
                    pack(type, 1, 0, .25, .75)));
            assertNumbers(type, result.get(0), 2 * a + 3.5);
            assertNumbers(type, result.get(1), p - 1, 1 - p, .75 - p, p - .75);
            assertNumbers(type, result.get(2), a + 2, a, a, a + 2);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void denseTargetsCanBeOutputsOfAnotherDifferentiableBranch(DataType type) {
        Tensor logits = Tensor.input(type, Shape.of(2));
        Tensor parameter = Tensor.input(type, Shape.of(2));
        Tensor loss = logits.categoricalCrossEntropyWithLogits(parameter.mul(parameter), 0, LossReduction.SUM);
        Tensor first = loss.backward().get(parameter);
        Tensor second = first.sum().backward().get(parameter);
        var result = NativeExecution.execute(lower(List.of(loss, loss.backward().get(logits), first, second), List.of(logits, parameter)),
                List.of(pack(type, 1e20, 1e20), pack(type, 1, .5)));
        double logTwo = Math.log(2);
        assertNumbers(type, result.get(0), 1.25 * logTwo);
        assertNumbers(type, result.get(1), -.375, .375);
        assertNumbers(type, result.get(2), 2 * logTwo, logTwo);
        assertNumbers(type, result.get(3), 2 * logTwo, 2 * logTwo);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void denseLossKeepsZeroTargetAndNonfiniteRouting(DataType type) {
        Tensor logits = Tensor.input(type, Shape.of(2));
        Tensor target = Tensor.input(type, Shape.of(2));
        Tensor loss = logits.categoricalCrossEntropyWithLogits(target, 0, LossReduction.SUM);
        var derivatives = loss.backward();
        var module = lower(List.of(loss, derivatives.get(logits), derivatives.get(target)), List.of(logits, target));
        var excluded = NativeExecution.execute(module, List.of(pack(type, Double.NEGATIVE_INFINITY, 0), pack(type, 0, 1)));
        assertNumbers(type, excluded.get(0), 0);
        assertNumbers(type, excluded.get(1), 0, 0);
        assertNumbers(type, excluded.get(2), 0, 0);
        var empty = NativeExecution.execute(module, List.of(pack(type, Double.NaN, Double.POSITIVE_INFINITY), pack(type, 0, 0)));
        assertNumbers(type, empty.get(0), 0);
        assertNumbers(type, empty.get(1), 0, 0);
        assertNumbers(type, empty.get(2), 0, 0);
        var active = NativeExecution.execute(module, List.of(pack(type, Double.NaN, 0), pack(type, 1, 0)));
        assertTrue(Double.isNaN(unpack(type, active.get(0))[0]));
        double[] targetGradient = unpack(type, active.get(2));
        assertTrue(Double.isNaN(targetGradient[0]));
        assertEquals(0, targetGradient[1]);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void expm1NegativeTailRetainsFourRepresentableDerivatives(DataType type) {
        Tensor input = Tensor.input(type, Shape.scalar());
        Tensor value = input.expm1();
        var outputs = new ArrayList<Tensor>();
        outputs.add(value);
        for (int order = 1; order <= 4; order++) {
            value = Autograd.grad(value, input);
            outputs.add(value);
        }
        double tail = type == DataType.FLOAT64 ? -40 : -20;
        var actual = NativeExecution.execute(lower(outputs, List.of(input)), List.of(pack(type, tail)));
        assertNumbers(type, actual.getFirst(), -1);
        double expected = Math.exp(tail);
        for (int order = 1; order <= 4; order++) {
            double derivative = unpack(type, actual.get(order))[0];
            assertTrue(derivative > 0 && Double.isFinite(derivative), "derivative order " + order);
            assertEquals(expected, derivative, expected * tolerance(type), "derivative order " + order);
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void scalarPowersHaveCorrectDerivativesThroughAndBeyondTheirDegreeAtZero(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(3));
        var outputs = new ArrayList<Tensor>();
        double[] exponents = {0, -0.0, 1, 2, 3, 4};
        for (double exponent : exponents) {
            Tensor value = input.pow(scalar(type, exponent));
            outputs.add(value);
            for (int order = 1; order <= 5; order++) {
                value = value.sum().backward().get(input);
                outputs.add(value);
            }
        }
        var actual = NativeExecution.execute(lower(outputs, List.of(input)), List.of(pack(type, -2, 0, 2)));
        int index = 0;
        for (double exponent : exponents) {
            for (int order = 0; order <= 5; order++) {
                double[] expected = new double[3];
                double[] inputs = {-2, 0, 2};
                for (int element = 0; element < inputs.length; element++) {
                    if (order > exponent) continue;
                    double factor = 1;
                    for (int n = 0; n < order; n++) factor *= exponent - n;
                    expected[element] = factor * Math.pow(inputs[element], exponent - order);
                }
                assertNumbers(type, actual.get(index++), expected);
            }
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void tensorPowersRouteZeroExponentsAndBroadcastPolynomialHigherDerivatives(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(3, 1));
        Tensor exponent = Tensor.input(type, Shape.of(1, 4));
        Tensor value = input.pow(exponent);
        var outputs = new ArrayList<Tensor>();
        outputs.add(value);
        for (int order = 1; order <= 5; order++) {
            value = value.sum().backward().get(input);
            outputs.add(value);
        }
        var actual = NativeExecution.execute(lower(outputs, List.of(input, exponent)),
                List.of(pack(type, -2, 0, 2), pack(type, 0, 1, 2, 3)));
        assertNumbers(type, actual.get(0), 1, -2, 4, -8, 1, 0, 0, 0, 1, 2, 4, 8);
        assertNumbers(type, actual.get(1), 9, 1, 17);
        assertNumbers(type, actual.get(2), -10, 2, 14);
        assertNumbers(type, actual.get(3), 6, 6, 6);
        assertNumbers(type, actual.get(4), 0, 0, 0);
        assertNumbers(type, actual.get(5), 0, 0, 0);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void tensorZeroExponentsPreservePositiveBaseExponentAndMixedDerivatives(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(2));
        Tensor exponent = Tensor.input(type, Shape.scalar());
        Tensor loss = input.pow(exponent).sum();
        var derivatives = loss.backward();
        Tensor dx = derivatives.get(input), de = derivatives.get(exponent);
        Tensor dee = Autograd.grad(de, exponent);
        Tensor dxe = Autograd.grad(dx.sum(), exponent);
        Tensor dex = Autograd.grad(de, input);
        var actual = NativeExecution.execute(lower(List.of(loss, dx, de, dee, dxe, dex), List.of(input, exponent)),
                List.of(pack(type, 2, 3), pack(type, 0)));
        double logTwo = Math.log(2), logThree = Math.log(3);
        assertNumbers(type, actual.get(0), 2);
        assertNumbers(type, actual.get(1), 0, 0);
        assertNumbers(type, actual.get(2), logTwo + logThree);
        assertNumbers(type, actual.get(3), logTwo * logTwo + logThree * logThree);
        assertNumbers(type, actual.get(4), .5 + 1.0 / 3);
        assertNumbers(type, actual.get(5), .5, 1.0 / 3);
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "FLOAT64"})
    void tensorExponentGradientRetainsItsRealDomainInsteadOfMaskingItWithTheBaseGradient(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(3));
        Tensor exponent = Tensor.input(type, Shape.of(3));
        Tensor loss = input.pow(exponent).sum();
        var derivatives = loss.backward();
        var actual = NativeExecution.execute(lower(List.of(derivatives.get(input), derivatives.get(exponent)), List.of(input, exponent)),
                List.of(pack(type, -2, 0, 2), pack(type, 0, -0.0, 0)));
        assertNumbers(type, actual.get(0), 0, 0, 0);
        double[] exponentGradient = unpack(type, actual.get(1));
        assertTrue(Double.isNaN(exponentGradient[0]));
        assertEquals(Double.NEGATIVE_INFINITY, exponentGradient[1]);
        assertEquals(Math.log(2), exponentGradient[2], tolerance(type));
    }

    private static Program lower(List<Tensor> outputs, List<Tensor> inputs) {
        return StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs)));
    }

    private static ScalarValue scalar(DataType type, double value) {
        return type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value);
    }

    private static byte[] pack(DataType type, double... values) {
        var bytes = ByteBuffer.allocate(values.length * (type.bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (double value : values) {
            if (type == DataType.FLOAT64) bytes.putDouble(value);
            else bytes.putFloat((float) value);
        }
        return bytes.array();
    }

    private static double[] unpack(DataType type, byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        double[] values = new double[bytes.length / (type.bitWidth() / 8)];
        for (int i = 0; i < values.length; i++) {
            values[i] = type == DataType.FLOAT64 ? buffer.getDouble() : buffer.getFloat();
        }
        return values;
    }

    private static double tolerance(DataType type) {
        return type == DataType.FLOAT64 ? 1e-13 : 2e-6;
    }

    private static void assertNumbers(DataType type, byte[] actual, double... expected) {
        assertArrayEquals(expected, unpack(type, actual), tolerance(type));
    }
}
