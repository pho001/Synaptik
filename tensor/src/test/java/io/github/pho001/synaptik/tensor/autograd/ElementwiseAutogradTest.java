package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ElementwiseAutogradTest {
    @Test
    void extremaSplitTiesAndRouteNoGradientThroughNaNComparisons() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(4));
        Tensor y = Tensor.input(DataType.FLOAT64, Shape.of(4));
        Map<Tensor, double[]> inputs = Map.of(x, new double[]{-1, 0, 1, Double.NaN}, y, new double[]{0, -0.0, 0, 2});
        var minimum = x.minimum(y).sum().backward();
        var maximum = x.maximum(y).sum().backward();
        assertArrayEquals(new double[]{1, .5, 0, 0}, TensorEvaluator.evaluate(minimum.get(x), inputs), 0);
        assertArrayEquals(new double[]{0, .5, 1, 0}, TensorEvaluator.evaluate(minimum.get(y), inputs), 0);
        assertArrayEquals(new double[]{0, .5, 1, 0}, TensorEvaluator.evaluate(maximum.get(x), inputs), 0);
        assertArrayEquals(new double[]{1, .5, 0, 0}, TensorEvaluator.evaluate(maximum.get(y), inputs), 0);
    }

    @Test
    void clampRoutesHalfAtEachBoundaryAndQuarterAtAnEqualBound() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(6));
        Map<Tensor, double[]> inputs = Map.of(x, new double[]{-2, -1, 0, 1, 2, Double.NaN});
        assertArrayEquals(new double[]{0, .5, 1, .5, 0, 0},
                TensorEvaluator.evaluate(x.clamp(-1, 1).sum().backward().get(x), inputs), 0);
        assertArrayEquals(new double[]{0, 0, .25, 0, 0, 0},
                TensorEvaluator.evaluate(x.clamp(0, 0).sum().backward().get(x), inputs), 0);
        assertArrayEquals(new double[6],
                TensorEvaluator.evaluate(x.clamp(Double.NaN, 1).sum().backward().get(x), inputs), 0);
        assertArrayEquals(new double[6],
                TensorEvaluator.evaluate(x.clamp(-1, Double.NaN).sum().backward().get(x), inputs), 0);
    }

    @Test
    void whereRestoresBroadcastBranchShapesAndHasNoConditionContribution() {
        Tensor mask = Tensor.input(DataType.BOOL, Shape.of(2, 1));
        Tensor ifTrue = Tensor.input(DataType.FLOAT32, Shape.of(1, 3));
        Tensor ifFalse = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor output = Tensor.where(mask, ifTrue, ifFalse);
        Tensor seed = Tensor.full(output.descriptor().shape(), ScalarValue.float64(1));
        assertNull(localVjp(output, seed).getFirst());
        var gradients = output.sum().backward();
        Map<Tensor, double[]> inputs = Map.of(mask, new double[]{1, 0}, ifTrue, new double[]{2, 3, 4},
                ifFalse, new double[]{Double.NaN});
        assertEquals(ifTrue.descriptor(), gradients.get(ifTrue).descriptor());
        assertEquals(ifFalse.descriptor(), gradients.get(ifFalse).descriptor());
        assertArrayEquals(new double[]{1, 1, 1}, TensorEvaluator.evaluate(gradients.get(ifTrue), inputs), 0);
        assertArrayEquals(new double[]{3}, TensorEvaluator.evaluate(gradients.get(ifFalse), inputs), 0);
        assertArrayEquals(new double[]{2, 3, 4, Double.NaN, Double.NaN, Double.NaN},
                TensorEvaluator.evaluate(output, inputs), 0);
    }

    @Test
    void absReluAndDiscreteUnaryDerivativesKeepTheirZeroAndNaNConventions() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(5));
        Map<Tensor, double[]> inputs = Map.of(x, new double[]{-2, -0.0, 0, 3, Double.NaN});
        assertArrayEquals(new double[]{-1, 0, 0, 1, 0},
                TensorEvaluator.evaluate(x.abs().sum().backward().get(x), inputs), 0);
        assertArrayEquals(new double[]{0, 0, 0, 1, 0},
                TensorEvaluator.evaluate(x.relu().sum().backward().get(x), inputs), 0);
        for (Tensor output : List.of(x.floor(), x.ceil(), x.sign())) {
            assertArrayEquals(new double[5], TensorEvaluator.evaluate(output.sum().backward().get(x), inputs), 0);
        }
    }

    @Test
    void activationInfinityGuardsSelectZeroAndOneInsteadOfExceptionalRegularFormula() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(4));
        Map<Tensor, double[]> inputs = Map.of(x,
                new double[]{Double.NEGATIVE_INFINITY, -0.0, 0, Double.POSITIVE_INFINITY});
        for (Function<Tensor, Tensor> activation : List.<Function<Tensor, Tensor>>of(
                Tensor::gelu, Tensor::geluTanhApproximation, Tensor::silu)) {
            assertArrayEquals(new double[]{0, .5, .5, 1},
                    TensorEvaluator.evaluate(activation.apply(x).sum().backward().get(x), inputs), 0);
        }
    }

    @Test
    void scalarAndTensorPowerRemainDifferentiableWithOrdinaryOperations() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor y = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var gradients = x.pow(y).backward();
        Map<Tensor, double[]> inputs = Map.of(x, new double[]{2}, y, new double[]{3});
        assertArrayEquals(new double[]{12}, TensorEvaluator.evaluate(gradients.get(x), inputs), 1e-14);
        assertArrayEquals(new double[]{8 * Math.log(2)}, TensorEvaluator.evaluate(gradients.get(y), inputs), 1e-14);
        Tensor first = x.pow(3.0).backward().get(x);
        Tensor second = first.backward().get(x);
        assertArrayEquals(new double[]{12}, TensorEvaluator.evaluate(first, inputs), 0);
        assertArrayEquals(new double[]{12}, TensorEvaluator.evaluate(second, inputs), 0);
    }

    @Test
    void trigonometricVjpsKeepTheAnalyticCycleThroughFourthDerivatives() {
        double[] values = {-Math.PI, -Math.PI / 2, -0.25, -0.0, 0.0, 0.25, Math.PI / 2, Math.PI};
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            Tensor x = Tensor.input(type, Shape.of(values.length));
            var inputs = Map.of(x, values);
            Tensor sine = x.sin();
            Tensor cosine = x.cos();
            for (int order = 0; order <= 4; order++) {
                double[] expectedSine = new double[values.length];
                double[] expectedCosine = new double[values.length];
                for (int i = 0; i < values.length; i++) {
                    expectedSine[i] = switch (order % 4) {
                        case 0 -> Math.sin(values[i]);
                        case 1 -> Math.cos(values[i]);
                        case 2 -> -Math.sin(values[i]);
                        default -> -Math.cos(values[i]);
                    };
                    expectedCosine[i] = switch (order % 4) {
                        case 0 -> Math.cos(values[i]);
                        case 1 -> -Math.sin(values[i]);
                        case 2 -> -Math.cos(values[i]);
                        default -> Math.sin(values[i]);
                    };
                }
                assertEquals(x.descriptor(), sine.descriptor());
                assertEquals(x.descriptor(), cosine.descriptor());
                assertArrayEquals(expectedSine, TensorEvaluator.evaluate(sine, inputs), 1e-14);
                assertArrayEquals(expectedCosine, TensorEvaluator.evaluate(cosine, inputs), 1e-14);
                if (order < 4) {
                    sine = sine.sum().backward().get(x);
                    cosine = cosine.sum().backward().get(x);
                }
            }
        }
    }

    @Test
    void inverseTrigonometryAndRoundPropagateTheirDistinctDerivatives() {
        var x = Tensor.input(DataType.FLOAT64, Shape.of(3));
        var inputs = Map.of(x, new double[]{-0.6, 0, 0.6});
        var cases = Map.of(x.asin(), new double[]{1.25, 1, 1.25},
                x.acos(), new double[]{-1.25, -1, -1.25},
                x.atanh(), new double[]{1.5625, 1, 1.5625},
                x.atan(), new double[]{25.0 / 34, 1, 25.0 / 34},
                x.round(), new double[]{0, 0, 0});
        for (var entry : cases.entrySet()) {
            var derivative = entry.getKey().sum().backward().get(x);
            assertArrayEquals(entry.getValue(), TensorEvaluator.evaluate(derivative, inputs), 1e-14);
        }
    }

    @Test
    void scalarExtremaHaveHalfGradientAndScalarDivisionHasConstantGradient() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(4));
        Map<Tensor, double[]> inputs = Map.of(x, new double[]{-1, 0, 1, Double.NaN});
        assertArrayEquals(new double[]{1, .5, 0, 0},
                TensorEvaluator.evaluate(x.minimum(0).sum().backward().get(x), inputs), 0);
        assertArrayEquals(new double[]{0, .5, 1, 0},
                TensorEvaluator.evaluate(x.maximum(0).sum().backward().get(x), inputs), 0);
        Tensor derivative = x.div(2.0).sum().backward().get(x);
        assertArrayEquals(new double[]{.5, .5, .5, .5},
                TensorEvaluator.evaluate(derivative, inputs), 0);
        assertArrayEquals(new double[4],
                TensorEvaluator.evaluate(derivative.sum().backward().get(x), inputs), 0);
    }

    @Test
    void erfGradientsApproximateTheAnalyticDerivativeForEveryFloatingType() {
        for (DataType type : DataType.values()) {
            if (!type.isFloating()) continue;
            Tensor x = Tensor.input(type, Shape.of(3));
            Tensor derivative = x.erf().sum().backward().get(x);
            var inputs = Map.of(x, new double[]{-1, 0, 1});
            double coefficient = 2 / Math.sqrt(Math.PI);
            double tail = coefficient * Math.exp(-1);
            double tolerance = switch (type) {
                case FLOAT8_E4M3, FLOAT8_E5M2 -> .125;
                case BFLOAT16 -> .01;
                case FLOAT16 -> .001;
                case FLOAT32 -> 1e-6;
                case FLOAT64 -> 1e-14;
                default -> throw new AssertionError(type);
            };

            assertEquals(x.descriptor(), derivative.descriptor());
            assertArrayEquals(new double[]{tail, coefficient, tail},
                    TensorEvaluator.evaluate(derivative, inputs), tolerance);
            assertArrayEquals(new double[]{2 * tail, 0, -2 * tail},
                    TensorEvaluator.evaluate(derivative.sum().backward().get(x), inputs), 2 * tolerance);
        }
    }

    @Test
    void forwardComparisonsClassificationAndSignedZeroSelectionHaveExactBranches() {
        Tensor x = Tensor.input(DataType.FLOAT64, Shape.of(4));
        Tensor zero = Tensor.scalar(ScalarValue.float64(0));
        Map<Tensor, double[]> inputs = Map.of(x, new double[]{-0.0, 0, Double.NaN, Double.POSITIVE_INFINITY});
        assertArrayEquals(new double[]{1, 1, 0, 0}, TensorEvaluator.evaluate(x.equalTo(zero), inputs), 0);
        assertArrayEquals(new double[]{0, 0, 1, 1}, TensorEvaluator.evaluate(x.notEqualTo(zero), inputs), 0);
        assertArrayEquals(new double[]{1, 1, 0, 0}, TensorEvaluator.evaluate(x.isFinite(), inputs), 0);
        assertArrayEquals(new double[]{0, 0, 1, 0}, TensorEvaluator.evaluate(x.isNaN(), inputs), 0);
        assertArrayEquals(new double[]{0, 0, 0, 1}, TensorEvaluator.evaluate(x.isInf(), inputs), 0);
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(
                TensorEvaluator.evaluate(x.minimum(zero), inputs)[0]));
        assertEquals(Double.doubleToRawLongBits(0.0), Double.doubleToRawLongBits(
                TensorEvaluator.evaluate(x.maximum(zero), inputs)[0]));
        assertEquals(Double.doubleToRawLongBits(-0.0), Double.doubleToRawLongBits(
                TensorEvaluator.evaluate(x.clamp(0.0, -0.0), inputs)[1]));
    }

    private static List<Tensor> localVjp(Tensor output, Tensor gradient) {
        var provenance = output.provenance().orElseThrow();
        var producer = provenance.producer();
        return ElementwiseVjpRules.apply((ElementwiseOperation) producer.operation(), producer.inputs(),
                producer.outputs(), provenance.outputIndex(), gradient);
    }
}
