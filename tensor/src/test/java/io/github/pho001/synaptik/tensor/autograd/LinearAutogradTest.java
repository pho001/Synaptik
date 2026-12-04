package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class LinearAutogradTest {
    static Stream<Shape[]> pairs() {
        return Stream.of(
                new Shape[]{Shape.of(3), Shape.of(3)},
                new Shape[]{Shape.of(3), Shape.of(3, 2)},
                new Shape[]{Shape.of(2, 3), Shape.of(3)},
                new Shape[]{Shape.of(2, 3), Shape.of(3, 2)},
                new Shape[]{Shape.of(3), Shape.of(2, 3, 2)},
                new Shape[]{Shape.of(2, 2, 3), Shape.of(3)},
                new Shape[]{Shape.of(2, 2, 3), Shape.of(3, 2)},
                new Shape[]{Shape.of(2, 3, 2, 3), Shape.of(3, 2)},
                new Shape[]{Shape.of(2, 1, 2, 3), Shape.of(1, 3, 3, 2)});
    }

    @ParameterizedTest
    @MethodSource("pairs")
    void bothBroadcastGradientsAndMixedDerivativesMatchFiniteDifferences(Shape leftShape, Shape rightShape) {
        Tensor left = Tensor.input(DataType.FLOAT64, leftShape);
        Tensor right = Tensor.input(DataType.FLOAT64, rightShape);
        Tensor product = left.matmul(right);
        Tensor loss = product.mul(product).sum();
        var gradients = loss.backward();
        double[] a = values(leftShape);
        double[] b = values(rightShape);
        Map<Tensor, double[]> bindings = Map.of(left, a, right, b);
        assertEquals(left.descriptor(), gradients.get(left).descriptor());
        assertEquals(right.descriptor(), gradients.get(right).descriptor());
        assertArrayEquals(finiteDifference(loss, a, bindings),
                TensorEvaluator.evaluate(gradients.get(left), bindings), 2e-7);
        assertArrayEquals(finiteDifference(loss, b, bindings),
                TensorEvaluator.evaluate(gradients.get(right), bindings), 2e-7);
        Tensor sumLeftGradient = gradients.get(left).sum();
        Tensor mixed = sumLeftGradient.backward().get(right);
        assertArrayEquals(finiteDifference(sumLeftGradient, b, bindings),
                TensorEvaluator.evaluate(mixed, bindings), 2e-7);
        Tensor sumRightGradient = gradients.get(right).sum();
        Tensor reverseMixed = sumRightGradient.backward().get(left);
        assertArrayEquals(finiteDifference(sumRightGradient, a, bindings),
                TensorEvaluator.evaluate(reverseMixed, bindings), 2e-7);
    }

    @Test
    void emptyContractionHasZeroLossAndEmptyOperandGradients() {
        Tensor left = Tensor.input(DataType.FLOAT64, Shape.of(2, 0));
        Tensor right = Tensor.input(DataType.FLOAT64, Shape.of(0, 3));
        Tensor loss = left.matmul(right).sum();
        Map<Tensor, double[]> bindings = Map.of(left, new double[0], right, new double[0]);
        assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(loss, bindings));
        var gradients = loss.backward();
        assertArrayEquals(new double[0], TensorEvaluator.evaluate(gradients.get(left), bindings));
        assertArrayEquals(new double[0], TensorEvaluator.evaluate(gradients.get(right), bindings));
    }

    @Test
    void sharedWeightsAccumulateEveryLeadingRowIncludingZeroRows() {
        for (Shape shape : new Shape[]{Shape.of(2, 2, 2), Shape.of(2, 1, 2, 2)}) {
            Tensor left = Tensor.input(DataType.FLOAT64, shape);
            Tensor right = Tensor.input(DataType.FLOAT64, Shape.of(2, 2));
            Map<Tensor, double[]> bindings = Map.of(
                    left, new double[]{0, 0, 1, 2, 0, 0, -3, 4},
                    right, new double[]{2, -1, 3, 5});
            var gradients = left.matmul(right).sum().backward();
            assertArrayEquals(new double[]{1, 8, 1, 8, 1, 8, 1, 8},
                    TensorEvaluator.evaluate(gradients.get(left), bindings));
            assertArrayEquals(new double[]{-2, -2, 6, 6},
                    TensorEvaluator.evaluate(gradients.get(right), bindings));
            assertArrayEquals(new double[]{2, 2, 2, 2, 2, 2, 2, 2},
                    TensorEvaluator.evaluate(gradients.get(right).sum().backward().get(left), bindings));
        }
    }

    @Test
    void sharedWeightsHandleEmptyFeaturesRowsAndBatches() {
        for (Shape shape : new Shape[]{
                Shape.of(2, 2, 0), Shape.of(2, 1, 2, 0),
                Shape.of(2, 0, 3), Shape.of(2, 1, 0, 3), Shape.of(0, 2, 3)}) {
            Tensor left = Tensor.input(DataType.FLOAT64, shape);
            Tensor right = Tensor.input(DataType.FLOAT64,
                    Shape.ofDimensions(shape.dimension(shape.rank() - 1), new StaticDimension(2)));
            Tensor product = left.matmul(right);
            Tensor loss = product.sum();
            Map<Tensor, double[]> bindings = Map.of(left, values(shape), right, values(right.descriptor().shape()));
            assertArrayEquals(new double[Math.toIntExact(product.descriptor().shape().elementCount())],
                    TensorEvaluator.evaluate(product, bindings));
            assertArrayEquals(new double[]{0}, TensorEvaluator.evaluate(loss, bindings));
            var gradients = loss.backward();
            assertEquals(left.descriptor(), gradients.get(left).descriptor());
            assertEquals(right.descriptor(), gradients.get(right).descriptor());
            assertArrayEquals(new double[0], TensorEvaluator.evaluate(gradients.get(left), bindings));
            assertArrayEquals(new double[Math.toIntExact(right.descriptor().shape().elementCount())],
                    TensorEvaluator.evaluate(gradients.get(right), bindings));
            Tensor mixed = gradients.get(right).sum().backward().get(left);
            assertEquals(left.descriptor(), mixed.descriptor());
            assertArrayEquals(new double[0], TensorEvaluator.evaluate(mixed, bindings));
            Tensor reverseMixed = gradients.get(left).sum().backward().get(right);
            assertEquals(right.descriptor(), reverseMixed.descriptor());
            assertArrayEquals(new double[Math.toIntExact(right.descriptor().shape().elementCount())],
                    TensorEvaluator.evaluate(reverseMixed, bindings));
        }
    }

    static Stream<DataType[]> sharedWeightTypes() {
        return Stream.of(
                new DataType[]{DataType.FLOAT64, DataType.FLOAT64},
                new DataType[]{DataType.FLOAT32, DataType.FLOAT32},
                new DataType[]{DataType.FLOAT16, DataType.FLOAT16},
                new DataType[]{DataType.BFLOAT16, DataType.BFLOAT16},
                new DataType[]{DataType.FLOAT16, DataType.FLOAT32},
                new DataType[]{DataType.FLOAT64, DataType.FLOAT32},
                new DataType[]{DataType.FLOAT32, DataType.FLOAT64});
    }

    @ParameterizedTest
    @MethodSource("sharedWeightTypes")
    void storedSharedWeightsHaveAnalyticFirstSecondAndMixedDerivatives(DataType inputType, DataType weightType) {
        Tensor input = Tensor.input(inputType, Shape.of(2, 1, 2, 2));
        Tensor weight = Tensor.input(weightType, Shape.of(2, 2));
        Tensor output = input.matmul(weight.permute(1, 0));
        var gradients = output.mul(output).sum().backward();
        Map<Tensor, double[]> bindings = Map.of(
                input, new double[]{1, 2, 3, -1, 0, 1, -2, 0},
                weight, new double[]{2, -1, -1, 3});
        Tensor dx = gradients.get(input);
        Tensor dw = gradients.get(weight);
        assertEquals(input.descriptor(), dx.descriptor());
        assertEquals(weight.descriptor(), dw.descriptor());
        assertArrayEquals(new double[]{-10, 30, 40, -50, -10, 20, -20, 20},
                TensorEvaluator.evaluate(dx, bindings));
        assertArrayEquals(new double[]{58, -16, -34, 38}, TensorEvaluator.evaluate(dw, bindings));
        var inputSecond = dx.sum().backward();
        var weightSecond = dw.sum().backward();
        assertArrayEquals(new double[]{0, 10, 0, 10, 0, 10, 0, 10},
                TensorEvaluator.evaluate(inputSecond.get(input), bindings));
        assertArrayEquals(new double[]{26, 10, 26, 10},
                TensorEvaluator.evaluate(weightSecond.get(weight), bindings));
        assertArrayEquals(new double[]{8, 8, 16, 16},
                TensorEvaluator.evaluate(inputSecond.get(weight), bindings));
        assertArrayEquals(new double[]{16, 22, 6, 10, 6, 8, -8, -12},
                TensorEvaluator.evaluate(weightSecond.get(input), bindings));
        assertEquals(input.descriptor(), weightSecond.get(input).descriptor());
        assertEquals(weight.descriptor(), inputSecond.get(weight).descriptor());
    }

    @ParameterizedTest
    @MethodSource("pairs")
    void vectorSharedAndBroadcastGradientsMatchAnalyticRowMultiplicities(Shape leftShape, Shape rightShape) {
        Tensor left = Tensor.input(DataType.FLOAT64, leftShape);
        Tensor right = Tensor.input(DataType.FLOAT64, rightShape);
        Tensor product = left.matmul(right);
        long inner = ((StaticDimension) leftShape.dimension(-1)).size();
        long edges = product.descriptor().shape().elementCount() * inner;
        long leftMultiplicity = edges / leftShape.elementCount();
        long rightMultiplicity = edges / rightShape.elementCount();
        Map<Tensor, double[]> bindings = Map.of(
                left, filled(leftShape, 2), right, filled(rightShape, 3));
        var gradients = product.mul(product).sum().backward();
        assertArrayEquals(filled(leftShape, 36 * inner * leftMultiplicity),
                TensorEvaluator.evaluate(gradients.get(left), bindings));
        assertArrayEquals(filled(rightShape, 24 * inner * rightMultiplicity),
                TensorEvaluator.evaluate(gradients.get(right), bindings));
        var leftSecond = gradients.get(left).sum().backward();
        var rightSecond = gradients.get(right).sum().backward();
        assertArrayEquals(filled(leftShape, 18 * inner * leftMultiplicity),
                TensorEvaluator.evaluate(leftSecond.get(left), bindings));
        assertArrayEquals(filled(rightShape, 8 * inner * rightMultiplicity),
                TensorEvaluator.evaluate(rightSecond.get(right), bindings));
        assertArrayEquals(filled(rightShape, 24 * inner * rightMultiplicity),
                TensorEvaluator.evaluate(leftSecond.get(right), bindings));
        assertArrayEquals(filled(leftShape, 24 * inner * leftMultiplicity),
                TensorEvaluator.evaluate(rightSecond.get(left), bindings));
    }

    @Test
    void symbolicBatchTimeAndFeatureExpressionsPreserveAdjointDescriptors() {
        var batch = new DynamicDimension("batch");
        var time = DimensionExpressions.addConstant(new DynamicDimension("time"), 1);
        var features = new DynamicDimension("features");
        var channels = new DynamicDimension("channels");
        Tensor input = Tensor.input(DataType.FLOAT16, Shape.ofDimensions(batch, time, features));
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(channels, features));
        Tensor output = input.matmul(weight.permute(1, 0));
        var gradients = output.mul(output).sum().backward();
        Tensor dx = gradients.get(input);
        Tensor dw = gradients.get(weight);
        assertEquals(input.descriptor(), dx.descriptor());
        assertEquals(weight.descriptor(), dw.descriptor());
        var inputSecond = dx.sum().backward();
        var weightSecond = dw.sum().backward();
        assertEquals(input.descriptor(), inputSecond.get(input).descriptor());
        assertEquals(weight.descriptor(), inputSecond.get(weight).descriptor());
        assertEquals(input.descriptor(), weightSecond.get(input).descriptor());
        assertEquals(weight.descriptor(), weightSecond.get(weight).descriptor());
    }

    @Test
    void sharedWeightNumericZerosDoNotSuppressNonfiniteCotangents() {
        Tensor left = Tensor.input(DataType.FLOAT64, Shape.of(2, 1, 2));
        Tensor right = Tensor.input(DataType.FLOAT64, Shape.of(2, 2));
        Tensor cotangent = Tensor.input(DataType.FLOAT64, Shape.of(2, 1, 2));
        var gradients = left.matmul(right).mul(cotangent).sum().backward();
        Map<Tensor, double[]> bindings = Map.of(
                left, new double[]{0, -0.0, 0, 0},
                right, new double[]{1, 2, 3, 4},
                cotangent, new double[]{Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
                        Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY});
        assertArrayEquals(new double[]{Double.NaN, Double.NaN, Double.NaN, Double.NaN},
                TensorEvaluator.evaluate(gradients.get(right), bindings));
    }

    private record ContractCase(Shape left, Shape right, List<Integer> leftAxes, List<Integer> rightAxes) {}

    static Stream<ContractCase> contractions() {
        return Stream.of(
                new ContractCase(Shape.of(2, 2, 3), Shape.of(3, 2, 2), List.of(2, 0), List.of(0, 2)),
                new ContractCase(Shape.of(2, 2, 3), Shape.of(3, 2, 2), List.of(0, 2), List.of(2, 0)),
                new ContractCase(Shape.of(2, 2, 3), Shape.of(3, 2, 2), List.of(-1, -3), List.of(-3, -1)),
                new ContractCase(Shape.of(2, 3), Shape.of(3, 2), List.of(1, 0), List.of(0, 1)),
                new ContractCase(Shape.of(2), Shape.of(3), List.of(), List.of()),
                new ContractCase(Shape.scalar(), Shape.scalar(), List.of(), List.of()),
                new ContractCase(Shape.scalar(), Shape.of(3), List.of(), List.of()),
                new ContractCase(Shape.of(2), Shape.scalar(), List.of(), List.of()),
                new ContractCase(Shape.of(2, 0, 3), Shape.of(3, 0, 2), List.of(1, 2), List.of(1, 0)),
                new ContractCase(Shape.of(0, 2, 3), Shape.of(3, 2, 2), List.of(2, 1), List.of(0, 2)),
                new ContractCase(Shape.of(2, 3), Shape.of(3, 0, 2), List.of(1, 0), List.of(0, 2)),
                new ContractCase(Shape.of(0), Shape.of(2), List.of(), List.of()));
    }

    @ParameterizedTest
    @MethodSource("contractions")
    void contractionsHaveFirstSecondAndBothMixedDerivatives(ContractCase example) {
        Tensor left = Tensor.input(DataType.FLOAT64, example.left());
        Tensor right = Tensor.input(DataType.FLOAT64, example.right());
        Tensor product = contract(left, right, example.leftAxes(), example.rightAxes());
        Tensor loss = product.mul(product).sum();
        var first = loss.backward();
        Tensor da = first.get(left);
        Tensor db = first.get(right);
        double[] a = values(example.left());
        double[] b = values(example.right());
        Map<Tensor, double[]> bindings = Map.of(left, a, right, b);
        assertEquals(left.descriptor(), da.descriptor());
        assertEquals(right.descriptor(), db.descriptor());
        assertArrayEquals(finiteDifference(loss, a, bindings), TensorEvaluator.evaluate(da, bindings), 2e-7);
        assertArrayEquals(finiteDifference(loss, b, bindings), TensorEvaluator.evaluate(db, bindings), 2e-7);
        Tensor sumDa = da.sum();
        Tensor sumDb = db.sum();
        var secondA = sumDa.backward();
        var secondB = sumDb.backward();
        assertArrayEquals(finiteDifference(sumDa, a, bindings),
                TensorEvaluator.evaluate(secondA.get(left), bindings), 2e-7);
        assertArrayEquals(finiteDifference(sumDb, b, bindings),
                TensorEvaluator.evaluate(secondB.get(right), bindings), 2e-7);
        assertArrayEquals(finiteDifference(sumDa, b, bindings),
                TensorEvaluator.evaluate(secondA.get(right), bindings), 2e-7);
        assertArrayEquals(finiteDifference(sumDb, a, bindings),
                TensorEvaluator.evaluate(secondB.get(left), bindings), 2e-7);
        assertEquals(left.descriptor(), secondA.get(left).descriptor());
        assertEquals(right.descriptor(), secondB.get(right).descriptor());
        assertEquals(right.descriptor(), secondA.get(right).descriptor());
        assertEquals(left.descriptor(), secondB.get(left).descriptor());
    }

    @ParameterizedTest
    @MethodSource("sharedWeightTypes")
    void arbitraryPairingAndMixedDtypesHaveAnalyticPermutedAdjoints(DataType leftType, DataType rightType) {
        Tensor left = Tensor.input(leftType, Shape.of(2, 2, 2));
        Tensor right = Tensor.input(rightType, Shape.of(2, 3, 2));
        Tensor cotangent = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
        Tensor product = contract(left, right, List.of(2, 0), List.of(0, 2));
        Map<Tensor, double[]> bindings = Map.of(
                left, new double[]{1, 2, 3, 4, 5, 6, 7, 8},
                right, new double[]{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
                cotangent, new double[]{1, 2, 3, 4, 5, 6});
        assertArrayEquals(new double[]{73, 101, 129, 109, 153, 197},
                TensorEvaluator.evaluate(product, bindings));
        var gradients = product.mul(cotangent).sum().backward();
        Tensor da = gradients.get(left);
        Tensor db = gradients.get(right);
        assertEquals(left.descriptor(), da.descriptor());
        assertEquals(right.descriptor(), db.descriptor());
        assertArrayEquals(new double[]{22, 58, 49, 139, 28, 64, 64, 154},
                TensorEvaluator.evaluate(da, bindings));
        assertArrayEquals(new double[]{13, 33, 17, 45, 21, 57, 18, 38, 24, 52, 30, 66},
                TensorEvaluator.evaluate(db, bindings));
        assertArrayEquals(new double[]{5, 5, 7, 7, 9, 9, 5, 5, 7, 7, 9, 9},
                TensorEvaluator.evaluate(da.sum().backward().get(right), bindings));
        assertArrayEquals(new double[]{6, 6, 15, 15, 6, 6, 15, 15},
                TensorEvaluator.evaluate(db.sum().backward().get(left), bindings));
    }

    @Test
    void arbitrarySymbolicPairingPreservesFirstAndHigherAdjointDescriptors() {
        var batch = new DynamicDimension("contractBatch");
        var time = DimensionExpressions.addConstant(new DynamicDimension("contractTime"), 1);
        var channels = new DynamicDimension("contractChannels");
        Tensor left = Tensor.input(DataType.FLOAT16,
                Shape.ofDimensions(batch, new DynamicDimension("leftContractK"), time));
        Tensor right = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(time, channels, new DynamicDimension("rightContractK")));
        Tensor output = contract(left, right, List.of(-1, 1), List.of(0, -1));
        assertEquals(Shape.ofDimensions(batch, channels), output.descriptor().shape());
        var first = output.mul(output).sum().backward();
        Tensor da = first.get(left);
        Tensor db = first.get(right);
        assertEquals(left.descriptor(), da.descriptor());
        assertEquals(right.descriptor(), db.descriptor());
        var secondA = da.sum().backward();
        var secondB = db.sum().backward();
        assertEquals(left.descriptor(), secondA.get(left).descriptor());
        assertEquals(right.descriptor(), secondA.get(right).descriptor());
        assertEquals(left.descriptor(), secondB.get(left).descriptor());
        assertEquals(right.descriptor(), secondB.get(right).descriptor());
    }

    private static Tensor contract(Tensor left, Tensor right,
                                   List<Integer> leftAxes, List<Integer> rightAxes) {
        return new TensorProducer(new LinearOperation.Contract(leftAxes, rightAxes),
                List.of(left, right)).output(0);
    }

    private static double[] filled(Shape shape, double value) {
        double[] result = new double[Math.toIntExact(shape.elementCount())];
        Arrays.fill(result, value);
        return result;
    }

    private static double[] values(Shape shape) {
        double[] result = new double[Math.toIntExact(shape.elementCount())];
        for (int i = 0; i < result.length; i++) {
            result[i] = (i % 7 - 3) * 0.125;
        }
        return result;
    }

    private static double[] finiteDifference(Tensor scalar, double[] varied, Map<Tensor, double[]> bindings) {
        double[] result = new double[varied.length];
        double step = 1e-5;
        for (int i = 0; i < varied.length; i++) {
            double old = varied[i];
            varied[i] = old + step;
            double plus = TensorEvaluator.evaluate(scalar, bindings)[0];
            varied[i] = old - step;
            double minus = TensorEvaluator.evaluate(scalar, bindings)[0];
            varied[i] = old;
            result[i] = (plus - minus) / (2 * step);
        }
        return result;
    }
}
