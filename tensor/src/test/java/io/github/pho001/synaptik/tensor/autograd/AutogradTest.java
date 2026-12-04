package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.IdentityHashMap;
import java.util.Map;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;

class AutogradTest {
    @ParameterizedTest
    @ValueSource(doubles = {-3, -1, 0, 0.5, 2, 4})
    void differentiatesACubicRepeatedly(double value) {
        Tensor x = scalar();
        Tensor y = x.mul(x).mul(x);
        Tensor dx = Autograd.grad(y, x);
        Tensor d2x = Autograd.grad(dx, x);
        Tensor d3x = Autograd.grad(d2x, x);
        Tensor d4x = Autograd.grad(d3x, x);

        var inputs = Map.of(x, value);
        assertEquals(value * value * value, evaluate(y, inputs), 1e-12);
        assertEquals(3 * value * value, evaluate(dx, inputs), 1e-12);
        assertEquals(6 * value, evaluate(d2x, inputs), 1e-12);
        assertEquals(6, evaluate(d3x, inputs), 1e-12);
        assertEquals(0, evaluate(d4x, inputs), 1e-12);
        assertEquals(x.descriptor(), dx.descriptor());
        assertEquals(x.descriptor(), d2x.descriptor());
    }

    @Test
    void differentiatesAnInputAndALinearExpression() {
        Tensor x = scalar();
        Tensor identity = Autograd.grad(x, x);
        Tensor sum = x.add(x);
        Tensor dx = Autograd.grad(sum, x);

        assertEquals(1, evaluate(identity, Map.of()));
        assertEquals(2, evaluate(dx, Map.of()));
        assertEquals(0, evaluate(Autograd.grad(dx, x), Map.of()));
    }

    @ParameterizedTest
    @ValueSource(doubles = {-2, 0, 3})
    void accumulatesRepeatedInputsAndSharedBranchesOnce(double value) {
        Tensor x = scalar();
        Tensor square = x.mul(x);
        Tensor y = square.add(square);
        Tensor dx = Autograd.grad(y, x);
        Tensor d2x = Autograd.grad(dx, x);

        assertEquals(4 * value, evaluate(dx, Map.of(x, value)), 1e-12);
        assertEquals(4, evaluate(d2x, Map.of(x, value)), 1e-12);
    }

    @ParameterizedTest
    @CsvSource({"-2, 8, -10", "0, 0, 2", "2, 16, 14"})
    void ordersSharedAncestorsAcrossUnequalPaths(double value, double first, double second) {
        Tensor x = scalar();
        Tensor square = x.mul(x);
        Tensor y = square.add(square.mul(x));
        Tensor dx = Autograd.grad(y, x);

        assertEquals(first, evaluate(dx, Map.of(x, value)), 1e-12);
        assertEquals(second, evaluate(Autograd.grad(dx, x), Map.of(x, value)), 1e-12);
    }

    @Test
    void keepsDistinctInputsSeparateAndSupportsMixedDerivatives() {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        Tensor x = Tensor.input(descriptor);
        Tensor z = Tensor.input(descriptor);
        Tensor y = x.mul(x).add(x.mul(z)).add(z.mul(z));
        Tensor dx = Autograd.grad(y, x);
        Tensor dz = Autograd.grad(y, z);
        var inputs = Map.of(x, 2.0, z, 3.0);

        assertEquals(7, evaluate(dx, inputs));
        assertEquals(8, evaluate(dz, inputs));
        assertEquals(1, evaluate(Autograd.grad(dx, z), inputs));
        assertEquals(1, evaluate(Autograd.grad(dz, x), inputs));
        assertEquals(2, evaluate(Autograd.grad(dx, x), inputs));
        assertEquals(2, evaluate(Autograd.grad(dz, z), inputs));
        assertEquals(19, evaluate(y, inputs));
    }

    @Test
    void differentiatesWithRespectToIntermediateValues() {
        Tensor x = scalar();
        Tensor square = x.mul(x);
        Tensor y = square.mul(square);
        Tensor derivative = Autograd.grad(y, square);

        assertEquals(18, evaluate(derivative, Map.of(x, 3.0)));
        assertEquals(12, evaluate(Autograd.grad(derivative, x), Map.of(x, 3.0)));
        assertEquals(1, evaluate(Autograd.grad(y, y), Map.of()));
    }

    @Test
    void treatsConstantsAsIndependentOfTheirDescriptorReference() {
        Tensor x = scalar();
        Tensor zero = CreationOps.zerosLike(x);
        Tensor one = CreationOps.onesLike(x);
        Tensor zeroDerivative = Autograd.grad(zero, x);
        Tensor oneDerivative = Autograd.grad(one, x);

        assertEquals(0, evaluate(zero, Map.of()));
        assertEquals(1, evaluate(one, Map.of()));
        assertEquals(0, evaluate(zeroDerivative, Map.of()));
        assertEquals(0, evaluate(oneDerivative, Map.of()));
        assertEquals(0, evaluate(Autograd.grad(oneDerivative, x), Map.of()));
        assertEquals(1, evaluate(Autograd.grad(x.add(one), x), Map.of()));
    }

    @ParameterizedTest
    @MethodSource("coefficients")
    void differentiatesExpressionsWithTypedConstantCoefficients(ScalarValue coefficient) {
        Tensor x = Tensor.input(coefficient.dataType(), Shape.scalar());
        Tensor constant = Tensor.scalar(coefficient);
        Tensor y = x.mul(constant).add(constant);
        Tensor dx = Autograd.grad(y, x);

        assertEquals(-12.5, evaluate(y, Map.of(x, 4.0)));
        assertEquals(-2.5, evaluate(dx, Map.of()));
        assertEquals(0, evaluate(Autograd.grad(dx, x), Map.of()));
        assertEquals(0, evaluate(Autograd.grad(constant, x), Map.of()));
        assertEquals(x.descriptor(), dx.descriptor());
    }

    static Stream<ScalarValue> coefficients() {
        return Stream.of(
                ScalarValue.float64(-2.5), ScalarValue.float32(-2.5f),
                ScalarValue.bfloat16(-2.5f), ScalarValue.float16(-2.5f),
                ScalarValue.float8E4m3(-2.5f), ScalarValue.float8E5m2(-2.5f));
    }

    @Test
    void returnsATypedZeroForAnUnconnectedInput() {
        Tensor x = scalar();
        Tensor other = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor derivative = Autograd.grad(x.mul(x), other);

        assertEquals(other.descriptor(), derivative.descriptor());
        assertEquals(0, evaluate(derivative, Map.of()));
        assertEquals(0, evaluate(Autograd.grad(derivative, other), Map.of()));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"}, mode = EnumSource.Mode.EXCLUDE)
    void preservesFloatingDescriptors(DataType dataType) {
        Tensor x = Tensor.input(dataType, Shape.scalar());
        Tensor derivative = Autograd.grad(x.mul(x), x);

        assertEquals(x.descriptor(), derivative.descriptor());
        assertEquals(x.descriptor(), Autograd.grad(derivative, x).descriptor());
    }

    static Stream<Arguments> floatingPairs() {
        return Stream.of(DataType.values()).filter(DataType::isFloating).flatMap(source ->
                Stream.of(DataType.values()).filter(DataType::isFloating)
                        .map(target -> Arguments.of(source, target)));
    }

    @ParameterizedTest
    @MethodSource("floatingPairs")
    void normalizesPromotedContributionsToEachInputsType(DataType leftType, DataType rightType) {
        Tensor x = Tensor.input(leftType, Shape.scalar());
        Tensor z = Tensor.input(rightType, Shape.scalar());
        Tensor y = x.mul(z).add(x.mul(x));
        Tensor dx = Autograd.grad(y, x);
        Tensor dz = Autograd.grad(y, z);
        var inputs = Map.of(x, 2.0, z, 3.0);

        assertEquals(x.descriptor(), dx.descriptor());
        assertEquals(z.descriptor(), dz.descriptor());
        assertEquals(7, evaluate(dx, inputs));
        assertEquals(2, evaluate(dz, inputs));
        assertEquals(2, evaluate(Autograd.grad(dx, x), inputs));
        assertEquals(1, evaluate(Autograd.grad(dx, z), inputs));
        assertEquals(1, evaluate(Autograd.grad(dz, x), inputs));
    }

    @ParameterizedTest
    @MethodSource("floatingPairs")
    void differentiatesFloatingCastsRepeatedly(DataType source, DataType target) {
        Tensor x = Tensor.input(source, Shape.scalar());
        Tensor converted = x.cast(target);
        Tensor y = converted.mul(converted);
        Tensor dx = Autograd.grad(y, x);
        Tensor d2x = Autograd.grad(dx, x);

        assertEquals(x.descriptor(), dx.descriptor());
        assertEquals(x.descriptor(), d2x.descriptor());
        assertEquals(6, evaluate(dx, Map.of(x, 3.0)));
        assertEquals(2, evaluate(d2x, Map.of()));
        assertEquals(0, evaluate(Autograd.grad(d2x, x), Map.of()));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"})
    void stopsAtDiscreteCastBoundariesWhileKeepingOtherPaths(DataType discreteType) {
        Tensor x = scalar();
        Tensor converted = x.cast(discreteType).cast(DataType.FLOAT64);
        Tensor repeated = converted.add(converted);
        Tensor y = repeated.add(x.mul(x));

        assertEquals(1, evaluate(converted, Map.of(x, 1.75)));
        assertEquals(0, evaluate(Autograd.grad(repeated, x), Map.of()));
        Tensor dx = Autograd.grad(y, x);
        assertEquals(4, evaluate(dx, Map.of(x, 2.0)));
        assertEquals(2, evaluate(Autograd.grad(dx, x), Map.of()));
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64", "BOOL"})
    void rejectsDiscreteOutputsAndInputs(DataType dataType) {
        Tensor x = scalar();
        Tensor discrete = Tensor.input(dataType, Shape.scalar());

        assertThrows(IllegalArgumentException.class, () -> Autograd.grad(discrete, x));
        assertThrows(IllegalArgumentException.class, () -> Autograd.grad(x, discrete));
    }

    @ParameterizedTest
    @MethodSource("nonScalarShapes")
    void requiresRankZeroOutputButAcceptsNonScalarTargets(Shape shape) {
        Tensor x = scalar();
        Tensor nonScalar = Tensor.input(DataType.FLOAT64, shape);

        assertThrows(IllegalArgumentException.class, () -> Autograd.grad(nonScalar, x));
        assertEquals(nonScalar.descriptor(), Autograd.grad(x, nonScalar).descriptor());
    }

    static Stream<Shape> nonScalarShapes() {
        return Stream.of(Shape.of(1), Shape.of(2, 3), Shape.of(0));
    }

    @Test
    void rejectsMissingValues() {
        Tensor x = scalar();

        assertThrows(NullPointerException.class, () -> Autograd.grad(null, x));
        assertThrows(NullPointerException.class, () -> Autograd.grad(x, null));
    }

    @Test
    void traversesDeepExpressionsWithoutUsingTheCallStack() {
        Tensor x = scalar();
        Tensor y = x;
        for (int index = 0; index < 10_000; index++) {
            y = y.add(x);
        }

        Tensor gradient = Autograd.grad(y, x);

        assertEquals(x.descriptor(), gradient.descriptor());
        assertSame(x, y.provenance().orElseThrow().producer().inputs().get(1));
    }

    private static Tensor scalar() {
        return Tensor.input(DataType.FLOAT64, Shape.scalar());
    }

    private static double evaluate(Tensor tensor, Map<Tensor, Double> inputs) {
        var arrays = new IdentityHashMap<Tensor, double[]>();
        inputs.forEach((input, value) -> arrays.put(input, new double[] {value}));
        return TensorEvaluator.evaluate(tensor, arrays)[0];
    }
}
