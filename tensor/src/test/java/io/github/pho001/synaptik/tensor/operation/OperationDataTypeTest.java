package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.BinaryOps;
import io.github.pho001.synaptik.tensor.ops.UnaryOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Arrays;
import java.util.List;
import java.util.Set;
import java.util.function.BinaryOperator;
import java.util.function.UnaryOperator;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

/** The operation eligibility matrix, checked through both Tensor construction and pure inference. */
class OperationDataTypeTest {
    private static final Set<DataType> FLOATING = Set.of(DataType.FLOAT64, DataType.FLOAT32,
            DataType.BFLOAT16, DataType.FLOAT16, DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2);
    private static final Set<DataType> NUMERIC = Set.of(DataType.FLOAT64, DataType.FLOAT32,
            DataType.BFLOAT16, DataType.FLOAT16, DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2,
            DataType.INT32, DataType.INT64);

    static Stream<Arguments> typePairs() {
        return Arrays.stream(DataType.values()).flatMap(left -> Arrays.stream(DataType.values())
                .map(right -> Arguments.of(left, right)));
    }

    @ParameterizedTest
    @MethodSource("typePairs")
    void binaryEligibilityAndPromotionAgreeAcrossAllOrderedTypePairs(DataType leftType, DataType rightType) {
        Tensor left = Tensor.input(leftType, Shape.of(2, 1));
        Tensor right = Tensor.input(rightType, Shape.of(1, 3));
        var descriptors = List.of(left.descriptor(), right.descriptor());
        List<BinaryCase> cases = List.of(
                new BinaryCase(new Operation.Add(), BinaryOps::add, false),
                new BinaryCase(new Operation.Sub(), BinaryOps::sub, false),
                new BinaryCase(new Operation.Mul(), BinaryOps::mul, false),
                new BinaryCase(new Operation.Div(), BinaryOps::div, true));

        for (BinaryCase rule : cases) {
            boolean accepted = rule.floatingOnly()
                    ? FLOATING.contains(leftType) && FLOATING.contains(rightType)
                    : NUMERIC.contains(leftType) && NUMERIC.contains(rightType)
                            && FLOATING.contains(leftType) == FLOATING.contains(rightType);
            if (accepted) {
                var expected = new TensorDescriptor(
                        DataTypePromotion.promoteNumeric(leftType, rightType), Shape.of(2, 3));
                assertEquals(expected, rule.apply().apply(left, right).descriptor(), rule.operation().toString());
                assertEquals(List.of(expected), OperationInference.infer(rule.operation(), descriptors));
            } else {
                var constructionFailure = assertThrows(IllegalArgumentException.class,
                        () -> rule.apply().apply(left, right), rule.operation().toString());
                var inferenceFailure = assertThrows(IllegalArgumentException.class,
                        () -> OperationInference.infer(rule.operation(), descriptors), rule.operation().toString());
                assertEquals(constructionFailure.getMessage(), inferenceFailure.getMessage());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(DataType.class)
    void unaryAndReductionEligibilityUsesTheDeclaredNumericOrFloatingFamily(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(2, 3));
        List<UnaryCase> cases = List.of(
                new UnaryCase(new Operation.Neg(), UnaryOps::neg, NUMERIC, Shape.of(2, 3)),
                new UnaryCase(new Operation.Reciprocal(), UnaryOps::reciprocal, FLOATING, Shape.of(2, 3)),
                new UnaryCase(new Operation.Exp(), UnaryOps::exp, FLOATING, Shape.of(2, 3)),
                new UnaryCase(new Operation.Log(), UnaryOps::log, FLOATING, Shape.of(2, 3)),
                new UnaryCase(new Operation.Sqrt(), UnaryOps::sqrt, FLOATING, Shape.of(2, 3)),
                new UnaryCase(new Operation.Sum(List.of(0), true), x -> x.sum(0, true), NUMERIC, Shape.of(1, 3)),
                new UnaryCase(new Operation.SumToShape(Shape.of(3)), x -> x.sumToShape(Shape.of(3)),
                        NUMERIC, Shape.of(3)));

        for (UnaryCase rule : cases) {
            if (rule.supported().contains(type)) {
                var expected = new TensorDescriptor(type, rule.outputShape());
                assertEquals(expected, rule.apply().apply(input).descriptor(), rule.operation().toString());
                assertEquals(List.of(expected), OperationInference.infer(rule.operation(), List.of(input.descriptor())));
            } else {
                var constructionFailure = assertThrows(IllegalArgumentException.class,
                        () -> rule.apply().apply(input), rule.operation().toString());
                var inferenceFailure = assertThrows(IllegalArgumentException.class,
                        () -> OperationInference.infer(rule.operation(), List.of(input.descriptor())),
                        rule.operation().toString());
                assertEquals(constructionFailure.getMessage(), inferenceFailure.getMessage());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(DataType.class)
    void creationTransformsAndCastsKeepAcceptingAllTypesIncludingBoolean(DataType type) {
        Tensor input = Tensor.input(type, Shape.of(2, 3));
        List<Tensor> expressions = List.of(
                Tensor.full(Shape.of(2, 3), ScalarValue.zero(type)),
                input.reshape(3, 2), input.expand(4, 2, 3),
                input.expandDims(1), input.expandDims(1).squeeze(1));
        for (Tensor expression : expressions) {
            assertEquals(type, expression.descriptor().dataType());
            var producer = expression.provenance().orElseThrow().producer();
            assertEquals(List.of(expression.descriptor()), OperationInference.infer(
                    producer.operation(), producer.inputs().stream().map(Tensor::descriptor).toList()));
        }
        for (DataType target : DataType.values()) {
            var expected = new TensorDescriptor(target, input.descriptor().shape());
            assertEquals(expected, input.cast(target).descriptor());
            assertEquals(List.of(expected), OperationInference.infer(
                    new Operation.Cast(target), List.of(input.descriptor())));
        }
    }

    @Test
    void sharedReductionChecksKeepTypeValidationAheadOfAxisAndShapeValidation() {
        Tensor bool = Tensor.input(DataType.BOOL, Shape.of(2));
        String expected = "input must be a numeric data type, but was BOOL";

        assertEquals(expected, assertThrows(IllegalArgumentException.class, () -> bool.sum(99)).getMessage());
        assertEquals(expected, assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(
                new Operation.Sum(List.of(99), false), List.of(bool.descriptor()))).getMessage());
        assertEquals(expected, assertThrows(IllegalArgumentException.class,
                () -> bool.sumToShape(Shape.of(2, 2))).getMessage());
        assertEquals("axes", assertThrows(NullPointerException.class, () -> bool.sum((int[]) null)).getMessage());
    }

    private record BinaryCase(Operation operation, BinaryOperator<Tensor> apply, boolean floatingOnly) {
    }

    private record UnaryCase(
            Operation operation, UnaryOperator<Tensor> apply, Set<DataType> supported, Shape outputShape) {
    }
}
