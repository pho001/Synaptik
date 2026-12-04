package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.ops.BinaryOps;
import io.github.pho001.synaptik.tensor.ops.UnaryOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.Arrays;
import java.util.List;
import java.util.function.BinaryOperator;
import java.util.function.UnaryOperator;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

/** Adapts the original Model's binary-arithmetic and unary-elementwise construction cases. */
class TensorArithmeticTest {
    static Stream<Arguments> floatingPairs() {
        return Arrays.stream(DataType.values()).filter(DataType::isFloating)
                .flatMap(left -> Arrays.stream(DataType.values()).filter(DataType::isFloating)
                        .map(right -> Arguments.of(left, right)));
    }

    @ParameterizedTest
    @MethodSource("floatingPairs")
    void promotesEveryFloatingPairWithoutInsertingCasts(DataType leftType, DataType rightType) {
        Tensor left = Tensor.input(leftType, Shape.of(2, 1));
        Tensor right = Tensor.input(rightType, Shape.of(1, 3));

        for (Tensor result : List.of(left.sub(right), left.div(right))) {
            var producer = result.provenance().orElseThrow().producer();
            assertEquals(DataTypePromotion.promoteFloating(leftType, rightType), result.descriptor().dataType());
            assertEquals(Shape.of(2, 3), result.descriptor().shape());
            assertSame(left, producer.inputs().get(0));
            assertSame(right, producer.inputs().get(1));
        }
    }

    @Test
    void subtractionAcceptsEveryIntegralWidthPairButDivisionRejectsBeforeBroadcasting() {
        for (DataType leftType : List.of(DataType.INT32, DataType.INT64)) {
            for (DataType rightType : List.of(DataType.INT32, DataType.INT64)) {
                Tensor left = Tensor.input(leftType, Shape.of(2, 1));
                Tensor right = Tensor.input(rightType, Shape.of(1, 3));
                DataType expected = leftType == DataType.INT64 || rightType == DataType.INT64
                        ? DataType.INT64 : DataType.INT32;
                assertEquals(new TensorDescriptor(expected, Shape.of(2, 3)), left.sub(right).descriptor());

                Tensor incompatible = Tensor.input(rightType, Shape.of(4, 3));
                assertEquals("left must be a floating data type, but was " + leftType,
                        assertThrows(IllegalArgumentException.class, () -> left.div(incompatible)).getMessage());
                assertEquals("left must be a floating data type, but was " + leftType,
                        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(
                                new Operation.Div(), List.of(left.descriptor(), incompatible.descriptor()))).getMessage());
            }
        }
    }

    @Test
    void preservesBinaryNullValidationOrder() {
        Tensor bool = Tensor.input(DataType.BOOL, Shape.scalar());
        for (BinaryOperator<Tensor> apply : List.<BinaryOperator<Tensor>>of(BinaryOps::sub, BinaryOps::div)) {
            assertEquals("left", assertThrows(NullPointerException.class, () -> apply.apply(null, null)).getMessage());
            assertEquals("right", assertThrows(NullPointerException.class, () -> apply.apply(bool, null)).getMessage());
        }
    }

    @Test
    void binaryOperationsHandleZeroSymbolicAndHugeBroadcastShapesWithoutCountingElements() {
        var batch = new DynamicDimension("batch");
        List<Shape> shapes = List.of(Shape.of(0, 3), Shape.of(Long.MAX_VALUE, 3),
                Shape.ofDimensions(batch, new StaticDimension(3)));
        Tensor bias = Tensor.input(DataType.FLOAT32, Shape.of(3));
        for (Shape shape : shapes) {
            Tensor input = Tensor.input(DataType.FLOAT32, shape);
            assertEquals(input.descriptor(), input.sub(bias).descriptor());
            assertEquals(input.descriptor(), input.div(bias).descriptor());
            assertEquals(input.descriptor(), bias.sub(input).descriptor());
            assertEquals(input.descriptor(), bias.div(input).descriptor());
        }
        Tensor unknown = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(batch));
        Tensor fixed = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Shape deferred = Shape.ofDimensions(DimensionExpressions.broadcast(batch, new StaticDimension(2)));
        assertEquals(deferred, unknown.sub(fixed).descriptor().shape());
        assertEquals(deferred, unknown.div(fixed).descriptor().shape());
    }

    static Stream<Arguments> unaryOperations() {
        return Stream.of(
                Arguments.of(new Operation.Neg(), (UnaryOperator<Tensor>) Tensor::neg),
                Arguments.of(new Operation.Reciprocal(), (UnaryOperator<Tensor>) Tensor::reciprocal),
                Arguments.of(new Operation.Exp(), (UnaryOperator<Tensor>) Tensor::exp),
                Arguments.of(new Operation.Log(), (UnaryOperator<Tensor>) Tensor::log),
                Arguments.of(new Operation.Sqrt(), (UnaryOperator<Tensor>) Tensor::sqrt),
                Arguments.of(new Operation.Neg(), (UnaryOperator<Tensor>) UnaryOps::neg),
                Arguments.of(new Operation.Reciprocal(), (UnaryOperator<Tensor>) UnaryOps::reciprocal),
                Arguments.of(new Operation.Exp(), (UnaryOperator<Tensor>) UnaryOps::exp),
                Arguments.of(new Operation.Log(), (UnaryOperator<Tensor>) UnaryOps::log),
                Arguments.of(new Operation.Sqrt(), (UnaryOperator<Tensor>) UnaryOps::sqrt));
    }

    @ParameterizedTest
    @MethodSource("unaryOperations")
    void unaryOperationsRetainEachSupportedTypeExactShapeAndCanonicalProvenance(
            Operation operation, UnaryOperator<Tensor> apply) {
        List<Shape> shapes = List.of(Shape.scalar(), Shape.of(2, 0, 4), Shape.of(2, 3),
                Shape.of(Long.MAX_VALUE, 3),
                Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(3)));
        for (DataType type : DataType.values()) {
            if (!type.isFloating() && !(operation instanceof Operation.Neg && type.isIntegral())) {
                continue;
            }
            for (Shape shape : shapes) {
                Tensor input = Tensor.input(type, shape);
                Tensor result = apply.apply(input);
                var provenance = result.provenance().orElseThrow();
                var producer = provenance.producer();
                assertEquals(type, result.descriptor().dataType());
                assertSame(shape, result.descriptor().shape());
                assertEquals(operation, producer.operation());
                assertEquals(List.of(input), producer.inputs());
                assertEquals(0, provenance.outputIndex());
                assertSame(result, producer.output(0));
                assertEquals(List.of(result.descriptor()), OperationInference.infer(operation, List.of(input.descriptor())));
            }
        }
    }

    @ParameterizedTest
    @MethodSource("unaryOperations")
    void unaryOperationsRejectUnsupportedInputsThroughBothConstructionAndInference(
            Operation operation, UnaryOperator<Tensor> apply) {
        for (DataType type : List.of(DataType.BOOL, DataType.INT32, DataType.INT64)) {
            if (operation instanceof Operation.Neg && type.isIntegral()) {
                continue;
            }
            Tensor input = Tensor.input(type, Shape.scalar());
            assertThrows(IllegalArgumentException.class, () -> apply.apply(input));
            assertThrows(IllegalArgumentException.class,
                    () -> OperationInference.infer(operation, List.of(input.descriptor())));
        }
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"INT32", "INT64"})
    void integralNegationRetainsItsWidthAndExactBoundaryConstantsWithoutTrapping(DataType type) {
        List<ScalarValue> constants = type == DataType.INT32
                ? List.of(ScalarValue.int32(Integer.MIN_VALUE), ScalarValue.int32(Integer.MIN_VALUE + 1),
                        ScalarValue.int32(-1), ScalarValue.int32(0), ScalarValue.int32(1),
                        ScalarValue.int32(Integer.MAX_VALUE))
                : List.of(ScalarValue.int64(Long.MIN_VALUE), ScalarValue.int64(Long.MIN_VALUE + 1),
                        ScalarValue.int64(-1), ScalarValue.int64(0), ScalarValue.int64(1),
                        ScalarValue.int64(Long.MAX_VALUE));
        for (ScalarValue value : constants) {
            Tensor input = Tensor.scalar(value);
            Tensor negative = input.neg();
            var producer = negative.provenance().orElseThrow().producer();

            assertEquals(input.descriptor(), negative.descriptor());
            assertEquals(new Operation.Neg(), producer.operation());
            assertEquals(List.of(input), producer.inputs());
            assertEquals(new Operation.Full(Shape.scalar(), value),
                    input.provenance().orElseThrow().producer().operation());
            assertNotSame(input, negative.neg());
            assertNotSame(negative, input.neg());
        }
    }

    @Test
    void unaryOperationsRejectMissingInputs() {
        assertEquals("input", assertThrows(NullPointerException.class, () -> UnaryOps.neg(null)).getMessage());
        assertEquals("input", assertThrows(NullPointerException.class, () -> UnaryOps.reciprocal(null)).getMessage());
        assertEquals("input", assertThrows(NullPointerException.class, () -> UnaryOps.exp(null)).getMessage());
        assertEquals("input", assertThrows(NullPointerException.class, () -> UnaryOps.log(null)).getMessage());
        assertEquals("input", assertThrows(NullPointerException.class, () -> UnaryOps.sqrt(null)).getMessage());
    }

    @Test
    void requestsStayFreshAndDoNotInspectOrCanonicalizeConstantValues() {
        for (double value : new double[] {0.0, -0.0, -1.0, Double.MIN_VALUE,
                Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN}) {
            Tensor input = Tensor.scalar(ScalarValue.float64(value));
            Tensor negative = input.neg();
            Tensor reciprocal = input.reciprocal();
            Tensor difference = input.sub(input);
            Tensor quotient = input.div(input);
            assertNotSame(negative, input.neg());
            assertNotSame(reciprocal, input.reciprocal());
            assertNotSame(input, negative.neg());
            assertNotSame(input, reciprocal.reciprocal());
            for (Tensor result : List.of(negative, reciprocal, difference, quotient,
                    input.exp(), input.log(), input.sqrt())) {
                assertNotSame(input, result);
                assertSame(input, result.provenance().orElseThrow().producer().inputs().getFirst());
            }
            assertEquals(new Operation.Full(Shape.scalar(), ScalarValue.float64(value)),
                    input.provenance().orElseThrow().producer().operation());
            assertTrue(input.provenance().orElseThrow().producer().inputs().isEmpty());
        }
    }
}
