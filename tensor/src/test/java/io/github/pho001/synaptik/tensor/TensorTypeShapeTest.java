package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.UnaryOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Optional;
import java.util.function.BinaryOperator;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TensorTypeShapeTest {
    static Stream<BinaryOperator<Tensor>> arithmetic() {
        return Stream.of(Tensor::add, Tensor::mul);
    }

    @ParameterizedTest
    @MethodSource("arithmetic")
    void combinesPromotionAndBroadcastingWithoutInsertingConversionInputs(BinaryOperator<Tensor> apply) {
        Tensor left = Tensor.input(DataType.BFLOAT16, Shape.of(2, 1));
        Tensor right = Tensor.input(DataType.FLOAT16, Shape.of(1, 3));
        Tensor result = apply.apply(left, right);
        TensorProducer producer = result.provenance().orElseThrow().producer();

        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)), result.descriptor());
        assertSame(left, producer.inputs().get(0));
        assertSame(right, producer.inputs().get(1));
        assertTrue(left.provenance().isEmpty());
        assertTrue(right.provenance().isEmpty());
        assertSame(result, producer.output(0));

        Tensor integers = apply.apply(Tensor.input(DataType.INT32, Shape.of(2, 1)),
                Tensor.input(DataType.INT64, Shape.of(1, 3)));
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2, 3)), integers.descriptor());
    }

    @ParameterizedTest
    @MethodSource("arithmetic")
    void preservesNamedAndExactExpressionDimensions(BinaryOperator<Tensor> apply) {
        Dimension batch = new DynamicDimension("batch");
        Dimension width = DimensionExpressions.addConstant(new DynamicDimension("N"), 2);
        Shape shape = Shape.ofDimensions(batch, new StaticDimension(1), width);
        Tensor left = Tensor.input(DataType.FLOAT32, shape);
        Tensor right = Tensor.input(DataType.FLOAT64, Shape.ofDimensions(width));
        Shape result = apply.apply(left, right).descriptor().shape();

        assertEquals(shape, result);
        assertSame(batch, result.dimension(0));
        assertSame(width, result.dimension(-1));
        assertThrows(IllegalStateException.class, result::elementCount);
        assertEquals(Shape.ofDimensions(batch, new StaticDimension(1),
                        DimensionExpressions.broadcast(width, new StaticDimension(7))),
                apply.apply(left, Tensor.input(DataType.FLOAT32, Shape.of(7))).descriptor().shape());
    }

    @ParameterizedTest
    @MethodSource("arithmetic")
    void preservesOnlyProvenUnknownEqualities(BinaryOperator<Tensor> apply) {
        Dimension unknown = DimensionExpressions.unknown(0, Optional.empty());
        Tensor left = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(unknown));
        Tensor same = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(unknown));
        Tensor different = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty())));

        assertSame(unknown, apply.apply(left, same).descriptor().shape().dimension(0));
        assertEquals(left.descriptor(), apply.apply(left,
                Tensor.input(DataType.FLOAT32, Shape.of(1))).descriptor());
        assertEquals(DimensionExpressions.broadcast(unknown, different.descriptor().shape().dimension(0)),
                apply.apply(left, different).descriptor().shape().dimension(0));
    }

    @ParameterizedTest
    @MethodSource("arithmetic")
    void handlesEmptyAndUnrepresentablyLargeShapesSymbolically(BinaryOperator<Tensor> apply) {
        Tensor empty = Tensor.input(DataType.INT32, Shape.of(2, 0, 3));
        Tensor singleton = Tensor.input(DataType.INT64, Shape.of(1, 1, 3));
        Tensor large = Tensor.input(DataType.FLOAT32, Shape.of(Long.MAX_VALUE, 1));
        Tensor columns = Tensor.input(DataType.FLOAT32, Shape.of(1, 2));

        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2, 0, 3)),
                apply.apply(empty, singleton).descriptor());
        Shape huge = apply.apply(large, columns).descriptor().shape();
        assertEquals(Shape.of(Long.MAX_VALUE, 2), huge);
        assertThrows(ArithmeticException.class, huge::elementCount);
    }

    @Test
    void castsEverySourceTargetPairWithCanonicalProvenanceAndTheExactShape() {
        Shape shape = Shape.ofDimensions(new DynamicDimension("N"), new StaticDimension(3));
        for (DataType source : DataType.values()) {
            Tensor input = Tensor.input(source, shape);
            for (DataType target : DataType.values()) {
                Tensor result = input.cast(target);
                TensorProducer producer = result.provenance().orElseThrow().producer();

                assertSame(shape, result.descriptor().shape());
                assertSame(target, result.descriptor().dataType());
                assertEquals(new Operation.Cast(target), producer.operation());
                assertEquals(List.of(input), producer.inputs());
                assertSame(result, producer.output(0));
                assertNotSame(input, result);
                assertEquals(List.of(result.descriptor()),
                        OperationInference.infer(new Operation.Cast(target), List.of(input.descriptor())));
            }
        }
    }

    @Test
    void keepsSameTypeAndChainedCastsExplicit() {
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor first = input.cast(DataType.FLOAT32);
        Tensor second = UnaryOps.cast(input, DataType.FLOAT32);
        Tensor chained = first.cast(DataType.FLOAT64);

        assertNotSame(input, first);
        assertNotSame(first, second);
        assertSame(input, first.provenance().orElseThrow().producer().inputs().getFirst());
        assertSame(first, chained.provenance().orElseThrow().producer().inputs().getFirst());
        assertEquals(new Operation.Cast(DataType.FLOAT64), chained.provenance().orElseThrow().producer().operation());
    }

    @Test
    void rejectsMissingCastParametersAndWrongInputCounts() {
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var operation = new Operation.Cast(DataType.FLOAT64);

        assertThrows(NullPointerException.class, () -> new Operation.Cast(null));
        assertThrows(NullPointerException.class, () -> input.cast(null));
        assertEquals("input", assertThrows(NullPointerException.class,
                () -> UnaryOps.cast(null, null)).getMessage());
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(operation, List.of()));
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(operation,
                List.of(input.descriptor(), input.descriptor())));
    }

    @Test
    void fullAndLikeConstantsRetainSymbolicDimensionsWithoutReadingValues() {
        Shape shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(0));
        Tensor input = Tensor.input(DataType.FLOAT8_E4M3, shape);
        Tensor full = Tensor.full(shape, ScalarValue.int64(Long.MAX_VALUE));

        assertSame(shape, full.descriptor().shape());
        assertEquals(input.descriptor(), CreationOps.zerosLike(input).descriptor());
        assertEquals(input.descriptor(), CreationOps.onesLike(input).descriptor());
        assertTrue(full.provenance().orElseThrow().producer().inputs().isEmpty());
        assertTrue(shape.knownElementCount().isEmpty());
        assertThrows(IllegalStateException.class, shape::elementCount);
    }
}
