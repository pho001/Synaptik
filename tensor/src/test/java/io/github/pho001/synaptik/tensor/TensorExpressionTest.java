package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.BinaryOps;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.List;
import java.util.Optional;
import java.util.Set;
import java.util.function.BinaryOperator;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotSame;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class TensorExpressionTest {
    @ParameterizedTest
    @EnumSource(DataType.class)
    void createsTypedConstantsWithoutValueDependencies(DataType dataType) {
        Tensor reference = Tensor.input(dataType, Shape.of(2, 0, 3));
        Tensor zeros = CreationOps.zerosLike(reference);
        Tensor ones = CreationOps.onesLike(reference);
        TensorProducer zeroProducer = zeros.provenance().orElseThrow().producer();
        TensorProducer oneProducer = ones.provenance().orElseThrow().producer();

        assertEquals(reference.descriptor(), zeros.descriptor());
        assertEquals(reference.descriptor(), ones.descriptor());
        assertEquals(new Operation.Full(reference.descriptor().shape(), ScalarValue.zero(dataType)), zeroProducer.operation());
        assertEquals(new Operation.Full(reference.descriptor().shape(), ScalarValue.one(dataType)), oneProducer.operation());
        assertTrue(zeroProducer.inputs().isEmpty());
        assertTrue(oneProducer.inputs().isEmpty());
        assertSame(zeros, zeroProducer.output(0));
        assertSame(ones, oneProducer.output(0));
    }

    @Test
    void rejectsMissingConstantReferences() {
        assertThrows(NullPointerException.class, () -> CreationOps.zerosLike(null));
        assertThrows(NullPointerException.class, () -> CreationOps.onesLike(null));
    }

    @Test
    void rejectsMissingInputMetadata() {
        assertThrows(NullPointerException.class, () -> new TensorDescriptor((DataType) null, Shape.scalar()));
        assertThrows(NullPointerException.class, () -> new TensorDescriptor(DataType.FLOAT32, null));
        assertThrows(NullPointerException.class, () -> Tensor.input(null));
        assertThrows(NullPointerException.class, () -> Tensor.input(null, Shape.scalar()));
        assertThrows(NullPointerException.class, () -> Tensor.input(DataType.FLOAT32, null));
    }

    @Test
    void keepsLogicalNarrowTypeThroughMovementAndSelectionButNotOrdinaryCast() {
        Shape shape = Shape.of(2, 3);
        var descriptor = new TensorDescriptor(NarrowInteger.UINT8, shape);
        assertEquals(DataType.INT32, descriptor.dataType());
        assertThrows(IllegalArgumentException.class, () ->
                new TensorDescriptor(DataType.INT64, shape, Optional.of(NarrowInteger.UINT8)));
        assertThrows(IllegalArgumentException.class, () -> Tensor.input(descriptor).sum());

        var source = Tensor.input(DataType.INT64, shape);
        var narrowed = new TensorProducer(new IndexOperation.NarrowIntegerCast(NarrowInteger.UINT8), List.of(source)).output(0);
        assertEquals(descriptor, narrowed.descriptor());
        var row = narrowed.reshape(Shape.of(3, 2)).select(1, 0);
        var selected = Tensor.where(Tensor.input(DataType.BOOL, Shape.of(3)), row, CreationOps.zerosLike(row));
        assertEquals(descriptor.withShape(Shape.of(3)), selected.descriptor());
        var top = selected.topK(1, 0);
        assertEquals(descriptor.withShape(Shape.of(1)), top.values().descriptor());
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(1)), top.indices().descriptor());
        assertEquals(new TensorDescriptor(DataType.INT32, Shape.of(3)), selected.cast(DataType.INT32).descriptor());
        assertThrows(IllegalArgumentException.class, () -> selected.add(selected));
        assertThrows(IllegalArgumentException.class, () ->
                Tensor.where(Tensor.input(DataType.BOOL, Shape.of(3)), row, row.cast(DataType.INT32)));
    }

    @Test void encodedMovementPreservesLogicalTypeAndRequiresExplicitArithmetic() {
        var fp4 = new TensorDescriptor(EncodedDataType.FLOAT4E2M1, Shape.of(2, 3));
        var value = Tensor.input(fp4);
        var row = value.reshape(Shape.of(3, 2)).select(1, 0);
        var predicate = Tensor.input(DataType.BOOL, Shape.of(3));
        assertEquals(fp4.withShape(Shape.of(3)), Tensor.where(predicate, row, CreationOps.onesLike(row)).descriptor());
        assertThrows(IllegalArgumentException.class, () -> Tensor.where(predicate, row, Tensor.input(DataType.INT32, Shape.of(3))));
        assertThrows(IllegalArgumentException.class, () -> value.add(value));
        assertThrows(IllegalArgumentException.class, () -> new TensorProducer(new Operation.Cast(DataType.INT32), List.of(value)));
        assertThrows(IllegalArgumentException.class, () -> new TensorProducer(new ElementwiseOperation.EqualTo(), List.of(value, value)));

        var u32 = EncodedDataType.UINT32;
        var a = Tensor.input(new TensorDescriptor(u32, Shape.of(2, 1)));
        var b = Tensor.input(new TensorDescriptor(u32, Shape.of(3)));
        var compare = new IndexOperation.UnsignedBinary(u32, IndexOperation.UnsignedKind.LESS);
        assertEquals(new TensorDescriptor(DataType.BOOL, Shape.of(2, 3)),
                new TensorProducer(compare, List.of(a, b)).output(0).descriptor());
        assertThrows(IllegalArgumentException.class, () -> new TensorProducer(compare,
                List.of(a, Tensor.input(new TensorDescriptor(EncodedDataType.UINT64, Shape.of(3))))));
    }

    @Test
    void createsDistinctInputsWithTheSameDescriptor() {
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        Tensor x = Tensor.input(descriptor);
        Tensor y = Tensor.input(descriptor);

        assertEquals(descriptor, x.descriptor());
        assertTrue(x.provenance().isEmpty());
        assertTrue(y.provenance().isEmpty());
        assertEquals(2, Set.of(x, y).size());
    }

    @Test
    void buildsACubicExpressionWithASharedInput() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor y = x.mul(x).mul(x);
        TensorProducer cube = y.provenance().orElseThrow().producer();
        Tensor square = cube.inputs().getFirst();
        TensorProducer squareProducer = square.provenance().orElseThrow().producer();

        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.scalar()), y.descriptor());
        assertEquals(new Operation.Mul(), cube.operation());
        assertEquals(new Operation.Mul(), squareProducer.operation());
        assertSame(x, cube.inputs().get(1));
        assertSame(x, squareProducer.inputs().get(0));
        assertSame(x, squareProducer.inputs().get(1));
        assertSame(y, cube.output(y.provenance().orElseThrow().outputIndex()));
        assertSame(square, squareProducer.output(0));
        assertEquals(y.descriptor(), cube.outputDescriptors().getFirst());
        assertTrue(x.provenance().isEmpty());
    }

    static Stream<Arguments> binaryOperations() {
        return Stream.of(
                Arguments.of(new Operation.Add(), (BinaryOperator<Tensor>) Tensor::add),
                Arguments.of(new Operation.Sub(), (BinaryOperator<Tensor>) Tensor::sub),
                Arguments.of(new Operation.Mul(), (BinaryOperator<Tensor>) Tensor::mul),
                Arguments.of(new Operation.Div(), (BinaryOperator<Tensor>) Tensor::div),
                Arguments.of(new Operation.Add(), (BinaryOperator<Tensor>) BinaryOps::add),
                Arguments.of(new Operation.Sub(), (BinaryOperator<Tensor>) BinaryOps::sub),
                Arguments.of(new Operation.Mul(), (BinaryOperator<Tensor>) BinaryOps::mul),
                Arguments.of(new Operation.Div(), (BinaryOperator<Tensor>) BinaryOps::div));
    }

    @ParameterizedTest
    @MethodSource("binaryOperations")
    void infersMatrixDescriptorsAndRetainsInputOrder(
            Operation operation, BinaryOperator<Tensor> apply) {
        Tensor left = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
        Tensor right = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
        Tensor result = apply.apply(left, right);
        TensorProducer producer = result.provenance().orElseThrow().producer();

        assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 3)), result.descriptor());
        assertEquals(operation, producer.operation());
        assertEquals(2, producer.inputs().size());
        assertSame(left, producer.inputs().get(0));
        assertSame(right, producer.inputs().get(1));
        assertEquals(1, producer.outputs().size());
        assertSame(result, producer.outputs().getFirst());
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = "BOOL", mode = EnumSource.Mode.EXCLUDE)
    void preservesNumericDataTypes(DataType dataType) {
        Tensor x = Tensor.input(dataType, Shape.scalar());

        assertEquals(dataType, x.add(x).descriptor().dataType());
        assertEquals(dataType, x.sub(x).descriptor().dataType());
        assertEquals(dataType, x.mul(x).descriptor().dataType());
    }

    @ParameterizedTest
    @MethodSource("binaryOperations")
    void promotesNumericPrecisionsButRejectsCrossCategoryMixing(Operation operation, BinaryOperator<Tensor> apply) {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor differentPrecision = Tensor.input(DataType.FLOAT64, Shape.scalar());
        Tensor integer = Tensor.input(DataType.INT32, Shape.scalar());

        assertEquals(DataType.FLOAT64, apply.apply(x, differentPrecision).descriptor().dataType());
        assertEquals(DataType.FLOAT64, apply.apply(differentPrecision, x).descriptor().dataType());
        assertThrows(IllegalArgumentException.class, () -> apply.apply(x, integer));
    }

    @ParameterizedTest
    @MethodSource("binaryOperations")
    void rejectsBooleanArithmetic(Operation operation, BinaryOperator<Tensor> apply) {
        Tensor x = Tensor.input(DataType.BOOL, Shape.scalar());

        assertThrows(IllegalArgumentException.class, () -> apply.apply(x, x));
    }

    @ParameterizedTest
    @MethodSource("binaryOperations")
    void broadcastsCompatibleShapesAndRejectsIncompatibleShapes(
            Operation operation, BinaryOperator<Tensor> apply) {
        Tensor matrix = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        Tensor transposed = Tensor.input(DataType.FLOAT32, Shape.of(3, 2));
        Tensor vector = Tensor.input(DataType.FLOAT32, Shape.of(3));
        Tensor scalar = Tensor.input(DataType.FLOAT32, Shape.scalar());

        assertThrows(IllegalArgumentException.class, () -> apply.apply(matrix, transposed));
        assertEquals(matrix.descriptor(), apply.apply(matrix, vector).descriptor());
        assertEquals(matrix.descriptor(), apply.apply(vector, matrix).descriptor());
        assertEquals(matrix.descriptor(), apply.apply(matrix, scalar).descriptor());
        assertEquals(matrix.descriptor(), apply.apply(scalar, matrix).descriptor());
    }

    @ParameterizedTest
    @MethodSource("binaryOperations")
    void rejectsMissingOperands(Operation operation, BinaryOperator<Tensor> apply) {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.scalar());

        assertThrows(NullPointerException.class, () -> apply.apply(null, x));
        assertThrows(NullPointerException.class, () -> apply.apply(x, null));
    }

    @Test
    void retainsEmptyAndVeryLargeShapesSymbolically() {
        Tensor empty = Tensor.input(DataType.FLOAT32, Shape.of(2, 0, 3));
        Tensor large = Tensor.input(DataType.FLOAT32, Shape.of(Long.MAX_VALUE, 2));

        assertEquals(empty.descriptor(), empty.mul(empty).descriptor());
        assertEquals(0, empty.add(empty).descriptor().shape().elementCount());
        assertEquals(large.descriptor(), large.mul(large).descriptor());
        assertEquals(large.descriptor(), large.add(large).descriptor());
    }

    @Test
    void preservesSharedBranchesAndSeparateOperationOccurrences() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor shared = x.mul(x);
        Tensor result = shared.add(shared);
        Tensor repeated = x.mul(x);
        TensorProducer addition = result.provenance().orElseThrow().producer();

        assertSame(shared, addition.inputs().get(0));
        assertSame(shared, addition.inputs().get(1));
        assertNotSame(shared, repeated);
        assertNotSame(shared.provenance().orElseThrow().producer(),
                repeated.provenance().orElseThrow().producer());
    }

    @Test
    void exposesImmutableProducerCollections() {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        Tensor result = x.add(x);
        TensorProducer producer = result.provenance().orElseThrow().producer();

        assertThrows(UnsupportedOperationException.class, () -> producer.inputs().clear());
        assertThrows(UnsupportedOperationException.class, () -> producer.outputDescriptors().clear());
        assertThrows(UnsupportedOperationException.class, () -> producer.outputs().clear());
        assertSame(result, producer.output(0));
    }

    @ParameterizedTest
    @ValueSource(ints = {-1, 1, Integer.MIN_VALUE, Integer.MAX_VALUE})
    void rejectsInvalidOutputPositions(int index) {
        Tensor x = Tensor.input(DataType.FLOAT32, Shape.scalar());
        TensorProducer producer = x.add(x).provenance().orElseThrow().producer();

        assertThrows(IndexOutOfBoundsException.class, () -> new TensorProvenance(producer, index));
        assertThrows(IndexOutOfBoundsException.class, () -> producer.output(index));
    }

    @Test
    void rejectsMissingProducers() {
        assertThrows(NullPointerException.class, () -> new TensorProvenance(null, 0));
    }
}
