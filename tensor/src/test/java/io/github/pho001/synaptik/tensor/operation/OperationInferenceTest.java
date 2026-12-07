package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OperationInferenceTest {
    static Stream<Operation> binaryOperations() {
        return Stream.of(new Operation.Add(), new Operation.Sub(), new Operation.Mul(), new Operation.Div());
    }

    @ParameterizedTest
    @MethodSource("binaryOperations")
    void infersWithoutCreatingTensorsAndMatchesExpressionConstruction(Operation operation) {
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        List<TensorDescriptor> outputs = OperationInference.infer(
                operation, List.of(descriptor, descriptor));
        Tensor x = Tensor.input(descriptor);
        Tensor actual = switch (operation) {
            case Operation.Add() -> x.add(x);
            case Operation.Sub() -> x.sub(x);
            case Operation.Mul() -> x.mul(x);
            case Operation.Div() -> x.div(x);
            default -> throw new AssertionError("Unexpected test operation");
        };

        assertEquals(List.of(actual.descriptor()), outputs);
        assertThrows(UnsupportedOperationException.class, outputs::clear);
    }

    @Test
    void runtimeRankFlowsThroughNativeInference() {
        Shape unranked = Shape.unranked();
        var data = new TensorDescriptor(DataType.FLOAT32, unranked);
        var requested = OperationInference.infer(new IndexOperation.ShapeOf(-3, Integer.MAX_VALUE), List.of(data)).getFirst();
        assertEquals(DataType.INT64, requested.dataType());
        assertEquals(1, requested.shape().rank());
        var extent = assertInstanceOf(ExpressionDimension.class, requested.shape().dimension(0));
        assertInstanceOf(DimensionExpression.Unknown.class, extent.expression());
        for (Operation operation : List.of(new Operation.ReshapeFromShape(unranked, false),
                new Operation.ExpandFromShape(unranked),
                new Operation.ShapeTransformFrom(unranked, Operation.ShapeTransform.TILE),
                new Operation.ReduceWithAxes(unranked, Operation.ReduceKind.SUM, false, true))) {
            assertEquals(List.of(data), OperationInference.infer(operation, List.of(data, requested)));
        }
        assertEquals(List.of(data), OperationInference.infer(
                new Operation.SliceFromBounds(unranked, false, false), List.of(data, requested, requested)));
        assertEquals(List.of(data), OperationInference.infer(
                new Operation.FullFromShape(unranked, ScalarValue.float32(1)), List.of(requested)));
        assertEquals(List.of(data), OperationInference.infer(
                new IndexOperation.Permute(List.of(Integer.MIN_VALUE)), List.of(data)));
        var transposed = OperationInference.infer(new IndexOperation.Permute(List.of(1, 0)), List.of(data)).getFirst();
        assertEquals(2, transposed.shape().rank());
        assertTrue(transposed.shape().knownElementCount().isEmpty());
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(
                new IndexOperation.ShapeOf(-1, Integer.MAX_VALUE), List.of(transposed)));
    }

    @Test
    void controlFlowJoinsBranchRanksAndDefersUnrankedLoopDescriptors() {
        var scalar = Tensor.scalar(ScalarValue.float32(2));
        var vector = Tensor.full(Shape.of(2), ScalarValue.float32(1));
        var predicate = Tensor.input(DataType.BOOL, Shape.scalar());
        var initial = Tensor.scalar(ScalarValue.float32(3));
        var limit = Tensor.scalar(ScalarValue.int64(1));
        var output = RuntimeControlOps.conditional(predicate, List.of(),
                FunctionBody.recomputing(List.of(), List.of(scalar)),
                FunctionBody.recomputing(List.of(), List.of(vector))).getFirst();
        assertSame(Shape.unranked(), output.add(initial).contiguous().sum(-1, false).descriptor().shape());
        assertEquals(Shape.scalar(), output.sum().descriptor().shape());
        assertEquals(Shape.scalar(), output.mean().descriptor().shape());

        var iteration = Tensor.input(DataType.INT64, Shape.scalar());
        var condition = Tensor.input(DataType.BOOL, Shape.scalar());
        var carry = Tensor.input(DataType.FLOAT32, Shape.unranked());
        var body = FunctionBody.recomputing(List.of(iteration, condition, carry), List.of(condition, vector));
        assertSame(Shape.unranked(),
                RuntimeControlOps.loop(limit, predicate, List.of(initial), List.of(), body, true, true)
                        .getFirst().descriptor().shape());
        var unrankedEmission = FunctionBody.recomputing(
                List.of(iteration, condition, carry), List.of(condition, vector, carry));
        var results = RuntimeControlOps.loop(limit, predicate, List.of(initial), List.of(), unrankedEmission, true, true);
        assertEquals(List.of(carry.descriptor(), carry.descriptor()),
                results.stream().map(Tensor::descriptor).toList());
    }

    @ParameterizedTest
    @MethodSource("binaryOperations")
    void rejectsIncorrectBinaryInputCounts(Operation operation) {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());

        for (List<TensorDescriptor> inputs : List.<List<TensorDescriptor>>of(
                List.of(), List.of(descriptor), List.of(descriptor, descriptor, descriptor))) {
            assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(operation, inputs));
        }
    }

    @ParameterizedTest
    @MethodSource("unaryOperations")
    void rejectsIncorrectUnaryInputCounts(Operation operation) {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());

        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(operation, List.of()));
        assertThrows(IllegalArgumentException.class,
                () -> OperationInference.infer(operation, List.of(descriptor, descriptor)));
    }

    static Stream<Operation> unaryOperations() {
        return Stream.of(new Operation.Neg(), new Operation.Reciprocal(),
                new Operation.Exp(), new Operation.Log(), new Operation.Sqrt());
    }

    @Test
    void infersTheFillDescriptorFromParametersAndRejectsExtraInputs() {
        Shape shape = Shape.of(Long.MAX_VALUE, 2);
        var operation = new Operation.Full(shape, ScalarValue.int64(9_007_199_254_740_993L));
        var descriptor = new TensorDescriptor(DataType.INT64, shape);

        assertEquals(List.of(descriptor), OperationInference.infer(operation, List.of()));
        assertThrows(IllegalArgumentException.class,
                () -> OperationInference.infer(operation, List.of(descriptor)));
    }

    @Test
    void rejectsNullParametersAndDescriptors() {
        assertThrows(NullPointerException.class,
                () -> new Operation.Full(null, ScalarValue.float32(1)));
        assertThrows(NullPointerException.class, () -> new Operation.Full(Shape.scalar(), null));
        assertThrows(NullPointerException.class, () -> OperationInference.infer(null, List.of()));
        assertThrows(NullPointerException.class, () -> OperationInference.infer(new Operation.Add(), null));
        assertThrows(NullPointerException.class,
                () -> OperationInference.infer(new Operation.Add(), Arrays.asList(null, null)));
    }

    @Test
    void operationValuesIncludeTheirTypedParameters() {
        var first = new Operation.Full(Shape.of(2, 3), ScalarValue.float32(-0.0f));
        var equal = new Operation.Full(Shape.of(2, 3), ScalarValue.float32(-0.0f));

        assertEquals(first, equal);
        assertEquals(first.hashCode(), equal.hashCode());
        assertNotEquals(first, new Operation.Full(Shape.of(3, 2), ScalarValue.float32(-0.0f)));
        assertNotEquals(first, new Operation.Full(Shape.of(2, 3), ScalarValue.float32(0.0f)));
        assertNotEquals(first, new Operation.Full(Shape.of(2, 3), ScalarValue.float64(-0.0)));
        assertEquals(new Operation.Add(), new Operation.Add());
        assertNotEquals(new Operation.Add(), new Operation.Mul());
    }
}
