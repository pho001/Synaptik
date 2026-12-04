package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class TensorLinearAlgebraTest {
    @Test
    void vectorMatrixAndBatchProductsRemoveOnlySyntheticAxes() {
        assertEquals(Shape.scalar(), product(Shape.of(3), Shape.of(3)).descriptor().shape());
        assertEquals(Shape.of(2), product(Shape.of(2, 3), Shape.of(3)).descriptor().shape());
        assertEquals(Shape.of(4), product(Shape.of(3), Shape.of(3, 4)).descriptor().shape());
        assertEquals(Shape.of(7, 5, 2, 4),
                product(Shape.of(5, 2, 3), Shape.of(7, 1, 3, 4)).descriptor().shape());
        assertEquals(Shape.of(5, 4), product(Shape.of(3), Shape.of(5, 3, 4)).descriptor().shape());
        assertEquals(Shape.of(5, 2), product(Shape.of(5, 2, 3), Shape.of(3)).descriptor().shape());
    }

    @Test
    void symbolicBatchesRetainReferencesAndDeferredStaticConstraints() {
        var batch = new DynamicDimension("batch");
        var inner = new DynamicDimension("k");
        var four = new StaticDimension(4);
        Tensor left = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(batch, new StaticDimension(2), inner));
        Tensor right = Tensor.input(DataType.FLOAT64,
                Shape.ofDimensions(four, new StaticDimension(3), new StaticDimension(5)));
        Tensor result = left.matmul(right);
        assertSame(four, result.descriptor().shape().dimension(0));
        assertEquals(DataType.FLOAT64, result.descriptor().dataType());
        var other = new DynamicDimension("other");
        Tensor independentBatch = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(other, inner, new StaticDimension(5)));
        assertEquals(Shape.ofDimensions(DimensionExpressions.broadcast(batch, other),
                new StaticDimension(2), new StaticDimension(5)),
                left.matmul(independentBatch).descriptor().shape());
    }

    @Test
    void zeroContractionsPromoteWithoutCountingWholeShapes() {
        Tensor left = Tensor.input(DataType.INT32, Shape.of(Long.MAX_VALUE, 2, 0));
        Tensor right = Tensor.input(DataType.INT64, Shape.of(0, 4));
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(Long.MAX_VALUE, 2, 4)),
                left.matmul(right).descriptor());
        assertThrows(IllegalArgumentException.class,
                () -> left.matmul(Tensor.input(DataType.FLOAT32, Shape.of(0, 4))));
    }

    @Test
    void descriptorInferenceEnforcesRanksContractionsAndArity() {
        var op = new LinearOperation.Matmul();
        var matrix = new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 3));
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(op, List.of(matrix)));
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(op,
                List.of(matrix, new TensorDescriptor(DataType.FLOAT64, Shape.scalar()))));
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(op,
                List.of(matrix, new TensorDescriptor(DataType.FLOAT64, Shape.of(4, 5)))));
        assertThrows(IllegalArgumentException.class,
                () -> product(Shape.of(2, 3, 4), Shape.of(5, 4, 6)));
    }

    @Test
    void linearKeepsOutputFeaturesAndStrictBiasContract() {
        Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(5, 2, 3));
        Tensor weight = Tensor.input(DataType.FLOAT64, Shape.of(4, 3));
        Tensor bias = Tensor.input(DataType.FLOAT32, Shape.of(4));
        assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(5, 2, 4)),
                input.linear(weight, bias).descriptor());
        assertThrows(IllegalArgumentException.class,
                () -> input.linear(weight, Tensor.input(DataType.FLOAT32, Shape.of(1))));
        assertThrows(IllegalArgumentException.class,
                () -> input.linear(Tensor.input(DataType.FLOAT32, Shape.of(2, 4, 3))));
    }

    @Test
    void contractRetainsFreeAxesInInputOrderRegardlessOfPairOrder() {
        var left = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 4, 5));
        var right = new TensorDescriptor(DataType.FLOAT64, Shape.of(4, 7, 2, 11));
        var operation = new LinearOperation.Contract(List.of(-2, 0), List.of(0, -2));
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT64, Shape.of(3, 5, 7, 11))),
                OperationInference.infer(operation, List.of(left, right)));
        assertEquals(OperationInference.infer(operation, List.of(left, right)),
                OperationInference.infer(new LinearOperation.Contract(List.of(0, 2), List.of(2, 0)),
                        List.of(left, right)));
    }

    @Test
    void contractSupportsScalarsOuterProductsAndAllAxes() {
        var scalar = new TensorDescriptor(DataType.FLOAT16, Shape.scalar());
        var matrix = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var none = new LinearOperation.Contract(List.of(), List.of());
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3))),
                OperationInference.infer(none, List.of(scalar, matrix)));
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3))),
                OperationInference.infer(none, List.of(matrix, scalar)));
        assertEquals(List.of(scalar), OperationInference.infer(none, List.of(scalar, scalar)));
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 2, 3))),
                OperationInference.infer(none, List.of(matrix, matrix)));
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.scalar())),
                OperationInference.infer(new LinearOperation.Contract(List.of(1, 0), List.of(0, 1)),
                        List.of(matrix, new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2)))));
    }

    @Test
    void contractPreservesSymbolicFreeDimensionsAndDefersUnknownPairs() {
        var batch = new DynamicDimension("batch");
        var channels = new DynamicDimension("channels");
        var left = new TensorDescriptor(DataType.BFLOAT16,
                Shape.ofDimensions(batch, new DynamicDimension("leftK"), new StaticDimension(2)));
        var right = new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(new StaticDimension(2), channels, new DynamicDimension("rightK")));
        var result = OperationInference.infer(
                new LinearOperation.Contract(List.of(2, 1), List.of(0, 2)), List.of(left, right)).getFirst();
        assertEquals(DataType.FLOAT32, result.dataType());
        assertSame(batch, result.shape().dimension(0));
        assertSame(channels, result.shape().dimension(1));
        assertEquals(Shape.ofDimensions(batch, channels),
                OperationInference.infer(new LinearOperation.Contract(List.of(1, 2), List.of(2, 0)),
                        List.of(left, new TensorDescriptor(DataType.FLOAT32,
                                Shape.ofDimensions(new StaticDimension(2), channels, new StaticDimension(5)))))
                        .getFirst().shape());
    }

    @Test
    void contractAllowsEmptyExtentsWithoutCountingOrCollapsingShapes() {
        var left = new TensorDescriptor(DataType.INT32, Shape.of(Long.MAX_VALUE, 2, 0));
        var right = new TensorDescriptor(DataType.INT64, Shape.of(0, 4));
        assertEquals(List.of(new TensorDescriptor(DataType.INT64, Shape.of(Long.MAX_VALUE, 2, 4))),
                OperationInference.infer(new LinearOperation.Contract(List.of(2), List.of(0)),
                        List.of(left, right)));
        assertEquals(List.of(new TensorDescriptor(DataType.INT64, Shape.of(0, 4))),
                OperationInference.infer(new LinearOperation.Contract(List.of(1), List.of(0)),
                        List.of(new TensorDescriptor(DataType.INT32, Shape.of(0, 3)),
                                new TensorDescriptor(DataType.INT64, Shape.of(3, 4)))));
    }

    @Test
    void contractRejectsInvalidPairsAxesTypesAndArity() {
        var matrix = new TensorDescriptor(DataType.FLOAT64, Shape.of(2, 3));
        assertThrows(IllegalArgumentException.class,
                () -> new LinearOperation.Contract(List.of(0), List.of()));
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(
                new LinearOperation.Contract(List.of(0, -2), List.of(0, 1)), List.of(matrix, matrix)));
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(
                new LinearOperation.Contract(List.of(0, 1), List.of(0, -2)), List.of(matrix, matrix)));
        assertThrows(IndexOutOfBoundsException.class, () -> OperationInference.infer(
                new LinearOperation.Contract(List.of(2), List.of(0)), List.of(matrix, matrix)));
        assertThrows(IndexOutOfBoundsException.class, () -> OperationInference.infer(
                new LinearOperation.Contract(List.of(0), List.of(-3)), List.of(matrix, matrix)));
        assertThrows(IndexOutOfBoundsException.class, () -> OperationInference.infer(
                new LinearOperation.Contract(List.of(0), List.of(0)),
                List.of(new TensorDescriptor(DataType.FLOAT64, Shape.scalar()), matrix)));
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(
                new LinearOperation.Contract(List.of(0), List.of(1)), List.of(matrix, matrix)));
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(
                new LinearOperation.Contract(List.of(), List.of()), List.of(matrix)));
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(
                new LinearOperation.Contract(List.of(), List.of()),
                List.of(matrix, new TensorDescriptor(DataType.INT32, Shape.of(2, 3)))));
        assertThrows(IllegalArgumentException.class, () -> OperationInference.infer(
                new LinearOperation.Contract(List.of(), List.of()),
                List.of(matrix, new TensorDescriptor(DataType.BOOL, Shape.of(2, 3)))));
    }

    @Test
    void contractSnapshotsBothAxisLists() {
        var leftAxes = new ArrayList<>(List.of(-1));
        var rightAxes = new ArrayList<>(List.of(0));
        var operation = new LinearOperation.Contract(leftAxes, rightAxes);
        leftAxes.clear();
        rightAxes.set(0, 1);
        assertEquals(List.of(-1), operation.leftAxes());
        assertEquals(List.of(0), operation.rightAxes());
        assertThrows(UnsupportedOperationException.class, () -> operation.leftAxes().add(0));
        assertThrows(UnsupportedOperationException.class, () -> operation.rightAxes().clear());
    }

    private static Tensor product(Shape left, Shape right) {
        return Tensor.input(DataType.FLOAT64, left).matmul(Tensor.input(DataType.FLOAT64, right));
    }
}
