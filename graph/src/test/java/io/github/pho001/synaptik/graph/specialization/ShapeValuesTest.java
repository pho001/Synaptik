package io.github.pho001.synaptik.graph.specialization;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class ShapeValuesTest {
    @Test void narrowsDescriptorProofOnlyWithARuntimeGuard() {
        var extent = new DynamicDimension("width");
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(extent));
        var actual = RuntimeShapeOps.shape(input);
        var formal = Tensor.input(actual.descriptor());
        var narrowed = formal.cast(DataType.INT32).cast(DataType.INT64);
        var proof = new ShapeValues();
        proof.capture(formal, actual);
        assertEquals(List.of(extent), proof.dimensions(formal));
        assertNull(proof.dimensions(narrowed));
        assertEquals(List.of(extent), proof.dimensions(narrowed, true));
        assertTrue(proof.needsCheck(narrowed));
        var fallback = Shape.ofDimensions(new DynamicDimension("actual"));
        assertEquals(fallback, proof.refineReshapeShape(narrowed, input.descriptor().shape(), true, fallback));
        assertNull(proof.dimensions(Tensor.input(formal.descriptor()), true));
    }

    @Test void neverTurnsAnInvalidNativeGatherIntoAConstant() {
        var extent = new DynamicDimension("width");
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(extent));
        var extents = RuntimeShapeOps.shape(input);
        var proof = new ShapeValues();
        assertEquals(extent, proof.scalar(extents.gather(Tensor.scalar(ScalarValue.int64(0)), 0)).symbolic());
        assertNull(proof.scalar(extents.gather(Tensor.scalar(ScalarValue.int64(-1)), 0)));
    }

    @Test void uniformGatherPreservesShapeProofWithoutFoldingAwayItsIndexCheck() {
        var width = new DynamicDimension("width");
        var source = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(width, new StaticDimension(3)));
        var position = Tensor.input(DataType.INT64, Shape.scalar());
        var zeros = Tensor.full(Shape.of(1), ScalarValue.int64(0));
        var guard = zeros.gather(position, 0);
        var proof = new ShapeValues();
        var guardedShape = RuntimeShapeOps.shape(source).add(guard);
        assertEquals(source.descriptor().shape().dimensions(), proof.dimensions(guardedShape, true));
        assertNull(proof.dimensions(guardedShape));
        assertNull(proof.reshapeSizes(guardedShape));
        var fallback = Shape.ofDimensions(new DynamicDimension("first"), new DynamicDimension("second"));
        assertEquals(source.descriptor().shape(),
                proof.refineReshapeShape(guardedShape, source.descriptor().shape(), true, fallback));
        assertNull(proof.scalar(guardedShape.select(0, 1).cast(DataType.INT32).cast(DataType.INT64)));
        assertNull(proof.scalar(zeros.gather(Tensor.scalar(ScalarValue.int64(1)), 0)));
        var different = Tensor.input(DataType.FLOAT32, Shape.of(3, 7));
        assertNull(proof.scalar(RuntimeShapeOps.shape(different).gather(position, 0)));
    }

    @Test void separatesLiteralReshapeMarkersFromExtents() {
        var request = Tensor.input(DataType.INT64, Shape.of(2));
        var proof = new ShapeValues();
        assertThrows(IllegalArgumentException.class, () -> proof.bind(request, new byte[8]));
        proof.bind(request, ByteBuffer.allocate(16).order(ByteOrder.nativeOrder()).putLong(2).putLong(-1).array());
        assertArrayEquals(new long[]{2, -1}, proof.constants(request));
        var shape = proof.reshapeSizes(request);
        assertEquals(2, shape[0].staticSize().orElseThrow());
        assertNull(shape[1]);
        assertNull(proof.dimensions(request));
    }

    @Test void partialRuntimeReshapeProvesOnlyAxesIndependentOfUnknownLanesAndZeroMarkers() {
        var rows = new DynamicDimension("rows");
        var columns = new DynamicDimension("columns");
        var source = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(rows, columns));
        var unknown = Tensor.input(DataType.INT64, Shape.of(1));
        var fallback = Shape.ofDimensions(new DynamicDimension("first"), new DynamicDimension("second"));
        var proof = new ShapeValues();
        var request = Tensor.concat(0, RuntimeShapeOps.shape(source, 0, 1), unknown);
        assertEquals(Shape.ofDimensions(rows, fallback.dimension(1)),
                proof.refineReshapeShape(request, source.descriptor().shape(), false, fallback));
        var transposed = Tensor.concat(0, RuntimeShapeOps.shape(source, 1, 2), unknown);
        assertEquals(Shape.ofDimensions(columns, fallback.dimension(1)),
                proof.refineReshapeShape(transposed, source.descriptor().shape(), true, fallback));
        assertEquals(fallback, proof.refineReshapeShape(transposed, source.descriptor().shape(), false, fallback));
    }
}
