package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.io.ByteArrayInputStream;
import java.io.EOFException;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class HostValueTest {
    @Test
    void integerFactoriesPreserveWideValuesAndOwnTheirArrays() {
        long[] original = {Long.MIN_VALUE, 9_007_199_254_740_993L, Long.MAX_VALUE};
        var value = HostValue.longs(Shape.of(3), original);
        original[1] = 0;
        long[] copy = value.toLongArray();
        copy[0] = 0;
        assertArrayEquals(new long[]{Long.MIN_VALUE, 9_007_199_254_740_993L, Long.MAX_VALUE}, value.toLongArray());
        assertArrayEquals(new int[]{Integer.MIN_VALUE, Integer.MAX_VALUE},
                HostValue.ints(Shape.of(2), Integer.MIN_VALUE, Integer.MAX_VALUE).toIntArray());
        assertThrows(IllegalArgumentException.class, value::toDoubleArray);
    }

    @Test
    void stackingPrependsOnlyTheBatchAxisAndPreservesEmptyAndWideValues() {
        var joined = HostValue.stack(List.of(HostValue.longs(Shape.scalar(), Long.MIN_VALUE),
                HostValue.longs(Shape.scalar(), Long.MAX_VALUE)));
        assertEquals(Shape.of(2), joined.descriptor().shape());
        assertArrayEquals(new long[]{Long.MIN_VALUE, Long.MAX_VALUE}, joined.toLongArray());
        var empty = HostValue.floats(Shape.of(0, 3));
        var stacked = HostValue.stack(List.of(empty, empty));
        assertEquals(Shape.of(2, 0, 3), stacked.descriptor().shape());
        assertEquals(0, stacked.data().byteSize());
        assertThrows(IllegalArgumentException.class, () -> HostValue.stack(
                new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 0, 3)), List.of(empty, empty)));
        assertThrows(IllegalArgumentException.class, () -> HostValue.stack(List.of(
                HostValue.floats(Shape.of(2), 1, 2), HostValue.floats(Shape.of(1, 2), 1, 2))));
    }

    @Test
    void publicFactoriesAndAccessorsDoNotExposeMutableStorage() {
        byte[] source = {1, 0};
        var descriptor = new TensorDescriptor(DataType.BOOL, Shape.of(2));
        HostValue value = HostValue.copyOf(descriptor, source);
        source[0] = 0;
        byte[] copy = value.toByteArray();
        copy[1] = 1;
        assertEquals(descriptor, value.descriptor());
        assertArrayEquals(new byte[]{1, 0}, value.toByteArray());
        assertTrue(value.data().isReadOnly());
        assertThrows(IllegalArgumentException.class, () -> value.data().set(ValueLayout.JAVA_BYTE, 0, (byte) 0));
    }

    @Test
    void nativeMemoryIsCopiedAndSurvivesArenaClose() {
        HostValue value;
        try (var arena = Arena.ofConfined()) {
            MemorySegment source = arena.allocate(8);
            source.set(ValueLayout.JAVA_DOUBLE, 0, -3.5);
            value = HostValue.copyOf(new TensorDescriptor(DataType.FLOAT64, Shape.scalar()), source.asReadOnly());
            source.fill((byte) 0);
        }
        assertArrayEquals(new double[]{-3.5}, value.toDoubleArray());
    }

    @Test
    void typedFactoriesCopyAndPreserveSignedZeroAndNanPayloadBits() {
        float[] floats = {-0.0f, Float.intBitsToFloat(0x7fc12345)};
        double[] doubles = {-0.0, Double.longBitsToDouble(0x7ff8123456789abcl)};
        var f32 = HostValue.floats(Shape.of(2), floats);
        var f64 = HostValue.doubles(Shape.of(2), doubles);
        floats[0] = 9;
        doubles[0] = 9;
        assertEquals(0x80000000, Float.floatToRawIntBits(f32.toFloatArray()[0]));
        assertEquals(0x7fc12345, Float.floatToRawIntBits(f32.toFloatArray()[1]));
        assertEquals(0x8000000000000000L, Double.doubleToRawLongBits(f64.toDoubleArray()[0]));
        assertEquals(0x7ff8123456789abcL, Double.doubleToRawLongBits(f64.toDoubleArray()[1]));
        f32.toFloatArray()[0] = 1;
        assertEquals(0x80000000, Float.floatToRawIntBits(f32.toFloatArray()[0]));
        assertThrows(IllegalArgumentException.class, f32::toDoubleArray);
        assertThrows(IllegalArgumentException.class, f64::toFloatArray);
        var f16 = HostValue.copyOf(new TensorDescriptor(DataType.FLOAT16, Shape.scalar()), new byte[2]);
        assertThrows(IllegalArgumentException.class, f16::toFloatArray);
    }

    @Test
    void validatesShapeLengthBooleanEncodingAndArrayCeilingBeforeAllocating() {
        assertThrows(IllegalArgumentException.class, () -> HostValue.floats(Shape.of(2), 1));
        assertThrows(IllegalArgumentException.class, () -> HostValue.copyOf(
                new TensorDescriptor(DataType.BOOL, Shape.of(1)), new byte[]{2}));
        assertThrows(IllegalArgumentException.class, () -> HostValue.copyOf(
                new TensorDescriptor(DataType.BOOL, Shape.of(1)), new byte[]{-1}));
        assertThrows(IllegalArgumentException.class, () -> HostValue.copyOf(
                new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("N"))), new byte[0]));
        assertThrows(IllegalArgumentException.class, () -> HostValue.copyOf(
                new TensorDescriptor(DataType.BOOL, Shape.of(Integer.MAX_VALUE)), new byte[0]));
        assertThrows(ArithmeticException.class, () -> HostValue.copyOf(
                new TensorDescriptor(DataType.FLOAT64, Shape.of(Long.MAX_VALUE)), new byte[0]));
        assertEquals(0, HostValue.floats(Shape.of(Long.MAX_VALUE, 0)).toFloatArray().length);
    }

    @Test
    void closedInputMemoryIsNotRetainedOrSilentlyAccepted() {
        MemorySegment source;
        try (var arena = Arena.ofConfined()) {
            source = arena.allocate(4);
        }
        assertThrows(IllegalStateException.class, () -> HostValue.copyOf(
                new TensorDescriptor(DataType.FLOAT32, Shape.scalar()), source));
    }

    @Test
    void framedStreamReadsPreserveRawLanesWithoutConsumingTheNextValue() throws Exception {
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(2));
        for (var order : List.of(ByteOrder.BIG_ENDIAN, ByteOrder.LITTLE_ENDIAN)) {
            byte[] encoded = ByteBuffer.allocate(17).order(order).putLong(Long.MIN_VALUE)
                    .putLong(0x7ff8000000000042L).put((byte) 23).array();
            var stream = new ByteArrayInputStream(encoded);
            HostValue value = HostValue.readFrom(descriptor, stream, order);
            assertArrayEquals(ByteBuffer.allocate(16).order(ByteOrder.nativeOrder()).putLong(Long.MIN_VALUE)
                    .putLong(0x7ff8000000000042L).array(), value.toByteArray());
            assertEquals(23, stream.read());
        }
    }

    @Test
    void streamReadsRejectTruncationAndNoncanonicalBooleanEncoding() {
        assertThrows(EOFException.class, () -> HostValue.readFrom(
                new TensorDescriptor(DataType.FLOAT16, Shape.of(2)),
                new ByteArrayInputStream(new byte[3]), ByteOrder.BIG_ENDIAN));
        assertThrows(IOException.class, () -> HostValue.readFrom(
                new TensorDescriptor(DataType.BOOL, Shape.of(1)),
                new ByteArrayInputStream(new byte[]{2}), ByteOrder.BIG_ENDIAN));
    }

    @Test
    void backwardResultSnapshotsItsOrderedGradientList() {
        var objective = HostValue.floats(Shape.scalar(), 4);
        var gradient = HostValue.floats(Shape.of(2), 1, 2);
        var source = new ArrayList<>(List.of(gradient));
        var result = new BackwardResult(objective, source);
        source.clear();
        assertArrayEquals(new float[]{4}, result.objective().toFloatArray());
        assertArrayEquals(new float[]{1, 2}, result.gradients().getFirst().toFloatArray());
        assertThrows(UnsupportedOperationException.class, () -> result.gradients().clear());
        assertThrows(IllegalArgumentException.class, () -> new BackwardResult(gradient, List.of()));
    }
}
