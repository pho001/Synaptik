package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ReverseSequenceLoweringTest {
    @Test
    void reversesOnlyEachPrefixAndCopiesOpaquePayloads() {
        // Time precedes batch, with a slice axis in between. Bounds include empty, partial and full prefixes.
        int[] bits = {6, 0x80000000, 1, 7, 8, 0x7f800001, 10, 11, 12, 13, 14, 15,
                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27};
        int[] expected = {6, 17, 24, 7, 20, 27, 10, 11, 18, 13, 14, 21,
                16, 0x80000000, 12, 19, 8, 15, 22, 23, 1, 25, 26, 0x7f800001};
        assertArrayEquals(ints(expected), execute(Shape.of(4, 2, 3), DataType.FLOAT32,
                -1, -3, ints(bits), 0, 3, 4));
        assertArrayEquals(ints(1, 2, 3, 4, 6, 5, 7, 8), execute(Shape.of(2, 4), DataType.INT32,
                0, 1, ints(1, 2, 3, 4, 5, 6, 7, 8), 1, 2));
    }

    @Test
    void validatesLengthsEvenWhenTheDataIsEmpty() {
        assertArrayEquals(new byte[0], execute(Shape.of(0, 4), DataType.INT32, 0, 1, new byte[0]));
        assertArrayEquals(new byte[0], execute(Shape.of(2, 0), DataType.INT32, 0, 1, new byte[0], 0, 0));
        assertInvalidLength(Shape.of(1, 0), new byte[0], 1);
        assertInvalidLength(Shape.of(1, 3, 0), new byte[0], -1);
        assertInvalidLength(Shape.of(1, 3), ints(1, 2, 3), Long.MIN_VALUE);
        assertInvalidLength(Shape.of(1, 3), ints(1, 2, 3), Long.MAX_VALUE);
    }

    private static void assertInvalidLength(Shape shape, byte[] data, long length) {
        var failure = assertThrows(IllegalArgumentException.class,
                () -> execute(shape, DataType.INT32, 0, 1, data, length));
        assertTrue(failure.getMessage().contains("ReverseSequence lengths"), failure::getMessage);
    }

    private static byte[] execute(Shape shape, DataType type, int batchAxis, int timeAxis, byte[] bytes, long... sizes) {
        Tensor data = Tensor.input(type, shape);
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(sizes.length));
        Tensor reversed = new TensorProducer(new IndexOperation.ReverseSequence(batchAxis, timeAxis),
                List.of(data, lengths)).output(0);
        var graph = GraphCapture.capture(CaptureRequest.forward(List.of(reversed)).withInputs(List.of(data, lengths)));
        ByteBuffer buffer = ByteBuffer.allocate(sizes.length * Long.BYTES).order(ByteOrder.nativeOrder());
        for (long size : sizes) buffer.putLong(size);
        return NativeExecution.execute(StableHloLowering.lower(graph), List.of(bytes, buffer.array())).getFirst();
    }

    private static byte[] ints(int... values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * Integer.BYTES).order(ByteOrder.nativeOrder());
        for (int value : values) buffer.putInt(value);
        return buffer.array();
    }
}
