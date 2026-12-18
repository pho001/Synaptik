package io.github.pho001.synaptik.artifact.checkpoint;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static org.junit.jupiter.api.Assertions.*;

class CheckpointStreamTest {
    @Test
    void concatenatedCheckpointsPreserveFramingRawBitsAndBorrowedStreams() throws Exception {
        var lowSchema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER,
                new TensorDescriptor(DataType.FLOAT16, Shape.of(2)))));
        byte[] lowBits = ByteBuffer.allocate(4).order(ByteOrder.nativeOrder()).putShort((short) 0x7d23)
                .putShort((short) 0x8000).array();
        var low = StateSnapshot.of(lowSchema, Map.of("weight", lowBits));
        var rngSchema = new StateSchema(List.of(new StateEntry("rng", StateRole.RNG,
                new TensorDescriptor(DataType.INT64, Shape.of(2)))));
        byte[] rngBits = ByteBuffer.allocate(16).order(ByteOrder.nativeOrder())
                .putLong(Long.MIN_VALUE).putLong(Long.MAX_VALUE).array();
        var rng = StateSnapshot.of(rngSchema, Map.of("rng", rngBits));
        var limits = CheckpointLimits.defaults();
        var bytes = new BorrowedOutput();
        var outer = new DataOutputStream(bytes);
        outer.writeInt(0x12345678);
        int begin = bytes.size();
        Checkpoint.writeTo(bytes, low, limits);
        int firstSize = bytes.size() - begin;
        outer.writeInt(0x87654321);
        begin = bytes.size();
        Checkpoint.writeTo(bytes, rng, limits);
        int secondSize = bytes.size() - begin;
        outer.writeInt(0x76543210);

        var input = new BorrowedInput(bytes.toByteArray());
        var framed = new DataInputStream(input);
        assertEquals(0x12345678, framed.readInt());
        StateSnapshot decodedLow = Checkpoint.readFrom(input, firstSize, lowSchema, limits);
        assertArrayEquals(lowBits, decodedLow.data("weight").toArray(JAVA_BYTE));
        assertEquals(0x87654321, framed.readInt());
        StateSnapshot decodedRng = Checkpoint.readFrom(input, secondSize, rngSchema, limits);
        assertArrayEquals(rngBits, decodedRng.data("rng").toArray(JAVA_BYTE));
        assertEquals(0x76543210, framed.readInt());
        assertEquals(-1, input.read());
    }

    @Test
    void encodedSizeAndDigestRejectBeforeAnEmbeddedValueCanBePublished() throws Exception {
        var schema = new StateSchema(List.of(new StateEntry("flag", StateRole.BUFFER,
                new TensorDescriptor(DataType.BOOL, Shape.scalar()))));
        var snapshot = StateSnapshot.of(schema, Map.of("flag", new byte[]{1}));
        var bytes = new ByteArrayOutputStream();
        Checkpoint.writeTo(bytes, snapshot, CheckpointLimits.defaults());
        byte[] encoded = bytes.toByteArray();
        for (long size : new long[]{-1, 47, encoded.length - 1, encoded.length + 1}) {
            assertThrows(IOException.class, () -> Checkpoint.readFrom(new ByteArrayInputStream(encoded),
                    size, schema, CheckpointLimits.defaults()));
        }
        encoded[encoded.length - 33] = 0;
        assertThrows(IOException.class, () -> Checkpoint.readFrom(new ByteArrayInputStream(encoded),
                encoded.length, schema, CheckpointLimits.defaults()));
    }

    @Test
    void schemaPreflightAndWriterAgreeAtTheExactEncodedLimit() throws Exception {
        String name = "váha/λ";
        var schema = new StateSchema(List.of(new StateEntry(name, StateRole.PARAMETER,
                new TensorDescriptor(DataType.FLOAT32, Shape.of(2)))));
        var snapshot = StateSnapshot.of(schema, Map.of(name, new byte[8]));
        var unbounded = new ByteArrayOutputStream();
        Checkpoint.writeTo(unbounded, snapshot, CheckpointLimits.defaults());
        var exact = new CheckpointLimits(1, 1, 16, 8, unbounded.size());
        Checkpoint.requireWritable(schema, exact);
        var fitted = new ByteArrayOutputStream();
        Checkpoint.writeTo(fitted, snapshot, exact);
        assertArrayEquals(unbounded.toByteArray(), fitted.toByteArray());

        var tooSmall = new CheckpointLimits(1, 1, 16, 8, unbounded.size() - 1);
        assertThrows(IOException.class, () -> Checkpoint.requireWritable(schema, tooSmall));
        var rejected = new ByteArrayOutputStream();
        assertThrows(IOException.class, () -> Checkpoint.writeTo(rejected, snapshot, tooSmall));
        assertEquals(0, rejected.size());
    }

    private static final class BorrowedOutput extends ByteArrayOutputStream {
        @Override public void close() { throw new AssertionError("Checkpoint closed caller output"); }
    }

    private static final class BorrowedInput extends ByteArrayInputStream {
        BorrowedInput(byte[] bytes) { super(bytes); }
        @Override public void close() { throw new AssertionError("Checkpoint closed caller input"); }
    }
}
