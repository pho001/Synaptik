package io.github.pho001.synaptik.artifact.checkpoint;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class CheckpointTest {
    @TempDir Path directory;

    @Test void roundTripsEveryRawLogicalTypeAndFrozenWireWithReorderedDeclarations() throws Exception {
        var entries = new ArrayList<StateEntry>();
        var values = new HashMap<String, byte[]>();
        for (DataType dtype : DataType.values()) {
            String name = "模型/" + dtype.name();
            StateRole role = switch (dtype) {
                case INT64 -> StateRole.RNG;
                case BOOL -> StateRole.BUFFER;
                default -> StateRole.PARAMETER;
            };
            entries.add(entry(name, role, dtype, Shape.of(4)));
            values.put(name, rawValues(dtype));
        }
        entries.add(entry("scalar", StateRole.RNG, DataType.INT64, Shape.scalar()));
        values.put("scalar", nativeLanes(8, 0x0123456789abcdefL));
        entries.add(entry("empty", StateRole.BUFFER, DataType.FLOAT64, Shape.of(Long.MAX_VALUE, 0)));
        values.put("empty", new byte[0]);
        entries.add(entry("chunk-boundary", StateRole.BUFFER, DataType.INT64, Shape.of(8193)));
        byte[] acrossChunks = new byte[8193 * 8];
        ByteBuffer lanes = ByteBuffer.wrap(acrossChunks).order(ByteOrder.nativeOrder());
        for (int index = 0; index < 8193; index++) lanes.putLong(0x7ff0000000000001L + index);
        values.put("chunk-boundary", acrossChunks);
        StateSchema schema = new StateSchema(entries);
        StateSnapshot original = StateSnapshot.of(schema, values);
        Path path = directory.resolve("state.bin");
        Checkpoint.save(path, original);
        assertArrayEquals(expectedWire(schema, values), Files.readAllBytes(path));
        Collections.reverse(entries);
        StateSnapshot loaded = Checkpoint.load(path, new StateSchema(entries));
        assertEquals(schema, loaded.schema());
        for (StateEntry entry : schema.entries()) {
            assertArrayEquals(values.get(entry.name()), loaded.data(entry.name()).toArray(java.lang.foreign.ValueLayout.JAVA_BYTE), entry.name());
        }
        Files.delete(path);
        assertArrayEquals(values.get("scalar"), loaded.data("scalar").toArray(java.lang.foreign.ValueLayout.JAVA_BYTE));
    }

    @Test void roundTripsAnEmptySchemaAndAtomicallyReplacesAnExistingCheckpoint() throws Exception {
        StateSchema schema = new StateSchema(List.of());
        Path path = directory.resolve("state.bin");
        Files.writeString(path, "old checkpoint");
        Checkpoint.save(path, StateSnapshot.of(schema, Map.of()));
        assertEquals(schema, Checkpoint.load(path, schema).schema());
        assertArrayEquals(expectedWire(schema, Map.of()), Files.readAllBytes(path));
        try (var children = Files.list(directory)) {
            assertEquals(List.of(path), children.toList());
        }
    }

    @Test void rejectsEveryKindOfSchemaMismatchBeforeImportingValues() throws Exception {
        StateEntry original = entry("weight", StateRole.PARAMETER, DataType.INT32, Shape.of(4));
        StateSchema schema = new StateSchema(List.of(original));
        Path path = directory.resolve("state.bin");
        Checkpoint.save(path, StateSnapshot.of(schema, Map.of("weight", new byte[16])));
        for (StateEntry replacement : List.of(
                entry("other", StateRole.PARAMETER, DataType.INT32, Shape.of(4)),
                entry("weight", StateRole.BUFFER, DataType.INT32, Shape.of(4)),
                entry("weight", StateRole.PARAMETER, DataType.FLOAT32, Shape.of(4)),
                entry("weight", StateRole.PARAMETER, DataType.INT32, Shape.of(2, 2)),
                entry("weight", StateRole.PARAMETER, DataType.INT32, Shape.of(5)))) {
            assertThrows(IOException.class, () -> Checkpoint.load(path, new StateSchema(List.of(replacement))));
        }
        assertThrows(IOException.class, () -> Checkpoint.load(path, new StateSchema(List.of())));

        // A corrupt payload does not obscure incompatible metadata: compatibility is checked first.
        byte[] corrupt = Files.readAllBytes(path);
        corrupt[corrupt.length - 33] ^= 0x7f;
        Files.write(path, corrupt);
        var failure = assertThrows(IOException.class, () -> Checkpoint.load(path,
                new StateSchema(List.of(entry("weight", StateRole.RNG, DataType.INT32, Shape.of(4))))));
        assertTrue(failure.getMessage().contains("schema mismatch"));
    }

    @Test void rejectsCorruptionTruncationTrailingBytesAndUnknownFrozenIds() throws Exception {
        StateSchema schema = oneByteSchema();
        byte[] valid = expectedWire(schema, Map.of("x", new byte[] {1}));
        var corruptions = new ArrayList<byte[]>();
        byte[] magic = valid.clone(); magic[0] ^= 1; corruptions.add(magic);
        byte[] version = valid.clone(); ByteBuffer.wrap(version).putInt(8, 2); corruptions.add(resign(version));
        byte[] role = valid.clone(); ByteBuffer.wrap(role).putInt(21, 99); corruptions.add(resign(role));
        byte[] dtype = valid.clone(); ByteBuffer.wrap(dtype).putInt(25, 99); corruptions.add(resign(dtype));
        byte[] checksum = valid.clone(); checksum[checksum.length - 1] ^= 1; corruptions.add(checksum);
        byte[] payload = valid.clone(); payload[payload.length - 33] ^= 1; corruptions.add(payload);
        corruptions.add(Arrays.copyOf(valid, valid.length + 1));
        Path path = directory.resolve("hostile.bin");
        for (byte[] bytes : corruptions) {
            Files.write(path, bytes);
            assertThrows(IOException.class, () -> Checkpoint.load(path, schema));
        }
        for (int length : new int[] {0, 8, 15, 16, 20, 32, valid.length - 33, valid.length - 1}) {
            Files.write(path, Arrays.copyOf(valid, length));
            assertThrows(IOException.class, () -> Checkpoint.load(path, schema), "truncation at " + length);
        }
        // An attacker can recompute SHA-256; semantic BOOL validation must still reject this.
        byte[] invalidBool = valid.clone(); invalidBool[invalidBool.length - 33] = 2;
        Files.write(path, resign(invalidBool));
        assertThrows(IOException.class, () -> Checkpoint.load(path, schema));
    }

    @Test void rejectsHostileMetadataWithoutAllocatingFromUntrustedLengths() throws Exception {
        StateSchema schema = oneByteSchema();
        byte[] valid = expectedWire(schema, Map.of("x", new byte[] {1}));
        Path path = directory.resolve("hostile.bin");
        // The caller explicitly allows large format limits; file and heap bounds still apply.
        CheckpointLimits permissive = new CheckpointLimits(Integer.MAX_VALUE, Integer.MAX_VALUE,
                Integer.MAX_VALUE, Long.MAX_VALUE, Long.MAX_VALUE);
        for (int offset : new int[] {12, 16, 29}) {
            for (int hostile : new int[] {-1, Integer.MAX_VALUE}) {
                byte[] bytes = valid.clone();
                ByteBuffer.wrap(bytes).putInt(offset, hostile);
                Files.write(path, resign(bytes));
                assertThrows(IOException.class, () -> Checkpoint.load(path, schema, permissive));
            }
        }
        for (long hostile : new long[] {-1, 0, Integer.MAX_VALUE, Long.MAX_VALUE}) {
            byte[] bytes = valid.clone();
            ByteBuffer.wrap(bytes).putLong(33, hostile);
            Files.write(path, resign(bytes));
            assertThrows(IOException.class, () -> Checkpoint.load(path, schema, permissive));
        }
        byte[] malformed = valid.clone(); malformed[20] = (byte) 0xff;
        Files.write(path, resign(malformed));
        assertThrows(IOException.class, () -> Checkpoint.load(path, schema));

        // Duplicate and out-of-order names are forbidden even if registration order differed.
        StateSchema pair = new StateSchema(List.of(
                entry("a", StateRole.BUFFER, DataType.BOOL, Shape.scalar()),
                entry("b", StateRole.BUFFER, DataType.BOOL, Shape.scalar())));
        byte[] pairBytes = expectedWire(pair, Map.of("a", new byte[] {0}, "b", new byte[] {1}));
        pairBytes[45] = 'a';
        Files.write(path, resign(pairBytes));
        assertThrows(IOException.class, () -> Checkpoint.load(path, pair));
        pairBytes[20] = 'z'; pairBytes[45] = 'b';
        Files.write(path, resign(pairBytes));
        assertThrows(IOException.class, () -> Checkpoint.load(path, pair));
    }

    @Test void enforcesEachLimitOnLoadAndPreservesDestinationWhenSaveFails() throws Exception {
        StateSchema schema = new StateSchema(List.of(entry("name", StateRole.PARAMETER, DataType.INT32, Shape.of(2))));
        StateSnapshot snapshot = StateSnapshot.of(schema, Map.of("name", new byte[8]));
        Path path = directory.resolve("state.bin");
        Checkpoint.save(path, snapshot);
        byte[] previous = Files.readAllBytes(path);
        List<CheckpointLimits> limits = List.of(
                new CheckpointLimits(0, 10, 100, 100, 1000),
                new CheckpointLimits(10, 0, 100, 100, 1000),
                new CheckpointLimits(10, 10, 3, 100, 1000),
                new CheckpointLimits(10, 10, 100, 7, 1000),
                new CheckpointLimits(10, 10, 100, 100, previous.length - 1));
        for (CheckpointLimits limit : limits) {
            assertThrows(IOException.class, () -> Checkpoint.load(path, schema, limit));
            assertThrows(IOException.class, () -> Checkpoint.save(path, snapshot, limit));
            assertArrayEquals(previous, Files.readAllBytes(path));
        }
        // A real publication failure after writing the temp file must remove it and preserve target.
        Path occupied = Files.createDirectory(directory.resolve("occupied"));
        Path marker = Files.writeString(occupied.resolve("marker"), "keep");
        assertThrows(IOException.class, () -> Checkpoint.save(occupied, snapshot));
        assertEquals("keep", Files.readString(marker));
        try (var children = Files.list(directory)) {
            assertEquals(2, children.count());
        }
    }

    private static StateSchema oneByteSchema() {
        return new StateSchema(List.of(entry("x", StateRole.BUFFER, DataType.BOOL, Shape.scalar())));
    }

    private static StateEntry entry(String name, StateRole role, DataType dtype, Shape shape) {
        return new StateEntry(name, role, new TensorDescriptor(dtype, shape));
    }

    private static byte[] rawValues(DataType dtype) {
        return switch (dtype) {
            case FLOAT64 -> nativeLanes(8, 0x7ff0000000000001L, 0xfff800000000005aL, Long.MIN_VALUE, 0);
            case FLOAT32 -> nativeLanes(4, 0x7f800001L, 0xffc0005aL, 0x80000000L, 0);
            case BFLOAT16 -> nativeLanes(2, 0x7f81, 0xffc5, 0x8000, 0);
            case FLOAT16 -> nativeLanes(2, 0x7c01, 0xfe05, 0x8000, 0);
            case FLOAT8_E4M3, FLOAT8_E5M2 -> nativeLanes(1, 0x7f, 0xfd, 0x80, 0);
            case INT32 -> nativeLanes(4, 0x01234567, 0x89abcdefL, 0x80000000L, 0xffffffffL);
            case INT64 -> nativeLanes(8, 0x0123456789abcdefL, Long.MIN_VALUE, Long.MAX_VALUE, -1);
            case BOOL -> nativeLanes(1, 0, 1, 1, 0);
        };
    }

    private static byte[] nativeLanes(int width, long... lanes) {
        ByteBuffer bytes = ByteBuffer.allocate(width * lanes.length).order(ByteOrder.nativeOrder());
        for (long lane : lanes) {
            switch (width) {
                case 1 -> bytes.put((byte) lane);
                case 2 -> bytes.putShort((short) lane);
                case 4 -> bytes.putInt((int) lane);
                case 8 -> bytes.putLong(lane);
                default -> throw new AssertionError(width);
            }
        }
        return bytes.array();
    }

    /** Independent frozen-format fixture, deliberately using only raw integer bits. */
    private static byte[] expectedWire(StateSchema schema, Map<String, byte[]> values) throws Exception {
        var body = new ByteArrayOutputStream();
        try (var output = new DataOutputStream(body)) {
            output.write("SYNSTATE".getBytes(StandardCharsets.US_ASCII));
            output.writeInt(1);
            output.writeInt(schema.entries().size());
            for (StateEntry entry : schema.entries()) {
                byte[] name = entry.name().getBytes(StandardCharsets.UTF_8);
                output.writeInt(name.length);
                output.write(name);
                output.writeInt(switch (entry.role()) {
                    case PARAMETER -> 1;
                    case BUFFER -> 2;
                    case RNG -> 3;
                });
                output.writeInt(switch (entry.descriptor().dataType()) {
                    case FLOAT64 -> 1;
                    case FLOAT32 -> 2;
                    case BFLOAT16 -> 3;
                    case FLOAT16 -> 4;
                    case FLOAT8_E4M3 -> 5;
                    case FLOAT8_E5M2 -> 6;
                    case INT32 -> 7;
                    case INT64 -> 8;
                    case BOOL -> 9;
                });
                long[] dimensions = entry.descriptor().shape().toLongArray();
                output.writeInt(dimensions.length);
                for (long dimension : dimensions) output.writeLong(dimension);
                output.writeLong(values.get(entry.name()).length);
            }
            for (StateEntry entry : schema.entries()) {
                byte[] nativeBytes = values.get(entry.name());
                int width = entry.descriptor().dataType().bitWidth() / 8;
                for (int offset = 0; offset < nativeBytes.length; offset += width) {
                    for (int laneByte = 0; laneByte < width; laneByte++) {
                        int source = ByteOrder.nativeOrder() == ByteOrder.BIG_ENDIAN ? laneByte : width - 1 - laneByte;
                        output.writeByte(nativeBytes[offset + source]);
                    }
                }
            }
        }
        byte[] bytes = body.toByteArray();
        byte[] result = Arrays.copyOf(bytes, bytes.length + 32);
        System.arraycopy(MessageDigest.getInstance("SHA-256").digest(bytes), 0, result, bytes.length, 32);
        return result;
    }

    private static byte[] resign(byte[] bytes) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        digest.update(bytes, 0, bytes.length - 32);
        System.arraycopy(digest.digest(), 0, bytes, bytes.length - 32, 32);
        return bytes;
    }
}
