package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Iterator;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class BatchFilesTest {
    @TempDir Path directory;

    @Test void preservesEveryDtypeRawLaneAndUsesCanonicalBigEndian() throws Exception {
        var values = new ArrayList<HostValue>();
        for (DataType type : DataType.values()) {
            values.add(HostValue.copyOf(new TensorDescriptor(type, Shape.of(4)), raw(type)));
        }
        values.add(HostValue.copyOf(new TensorDescriptor(DataType.INT64, Shape.of(0, 7)), new byte[0]));
        var batch = new TrainingBatch(values, 19);
        Path path = directory.resolve("types.batch");
        BatchFiles.save(path, List.of(batch));
        byte[] wire = Files.readAllBytes(path);
        assertEquals(1, ByteBuffer.wrap(wire).getInt(8));
        int headerBytes = 24 + DataType.values().length * 16 + 24;
        assertEquals(0x7ff0000000000001L, ByteBuffer.wrap(wire).getLong(headerBytes + 8));
        try (var source = BatchFiles.open(path)) {
            assertEquals(19, source.examplesPerEpoch());
            assertEquals(values.stream().map(HostValue::descriptor).toList(), source.inputSignatures().getFirst());
            TrainingBatch actual = source.peek();
            assertSame(actual, source.peek());
            assertEquals(0, source.snapshot().position());
            for (int slot = 0; slot < values.size(); slot++) {
                assertArrayEquals(values.get(slot).toByteArray(), actual.inputs().get(slot).toByteArray());
            }
            assertEquals(19, actual.examples());
            assertThrows(UnsupportedOperationException.class, () -> actual.inputs().clear());
            source.advance();
            assertNull(source.peek());
            assertNull(source.peek());
            assertEquals(1, source.snapshot().position());
            assertThrows(IllegalStateException.class, source::advance);
        }
    }

    @Test void roundTripsNarrowDescriptorsAndRejectsNoncanonicalLanes() throws Exception {
        var descriptor = new TensorDescriptor(NarrowInteger.INT4, Shape.of(2));
        var value = HostValue.copyOf(descriptor, lanes(4, -8, 7));
        var batch = new TrainingBatch(List.of(value), 2);
        var fixed = directory.resolve("narrow-fixed.synbatches");
        var variable = directory.resolve("narrow-variable.synbatches");
        BatchFiles.save(fixed, List.of(batch));
        BatchFiles.writeVariable(variable, 1, List.of(batch));
        for (Path path : List.of(fixed, variable)) {
            try (var source = BatchFiles.open(path)) {
                var result = source.peek().inputs().getFirst();
                assertEquals(descriptor, result.descriptor());
                assertArrayEquals(new int[]{-8, 7}, result.toIntArray());
            }
        }
        assertThrows(IllegalArgumentException.class, () -> HostValue.copyOf(descriptor, lanes(4, -9, 7)));
        byte[] invalid = Files.readAllBytes(fixed);
        ByteBuffer.wrap(invalid).putInt(48, 8);
        resign(invalid, 40, invalid.length - 64, invalid.length - 64);
        resign(invalid, 0, invalid.length - 32, invalid.length - 32);
        Files.write(fixed, invalid);
        assertThrows(IOException.class, () -> BatchFiles.open(fixed));
    }

    @Test void preservesEncodedDtypesAndRejectsNoncanonicalHostAndWireLanes() throws Exception {
        var uint32 = new TensorDescriptor(EncodedDataType.UINT32, Shape.of(2));
        var uint64 = new TensorDescriptor(EncodedDataType.UINT64, Shape.of(2));
        var fp4 = new TensorDescriptor(EncodedDataType.FLOAT4E2M1, Shape.of(2));
        var values = List.of(HostValue.copyOf(uint32, lanes(8, 0xffff_ffffL, 0)),
                HostValue.copyOf(uint64, lanes(8, -1L, Long.MIN_VALUE)),
                HostValue.copyOf(fp4, lanes(4, 15, 8)));
        var fixed = directory.resolve("encoded-fixed.synbatches");
        var variable = directory.resolve("encoded-variable.synbatches");
        var batch = new TrainingBatch(values, 2);
        BatchFiles.save(fixed, List.of(batch));
        BatchFiles.writeVariable(variable, 1, List.of(batch));
        for (var path : List.of(fixed, variable)) {
            try (var source = BatchFiles.open(path)) {
                assertEquals(List.of(uint32, uint64, fp4), source.inputSignatures().getFirst());
                for (int i = 0; i < values.size(); i++) {
                    var restored = source.peek().inputs().get(i);
                    assertEquals(values.get(i).descriptor(), restored.descriptor());
                    assertArrayEquals(values.get(i).toByteArray(), restored.toByteArray());
                }
            }
        }
        assertThrows(IllegalArgumentException.class, () -> HostValue.copyOf(uint32, lanes(8, -1, 0)));
        assertThrows(IllegalArgumentException.class, () -> HostValue.copyOf(fp4, lanes(4, 16, 0)));
        assertThrows(IllegalArgumentException.class, () -> HostValue.stack(uint64.withShape(Shape.of(1, 2)),
                List.of(values.getFirst())));
        var wire = Files.readAllBytes(fixed);
        int record = 24 + 3 * 16;
        ByteBuffer.wrap(wire).putLong(record + Long.BYTES, 0x1_0000_0000L);
        resign(wire, record, wire.length - 64, wire.length - 64);
        resign(wire, 0, wire.length - 32, wire.length - 32);
        Files.write(fixed, wire);
        assertThrows(IOException.class, () -> BatchFiles.open(fixed));
    }

    @Test void streamsExactlyOnePassAndAtomicallyRejectsCountsSignaturesAndLimits() throws Exception {
        Path target = directory.resolve("atomic.batch");
        byte[] original = {3, 1, 4};
        Files.write(target, original);
        var descriptor = new TensorDescriptor(DataType.INT64, Shape.scalar());
        var one = new TrainingBatch(List.of(HostValue.copyOf(descriptor, lanes(8, Long.MAX_VALUE))), 1);
        var used = new AtomicBoolean();
        Iterable<TrainingBatch> streamed = () -> {
            assertFalse(used.getAndSet(true), "writer must not pre-scan the iterable");
            return new Iterator<>() {
                int remaining = 257;
                public boolean hasNext() { return remaining > 0; }
                public TrainingBatch next() { remaining--; return one; }
            };
        };
        BatchFiles.write(target, List.of(descriptor), 257, streamed);
        try (var source = BatchFiles.open(target)) {
            assertEquals(257, source.batchesPerEpoch());
            assertEquals(257, source.examplesPerEpoch());
        }
        byte[] valid = Files.readAllBytes(target);
        assertThrows(IOException.class, () -> BatchFiles.write(target, List.of(descriptor), 2, List.of(one)));
        assertArrayEquals(valid, Files.readAllBytes(target));
        assertThrows(IOException.class, () -> BatchFiles.write(target, List.of(descriptor), 1, List.of(one, one)));
        var wrong = new TrainingBatch(List.of(HostValue.doubles(Shape.scalar(), 1)), 1);
        assertThrows(IOException.class, () -> BatchFiles.write(target, List.of(descriptor), 1, List.of(wrong)));
        var small = new BatchFileLimits(10, 1, 1, 1, 8, 8);
        assertThrows(IOException.class, () -> BatchFiles.write(target, List.of(descriptor), 1, List.of(one), small));
        assertArrayEquals(valid, Files.readAllBytes(target));
        try (var files = Files.list(directory)) { assertEquals(List.of(target), files.toList()); }
    }

    @Test void opensLegacyV1BytesWithTheirFixedSignatureAndCursorProvider() throws Exception {
        Path path = directory.resolve("legacy.synbatches");
        var wire = ByteBuffer.allocate(32 + 44 + 32)
                .putLong(0x53594e4241544348L).putInt(1).putLong(1)
                .putInt(1).putInt(7).putInt(0)
                .putLong(2).putInt(Integer.MIN_VALUE);
        byte[] encoded = wire.array();
        resign(encoded, 32, 44, 44);
        resign(encoded, 0, 76, 76);
        Files.write(path, encoded);
        try (var source = BatchFiles.open(path)) {
            var signature = List.of(new TensorDescriptor(DataType.INT32, Shape.scalar()));
            assertEquals(List.of(signature), source.inputSignatures());
            assertEquals("synaptik.fixed-batches.v1.splitmix64.v1", source.snapshot().kind());
            assertBatch(new TrainingBatch(List.of(HostValue.ints(Shape.scalar(), Integer.MIN_VALUE)), 2), source.peek());
            source.advance();
            assertNull(source.peek());
        }
    }

    @Test void streamsAndReopensDistinctSignaturesIncludingScalarsZeroExtentsAndNoInputs() throws Exception {
        Path path = directory.resolve("variable.synbatches");
        var scalar = new TrainingBatch(List.of(HostValue.ints(Shape.scalar(), 9)), 1);
        var matrix = new TrainingBatch(List.of(HostValue.floats(Shape.of(1, 2), 4, -3)), 2);
        var empty = new TrainingBatch(List.of(HostValue.floats(Shape.of(2, 0, 7))), 0);
        var noInputs = new TrainingBatch(List.of(), 3);
        var batches = List.of(scalar, matrix, empty, noInputs, scalar);
        var used = new AtomicBoolean();
        BatchFiles.writeVariable(path, batches.size(), () -> {
            assertFalse(used.getAndSet(true), "writer must not pre-scan the iterable");
            return batches.iterator();
        });
        assertEquals(2, ByteBuffer.wrap(Files.readAllBytes(path)).getInt(8));
        var signatures = List.of(List.of(scalar.inputs().getFirst().descriptor()), List.of(matrix.inputs().getFirst().descriptor()),
                List.of(empty.inputs().getFirst().descriptor()), List.<TensorDescriptor>of());
        try (var source = BatchFiles.open(path)) {
            assertEquals(signatures, source.inputSignatures());
            assertEquals(7, source.examplesPerEpoch());
            assertEquals(batches.size(), source.batchesPerEpoch());
            for (var batch : batches) {
                assertBatch(batch, source.peek());
                assertEquals(signatures, source.inputSignatures());
                source.advance();
            }
            assertNull(source.peek());
            source.nextEpoch();
            assertBatch(scalar, source.peek());
        }
        try (var source = BatchFiles.open(path, 19, true); var restored = BatchFiles.open(path)) {
            source.peek();
            source.advance();
            restored.restore(source.snapshot());
            while (source.peek() != null) {
                assertBatch(source.peek(), restored.peek());
                source.advance();
                restored.advance();
            }
            assertNull(restored.peek());
        }
    }

    @Test void rejectsInvalidLaterVariableBatchWithoutReplacingExistingV1File() throws Exception {
        Path path = directory.resolve("atomic-variable.synbatches");
        var first = new TrainingBatch(List.of(HostValue.ints(Shape.scalar(), 17)), 1);
        var overLimit = new TrainingBatch(List.of(HostValue.ints(Shape.of(2), 1, 2)), 2);
        BatchFiles.save(path, List.of(first));
        byte[] original = Files.readAllBytes(path);
        var limits = new BatchFileLimits(4096, 2, 1, 1, 4, 4);
        assertThrows(IOException.class, () -> BatchFiles.writeVariable(path, 2, List.of(first, overLimit), limits));
        assertArrayEquals(original, Files.readAllBytes(path));
        try (var source = BatchFiles.open(path)) {
            assertEquals(List.of(List.of(first.inputs().getFirst().descriptor())), source.inputSignatures());
            assertBatch(first, source.peek());
        }
        try (var files = Files.list(directory)) { assertEquals(List.of(path), files.toList()); }
    }

    @Test void validatesVariableDescriptorsAndRecordChecksumsBeforeAndAfterOpen() throws Exception {
        Path path = directory.resolve("corrupt-variable.synbatches");
        var first = new TrainingBatch(List.of(HostValue.ints(Shape.scalar(), 8)), 1);
        var second = new TrainingBatch(List.of(HostValue.ints(Shape.of(0, 7))), 0);
        BatchFiles.writeVariable(path, 2, List.of(first, second));
        byte[] valid = Files.readAllBytes(path);
        assertThrows(IOException.class, () -> BatchFiles.open(path, new BatchFileLimits(4096, 2, 1, 1, 4, 4)));
        try (var source = BatchFiles.open(path)) {
            assertBatch(first, source.peek());
            source.advance();
            byte[] changed = valid.clone();
            // Change an extent of the second record without changing its zero payload length.
            changed[20 + (8 + 4 + 8 + 4 + 32) + (8 + 4 + 8 + 8) + 7] ^= 1;
            Files.write(path, changed);
            assertThrows(IOException.class, source::peek);
            assertEquals(1, source.snapshot().position());
        }
        assertThrows(IOException.class, () -> BatchFiles.open(path));
    }

    @Test void sourceCursorRestoresShuffleSeedEpochAndEofWithoutPathIdentity() throws Exception {
        Path path = directory.resolve("first.batch");
        BatchFiles.save(path, numbered(31));
        Path copy = directory.resolve("copy.batch");
        Files.copy(path, copy);
        try (var source = BatchFiles.open(path, -123, true); var restored = BatchFiles.open(copy, 999, false)) {
            assertThrows(IllegalStateException.class, source::nextEpoch);
            for (int epoch = 0; epoch < 4; epoch++) {
                for (int position = 0; position < 31; position++) {
                    if (position == 9) restored.restore(source.snapshot());
                    if (position >= 9) {
                        assertBatch(source.peek(), restored.peek());
                        restored.advance();
                    }
                    source.peek();
                    source.advance();
                }
                BatchSourceState eof = source.snapshot();
                restored.restore(eof);
                assertEquals(eof, restored.snapshot());
                assertNull(restored.peek());
                source.nextEpoch();
                restored.nextEpoch();
                assertEquals(source.snapshot(), restored.snapshot());
                assertBatch(source.peek(), restored.peek());
            }
        }
        try (var source = BatchFiles.open(path, -123, true); var same = BatchFiles.open(copy, -123, true)) {
            var seen = new boolean[31];
            for (int position = 0; position < 31; position++) {
                assertBatch(source.peek(), same.peek());
                int value = ByteBuffer.wrap(source.peek().inputs().getFirst().toByteArray()).order(ByteOrder.nativeOrder()).getInt();
                assertFalse(seen[value]);
                seen[value] = true;
                source.advance(); same.advance();
            }
            for (boolean present : seen) assertTrue(present);
        }
    }

    @Test void restoreRejectsWrongContentAndSamplerAtomicallyIncludingCachedPeek() throws Exception {
        Path first = directory.resolve("first.batch"), other = directory.resolve("other.batch");
        BatchFiles.save(first, numbered(7));
        var different = new ArrayList<>(numbered(7));
        var original = different.getFirst();
        different.set(0, new TrainingBatch(List.of(HostValue.copyOf(
                original.inputs().getFirst().descriptor(), lanes(4, 777))), original.examples()));
        BatchFiles.save(other, different);
        try (var source = BatchFiles.open(first, 42, true); var wrong = BatchFiles.open(other)) {
            var before = source.snapshot();
            var peek = source.peek();
            var invalid = new ArrayList<BatchSourceState>();
            invalid.add(wrong.snapshot());
            invalid.add(new BatchSourceState("unknown", before.identity(), 0, 0, before.payload()));
            invalid.add(new BatchSourceState(before.kind(), before.identity(), 0, 8, before.payload()));
            invalid.add(new BatchSourceState(before.kind(), before.identity(), 0, 0, new byte[0]));
            byte[] payload = before.payload(); payload[12] = 2;
            invalid.add(new BatchSourceState(before.kind(), before.identity(), 0, 0, payload));
            for (var state : invalid) {
                assertThrows(IllegalArgumentException.class, () -> source.restore(state));
                assertEquals(before, source.snapshot());
                assertSame(peek, source.peek());
            }
            byte[] independent = before.payload(); independent[0] = 9;
            assertEquals(1, ByteBuffer.wrap(before.payload()).getInt());
            byte[] corrupt = Files.readAllBytes(first); corrupt[corrupt.length - 1] ^= 1;
            Files.write(first, corrupt);
            assertThrows(IllegalArgumentException.class, () -> source.restore(before));
            assertEquals(before, source.snapshot());
            assertSame(peek, source.peek());
        }
    }

    @Test void rejectsCorruptionTruncationTrailingHostileLengthsAndNoncanonicalBooleans() throws Exception {
        Path path = directory.resolve("corrupt.batch");
        var batch = new TrainingBatch(List.of(HostValue.copyOf(
                new TensorDescriptor(DataType.BOOL, Shape.of(2)), new byte[]{0, 1})), 2);
        BatchFiles.save(path, List.of(batch));
        byte[] valid = Files.readAllBytes(path);
        var corruptions = new ArrayList<byte[]>();
        for (int offset : new int[]{0, 8, 24, 28, 40, 48, valid.length - 1}) {
            byte[] corrupt = valid.clone(); corrupt[offset] ^= 0x40; corruptions.add(corrupt);
        }
        for (int length : new int[]{0, 7, 12, 23, 24, 39, 40, 47, valid.length - 33, valid.length - 1}) {
            corruptions.add(Arrays.copyOf(valid, length));
        }
        corruptions.add(Arrays.copyOf(valid, valid.length + 1));
        byte[] bool = valid.clone(); bool[48] = 2;
        resign(bool, 40, bool.length - 64, bool.length - 64);
        resign(bool, 0, bool.length - 32, bool.length - 32);
        corruptions.add(bool);
        byte[] rank = valid.clone(); ByteBuffer.wrap(rank).putInt(28, Integer.MAX_VALUE);
        resign(rank, 0, rank.length - 32, rank.length - 32); corruptions.add(rank);
        for (byte[] corrupt : corruptions) {
            Files.write(path, corrupt);
            assertThrows(IOException.class, () -> BatchFiles.open(path));
        }
        Files.write(path, valid);
        assertThrows(IOException.class, () -> BatchFiles.open(path,
                new BatchFileLimits(valid.length - 1, 10, 10, 10, 100, 100)));
        assertThrows(IOException.class, () -> BatchFiles.open(path,
                new BatchFileLimits(10_000, 10, 10, 10, 1, 100)));
    }

    @Test void detectsChangedCurrentRecordAndAllowsNoInputBatches() throws Exception {
        Path path = directory.resolve("mutable.batch");
        BatchFiles.save(path, numbered(2));
        try (var source = BatchFiles.open(path)) {
            byte[] corrupt = Files.readAllBytes(path); corrupt[48] ^= 1;
            Files.write(path, corrupt);
            assertThrows(IOException.class, source::peek);
            assertEquals(0, source.snapshot().position());
        }
        BatchFiles.write(path, List.of(), 2, List.of(new TrainingBatch(List.of(), 0), new TrainingBatch(List.of(), 3)));
        try (var source = BatchFiles.open(path)) {
            assertEquals(List.of(List.of()), source.inputSignatures());
            assertTrue(source.peek().inputs().isEmpty());
            source.advance();
            assertEquals(3, source.peek().examples());
            assertEquals(3, source.examplesPerEpoch());
        }
        try (var bucket = BatchSources.bucketed(List.of(BatchFiles.open(path)), false, 0)) {
            assertEquals(List.of(List.of()), bucket.inputSignatures());
            assertTrue(bucket.peek().inputs().isEmpty());
            bucket.advance();
            assertEquals(3, bucket.peek().examples());
        }
    }

    private static List<TrainingBatch> numbered(int count) {
        var batches = new ArrayList<TrainingBatch>();
        var descriptor = new TensorDescriptor(DataType.INT32, Shape.scalar());
        for (int index = 0; index < count; index++) batches.add(new TrainingBatch(
                List.of(HostValue.copyOf(descriptor, lanes(4, index))), index));
        return batches;
    }
    private static void assertBatch(TrainingBatch expected, TrainingBatch actual) {
        assertEquals(expected.examples(), actual.examples());
        assertEquals(expected.inputs().size(), actual.inputs().size());
        for (int index = 0; index < expected.inputs().size(); index++) {
            assertEquals(expected.inputs().get(index).descriptor(), actual.inputs().get(index).descriptor());
            assertArrayEquals(expected.inputs().get(index).toByteArray(), actual.inputs().get(index).toByteArray());
        }
    }
    private static byte[] raw(DataType type) {
        return switch (type) {
            case FLOAT64 -> lanes(8, 0x7ff0000000000001L, 0xfff8000000001234L, Long.MIN_VALUE, 1);
            case FLOAT32 -> lanes(4, 0x7f800001L, 0xffc01234L, 0x80000000L, 1);
            case BFLOAT16 -> lanes(2, 0x7f81, 0xffc1, 0x8000, 1);
            case FLOAT16 -> lanes(2, 0x7c01, 0xfe01, 0x8000, 1);
            case FLOAT8_E4M3, FLOAT8_E5M2 -> new byte[]{(byte) 0xff, (byte) 0x80, 1, 0x7f};
            case INT32 -> lanes(4, Integer.MIN_VALUE, Integer.MAX_VALUE, -1, 0);
            case INT64 -> lanes(8, Long.MIN_VALUE, Long.MAX_VALUE, -1, 0);
            case BOOL -> new byte[]{0, 1, 1, 0};
        };
    }
    private static byte[] lanes(int width, long... values) {
        var buffer = ByteBuffer.allocate(width * values.length).order(ByteOrder.nativeOrder());
        for (long value : values) {
            switch (width) {
                case 8 -> buffer.putLong(value); case 4 -> buffer.putInt((int) value);
                case 2 -> buffer.putShort((short) value); default -> throw new AssertionError(width);
            }
        }
        return buffer.array();
    }
    private static void resign(byte[] bytes, int from, int to, int offset) throws Exception {
        MessageDigest digest = MessageDigest.getInstance("SHA-256");
        digest.update(bytes, from, to - from);
        System.arraycopy(digest.digest(), 0, bytes, offset, 32);
    }
}
