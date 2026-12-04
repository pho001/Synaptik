package io.github.pho001.synaptik.state;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import java.io.IOException;
import java.io.OutputStream;
import java.lang.WrongThreadException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicReference;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class StateSnapshotTest {
    @Test void detachesCallerArraysAndExposesOnlyReadOnlyBytes() {
        StateSchema schema = schema("weight", DataType.FLOAT8_E4M3, Shape.of(3));
        byte[] source = {(byte) 0xff, (byte) 0x80, 0x7f};
        StateSnapshot snapshot = StateSnapshot.of(schema, Map.of("weight", source));
        source[0] = 0;
        assertArrayEquals(new byte[] {(byte) 0xff, (byte) 0x80, 0x7f}, bytes(snapshot, "weight"));
        assertThrows(IllegalArgumentException.class,
                () -> snapshot.data("weight").set(ValueLayout.JAVA_BYTE, 0, (byte) 0));
        byte[] exported = bytes(snapshot, "weight");
        exported[1] = 0;
        assertEquals((byte) 0x80, snapshot.data("weight").get(ValueLayout.JAVA_BYTE, 1));
    }

    @Test void readsExactPayloadsWithoutRetainingCallerChunksOrAllowingLateWrites() throws IOException {
        var schema = new StateSchema(List.of(entry("weight", DataType.INT64, Shape.of(1)),
                entry("empty", DataType.BOOL, Shape.of(0))));
        var chunk = new byte[] {(byte) 0xfe, 1, 2, 3, 4, 5, 6, (byte) 0xff};
        var retained = new AtomicReference<OutputStream>();
        var snapshot = StateSnapshot.read(schema, (entry, stream) -> {
            if (entry.name().equals("weight")) {
                retained.set(stream);
                stream.write(chunk, 0, 3);
                stream.write(chunk, 3, 5);
            }
        });
        chunk[0] = 0;
        assertThrows(IOException.class, () -> retained.get().write(0));
        assertArrayEquals(new byte[] {(byte) 0xfe, 1, 2, 3, 4, 5, 6, (byte) 0xff}, bytes(snapshot, "weight"));
        assertEquals(0, snapshot.data("empty").byteSize());
    }

    @Test void rejectsShortLongAndNoncanonicalStreamedPayloads() {
        var schema = schema("mask", DataType.BOOL, Shape.of(2));
        assertThrows(IOException.class, () -> StateSnapshot.read(schema, (entry, stream) -> stream.write(1)));
        assertThrows(IOException.class, () -> StateSnapshot.read(schema, (entry, stream) -> {
            assertThrows(IOException.class, () -> stream.write(new byte[] {1, 0, 1}));
            stream.write(new byte[] {1, 0});
        }));
        assertThrows(IllegalArgumentException.class, () -> StateSnapshot.read(schema,
                (entry, stream) -> stream.write(new byte[] {1, 2})));
    }

    @Test void copiesReadOnlyNativeSourcesWithoutRetainingTheirArena() {
        StateSchema schema = schema("rng", DataType.INT64, Shape.scalar());
        StateSnapshot snapshot;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment source = arena.allocate(ValueLayout.JAVA_LONG);
            source.set(ValueLayout.JAVA_LONG, 0, 0x0123456789abcdefL);
            snapshot = StateSnapshot.copyOf(schema, Map.of("rng", source.asReadOnly()));
            source.set(ValueLayout.JAVA_LONG, 0, 0L);
        }
        assertEquals(0x0123456789abcdefL, snapshot.data("rng").get(ValueLayout.JAVA_LONG_UNALIGNED, 0));
    }

    @Test void rejectsInaccessibleSourcesEvenWhenTheirLogicalValueIsEmpty() throws InterruptedException {
        StateSchema schema = schema("empty", DataType.FLOAT64, Shape.of(0));
        Arena arena = Arena.ofConfined();
        MemorySegment source = arena.allocate(1).asSlice(0, 0);
        try {
            var failure = new AtomicReference<Throwable>();
            Thread thread = Thread.ofPlatform().start(() -> {
                try {
                    StateSnapshot.copyOf(schema, Map.of("empty", source));
                } catch (Throwable exception) {
                    failure.set(exception);
                }
            });
            thread.join();
            assertInstanceOf(WrongThreadException.class, failure.get());
        } finally {
            arena.close();
        }
        assertThrows(IllegalStateException.class, () -> StateSnapshot.copyOf(schema, Map.of("empty", source)));
    }

    @Test void requiresExactNamesLengthsAndCanonicalBooleanBytes() {
        StateSchema schema = schema("mask", DataType.BOOL, Shape.of(2));
        assertThrows(IllegalArgumentException.class, () -> StateSnapshot.of(schema, Map.of()));
        assertThrows(IllegalArgumentException.class, () -> StateSnapshot.of(schema, Map.of("other", new byte[2])));
        assertThrows(IllegalArgumentException.class, () -> StateSnapshot.of(schema,
                Map.of("mask", new byte[2], "extra", new byte[0])));
        assertThrows(IllegalArgumentException.class, () -> StateSnapshot.of(schema, Map.of("mask", new byte[1])));
        assertThrows(IllegalArgumentException.class, () -> StateSnapshot.of(schema, Map.of("mask", new byte[] {0, 2})));
        assertThrows(IllegalArgumentException.class, () -> StateSnapshot.copyOf(schema,
                Map.of("mask", MemorySegment.ofArray(new byte[] {1, -1}).asReadOnly())));
        assertArrayEquals(new byte[] {0, 1}, bytes(StateSnapshot.of(schema, Map.of("mask", new byte[] {0, 1})), "mask"));
        StateSchema huge = schema("huge", DataType.FLOAT8_E5M2, Shape.of(Integer.MAX_VALUE));
        var failure = assertThrows(IllegalArgumentException.class,
                () -> StateSnapshot.of(huge, Map.of("huge", new byte[0])));
        assertTrue(failure.getMessage().contains("byte-array ceiling"));
    }

    @Test void canonicalizesDeclarationsWithoutNormalizingUnicodeOrRetainingLists() {
        StateEntry decomposed = entry("layer/e\u0301", DataType.INT32, Shape.scalar());
        StateEntry composed = entry("layer/é", DataType.INT32, Shape.scalar());
        var declarations = new ArrayList<>(List.of(composed, decomposed));
        StateSchema schema = new StateSchema(declarations);
        declarations.clear();
        assertEquals(new StateSchema(List.of(decomposed, composed)), schema);
        assertEquals(new StateSchema(List.of(composed, decomposed)).hashCode(), schema.hashCode());
        assertEquals(List.of(decomposed, composed), schema.entries());
        assertEquals(composed, schema.entry("layer/é"));
        assertEquals(0, schema.indexOf("layer/e\u0301"));
        assertThrows(UnsupportedOperationException.class, () -> schema.entries().clear());
        assertThrows(IllegalArgumentException.class, () -> schema.entry("absent"));
        assertThrows(IllegalArgumentException.class, () -> new StateSchema(List.of(composed, composed)));
        assertTrue(new StateSchema(List.of()).entries().isEmpty());
    }

    @Test void rejectsAmbiguousNamesAndOverflowButAcceptsHugeEmptyShapes() {
        for (String name : List.of("", "/a", "a/", "a//b", ".", "a/..", "a/./b", "a\\b", "a\n", "a\u007f", "\ud800", "\udc00")) {
            assertThrows(IllegalArgumentException.class, () -> entry(name, DataType.INT32, Shape.scalar()), name);
        }
        assertEquals("🧠/weights", entry("🧠/weights", DataType.FLOAT8_E4M3, Shape.scalar()).name());
        assertThrows(IllegalArgumentException.class,
                () -> entry("overflow", DataType.INT32, Shape.of(Long.MAX_VALUE)));
        assertThrows(IllegalArgumentException.class,
                () -> entry("overflow", DataType.FLOAT8_E5M2, Shape.of(Long.MAX_VALUE, 2)));
        assertEquals(0, entry("empty", DataType.FLOAT64, Shape.of(Long.MAX_VALUE, Long.MAX_VALUE, 0)).byteSize());
        assertThrows(IllegalArgumentException.class, () -> entry("dynamic", DataType.INT32,
                Shape.ofDimensions(new DynamicDimension("batch"))));
    }

    private static StateSchema schema(String name, DataType dtype, Shape shape) {
        return new StateSchema(List.of(entry(name, dtype, shape)));
    }

    private static StateEntry entry(String name, DataType dtype, Shape shape) {
        return new StateEntry(name, StateRole.PARAMETER, new TensorDescriptor(dtype, shape));
    }

    private static byte[] bytes(StateSnapshot snapshot, String name) {
        return snapshot.data(name).toArray(ValueLayout.JAVA_BYTE);
    }
}
