package io.github.pho001.synaptik.xla.internal;

import io.github.pho001.synaptik.xla.execution.XlaRuntimeOptions;
import org.junit.jupiter.api.Test;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

import static io.github.pho001.synaptik.xla.internal.PjrtAbi.*;
import static java.lang.foreign.ValueLayout.*;
import static org.junit.jupiter.api.Assertions.*;

class PjrtClientOptionsTest {
    @Test
    void encodesFloatNotDoubleAlongsideByteBooleansAndInt64ListPointers() {
        // A non-exact double makes double bits or a cast through integer fail observably.
        var options = XlaRuntimeOptions.metal().allocator(XlaRuntimeOptions.Allocator.BFC)
                .memoryFraction(0.3).preallocate(true);
        try (var arena = Arena.ofConfined()) {
            var arguments = CLIENT_CREATE.allocate(arena);
            PjrtClientOptions.configure(arena, arguments, options);
            var values = readOptions(arguments);
            assertEquals(6, values.size());
            assertEquals("METAL", string(values.get("platform_name")));
            assertEquals("bfc", string(values.get("allocator")));

            var fraction = values.get("memory_fraction");
            assertScalar(fraction, 3);
            var union = NAMED_VALUE.field(fraction, "value");
            assertEquals(0.3f, union.get(JAVA_FLOAT, 0));
            assertEquals(Float.floatToRawIntBits(0.3f), union.get(JAVA_INT, 0));
            assertEquals(0, union.get(JAVA_INT, 4), "float union tail must remain zero, not hold double bits");

            var preallocate = values.get("preallocate");
            assertScalar(preallocate, 4);
            assertEquals(1, NAMED_VALUE.field(preallocate, "value").get(JAVA_BYTE, 0));
            var staging = values.get("should_stage_host_to_device_transfers");
            assertScalar(staging, 4);
            assertEquals(0, NAMED_VALUE.field(staging, "value").get(JAVA_BYTE, 0));

            var visible = values.get("visible_devices");
            assertScalar(visible, 2);
            assertEquals(0L, NAMED_VALUE.pointer(visible, "value").reinterpret(JAVA_LONG.byteSize()).get(JAVA_LONG, 0));
            assertEquals(56, NAMED_VALUE.layout.byteSize(), "Pinned LP64 PJRT_NamedValue array stride");
            assertEquals(40, NAMED_VALUE.field(fraction, "value").address() - fraction.address());
        }
    }

    @Test
    void preservesTheSmallestPositiveProtocolFraction() {
        try (var arena = Arena.ofConfined()) {
            var args = CLIENT_CREATE.allocate(arena);
            PjrtClientOptions.configure(arena, args, XlaRuntimeOptions.metal()
                    .allocator(XlaRuntimeOptions.Allocator.BFC).memoryFraction(Float.MIN_VALUE));
            var value = readOptions(args).get("memory_fraction");
            assertEquals(Float.MIN_VALUE, NAMED_VALUE.field(value, "value").get(JAVA_FLOAT, 0));
        }
    }

    private static void assertScalar(MemorySegment entry, int type) {
        assertEquals(NAMED_VALUE.structSize, entry.get(JAVA_LONG, 0));
        assertEquals(0L, entry.get(ADDRESS, 8).address());
        assertEquals(type, NAMED_VALUE.integer(entry, "type"));
        assertEquals(1, NAMED_VALUE.size(entry, "value_size"));
    }

    private static String string(MemorySegment entry) {
        assertEquals(0, NAMED_VALUE.integer(entry, "type"));
        return utf8(NAMED_VALUE.pointer(entry, "value"), NAMED_VALUE.size(entry, "value_size"));
    }

    private static Map<String, MemorySegment> readOptions(MemorySegment arguments) {
        long count = CLIENT_CREATE.size(arguments, "num_options");
        var array = CLIENT_CREATE.pointer(arguments, "create_options").reinterpret(count * NAMED_VALUE.layout.byteSize());
        var entries = new HashMap<String, MemorySegment>();
        for (long i = 0; i < count; i++) {
            var entry = array.asSlice(i * NAMED_VALUE.layout.byteSize(), NAMED_VALUE.layout);
            String name = utf8(NAMED_VALUE.pointer(entry, "name"), NAMED_VALUE.size(entry, "name_size"));
            assertNull(entries.put(name, entry), "Duplicate PJRT option " + name);
        }
        return entries;
    }

    private static String utf8(MemorySegment pointer, long size) {
        return new String(pointer.reinterpret(size).toArray(JAVA_BYTE), StandardCharsets.UTF_8);
    }
}
