package io.github.pho001.synaptik.xla.internal;

import io.github.pho001.synaptik.xla.execution.XlaRuntimeOptions;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;

import static io.github.pho001.synaptik.xla.internal.PjrtAbi.CLIENT_CREATE;
import static io.github.pho001.synaptik.xla.internal.PjrtAbi.NAMED_VALUE;
import static java.lang.foreign.ValueLayout.*;

/** PJRT_NamedValue payloads and all pointees live in the CLIENT_CREATE call's arena. */
final class PjrtClientOptions {
    private PjrtClientOptions() {}

    static void configure(Arena arena, MemorySegment arguments, XlaRuntimeOptions options) {
        int count = switch (options.backend()) {
            case CPU -> 1;
            case METAL -> 6;
            case PLUGIN -> 0;
        };
        if (count == 0) return;
        var values = arena.allocate(NAMED_VALUE.layout, count);
        CLIENT_CREATE.pointer(arguments, "create_options", values);
        CLIENT_CREATE.size(arguments, "num_options", count);
        if (options.backend() == XlaRuntimeOptions.Backend.CPU) {
            var value = named(arena, values, 0, "cpu_device_count", 1, 1);
            value.set(JAVA_LONG, 0, options.cpuDeviceCount());
            return;
        }
        string(arena, values, 0, "platform_name", "METAL");
        string(arena, values, 1, "allocator", options.allocator() == XlaRuntimeOptions.Allocator.PLATFORM ? "platform" : "bfc");
        named(arena, values, 2, "preallocate", 4, 1).set(JAVA_BYTE, 0, (byte) (options.preallocate() ? 1 : 0));
        // The pinned C union member is float, NOT double (PJRT_NamedValue_kFloat).
        named(arena, values, 3, "memory_fraction", 3, 1).set(JAVA_FLOAT, 0, (float) options.memoryFraction());
        named(arena, values, 4, "visible_devices", 2, 1).set(ADDRESS, 0, arena.allocateFrom(JAVA_LONG, 0L));
        named(arena, values, 5, "should_stage_host_to_device_transfers", 4, 1).set(JAVA_BYTE, 0, (byte) 0);
    }

    private static void string(Arena arena, MemorySegment values, int index, String name, String value) {
        var bytes = arena.allocateFrom(value);
        named(arena, values, index, name, 0, bytes.byteSize() - 1).set(ADDRESS, 0, bytes);
    }

    private static MemorySegment named(Arena arena, MemorySegment values, int index, String name, int type, long size) {
        var entry = values.asSlice(index * NAMED_VALUE.layout.byteSize(), NAMED_VALUE.layout);
        entry.set(JAVA_LONG, 0, NAMED_VALUE.structSize);
        var bytes = arena.allocateFrom(name);
        NAMED_VALUE.pointer(entry, "name", bytes);
        NAMED_VALUE.size(entry, "name_size", bytes.byteSize() - 1);
        NAMED_VALUE.integer(entry, "type", type);
        NAMED_VALUE.size(entry, "value_size", size);
        return NAMED_VALUE.field(entry, "value");
    }
}
