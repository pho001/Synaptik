package io.github.pho001.synaptik.xla.internal;

import java.lang.foreign.Arena;
import java.lang.foreign.MemoryLayout;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.Map;

import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

/** LP64/LLP64 layouts from the packaged, SHA-256 pinned pjrt_c_api.h (API 0.116). */
final class PjrtAbi {
    private PjrtAbi() {}

    // Offsets are 40 + 8 * the function's declaration index in PJRT_Api.
    // The 40-byte prefix is size_t, extension pointer, and PJRT_Api_Version.
    enum Function {
        ERROR_DESTROY(40, true), ERROR_MESSAGE(48, true),
        PLUGIN_INITIALIZE(64), EVENT_DESTROY(80), EVENT_AWAIT(104),
        CLIENT_CREATE(120), CLIENT_DESTROY(128), CLIENT_PLATFORM_NAME(136), CLIENT_ADDRESSABLE_DEVICES(168),
        CLIENT_COMPILE(200), CLIENT_BUFFER_FROM_HOST_BUFFER(216),
        DEVICE_DESCRIPTION_ID(224), DEVICE_DESCRIPTION_KIND(248), DEVICE_GET_DESCRIPTION(272),
        EXECUTABLE_DESTROY(360), EXECUTABLE_NUM_OUTPUTS(392),
        EXECUTABLE_OPTIMIZED_PROGRAM(424),
        LOADED_EXECUTABLE_DESTROY(440), LOADED_EXECUTABLE_GET_EXECUTABLE(448),
        LOADED_EXECUTABLE_ADDRESSABLE_DEVICES(456), LOADED_EXECUTABLE_EXECUTE(480),
        BUFFER_DESTROY(504), BUFFER_ELEMENT_TYPE(512), BUFFER_DIMENSIONS(520), BUFFER_DEVICE(560),
        BUFFER_COPY_TO_DEVICE(592), BUFFER_TO_HOST_BUFFER(600), BUFFER_READY_EVENT(616),
        EXECUTABLE_OUTPUT_ELEMENT_TYPES(760), EXECUTABLE_OUTPUT_DIMENSIONS(768),
        EXECUTABLE_GET_COMPILED_MEMORY_STATS(808);

        final long offset;
        final boolean returnsVoid;

        Function(long offset) { this(offset, false); }
        Function(long offset, boolean returnsVoid) {
            this.offset = offset;
            this.returnsVoid = returnsVoid;
        }
    }

    static final Struct EMPTY = args();
    static final Struct HANDLE = args(ADDRESS.withName("handle"));
    static final Struct ERROR_MESSAGE = args(ADDRESS.withName("error"), ADDRESS.withName("message"),
            JAVA_LONG.withName("message_size"));
    static final Struct NAMED_VALUE = args(ADDRESS.withName("name"), JAVA_LONG.withName("name_size"),
            JAVA_INT.withName("type"), MemoryLayout.unionLayout(
                    ADDRESS.withName("string_value"), JAVA_LONG.withName("int64_value"),
                    ADDRESS.withName("int64_array_value"), JAVA_FLOAT.withName("float_value"),
                    JAVA_BYTE.withName("bool_value")).withName("value"), JAVA_LONG.withName("value_size"));
    static final Struct STRING = args(ADDRESS.withName("owner"), ADDRESS.withName("value"), JAVA_LONG.withName("size"));
    static final Struct POINTER = args(ADDRESS.withName("owner"), ADDRESS.withName("value"));
    static final Struct INTEGER = args(ADDRESS.withName("owner"), JAVA_INT.withName("value"));
    static final Struct DIMENSIONS = args(ADDRESS.withName("buffer"), ADDRESS.withName("dims"), JAVA_LONG.withName("rank"));
    static final Struct COPY_TO_DEVICE = args(ADDRESS.withName("buffer"), ADDRESS.withName("device"), ADDRESS.withName("result"));
    static final Struct CLIENT_CREATE = args(ADDRESS.withName("create_options"), JAVA_LONG.withName("num_options"),
            ADDRESS.withName("kv_get_callback"), ADDRESS.withName("kv_get_user_arg"),
            ADDRESS.withName("kv_put_callback"), ADDRESS.withName("kv_put_user_arg"),
            ADDRESS.withName("client"), ADDRESS.withName("kv_try_get_callback"), ADDRESS.withName("kv_try_get_user_arg"));
    static final Struct DEVICES = args(ADDRESS.withName("owner"), ADDRESS.withName("devices"),
            JAVA_LONG.withName("num_devices"));
    static final Struct PROGRAM = args(ADDRESS.withName("code"), JAVA_LONG.withName("code_size"),
            ADDRESS.withName("format"), JAVA_LONG.withName("format_size"));
    static final Struct COMPILE = args(ADDRESS.withName("client"), ADDRESS.withName("program"),
            ADDRESS.withName("compile_options"), JAVA_LONG.withName("compile_options_size"),
            ADDRESS.withName("executable"));
    static final Struct FROM_HOST = args(ADDRESS.withName("client"), ADDRESS.withName("data"),
            JAVA_INT.withName("type"), ADDRESS.withName("dims"), JAVA_LONG.withName("num_dims"),
            ADDRESS.withName("byte_strides"), JAVA_LONG.withName("num_byte_strides"),
            JAVA_INT.withName("host_buffer_semantics"), ADDRESS.withName("device"), ADDRESS.withName("memory"),
            ADDRESS.withName("device_layout"), ADDRESS.withName("done_with_host_buffer"), ADDRESS.withName("buffer"));
    static final Struct GET_EXECUTABLE = args(ADDRESS.withName("loaded_executable"), ADDRESS.withName("executable"));
    static final Struct NUM_OUTPUTS = args(ADDRESS.withName("executable"), JAVA_LONG.withName("num_outputs"));
    static final Struct OPTIMIZED_PROGRAM = args(ADDRESS.withName("executable"), ADDRESS.withName("program"));
    static final Struct COMPILED_MEMORY_STATS = args(ADDRESS.withName("executable"),
            JAVA_LONG.withName("generated_code_size_in_bytes"), JAVA_LONG.withName("argument_size_in_bytes"),
            JAVA_LONG.withName("output_size_in_bytes"), JAVA_LONG.withName("alias_size_in_bytes"),
            JAVA_LONG.withName("temp_size_in_bytes"), JAVA_LONG.withName("host_generated_code_size_in_bytes"),
            JAVA_LONG.withName("host_argument_size_in_bytes"), JAVA_LONG.withName("host_output_size_in_bytes"),
            JAVA_LONG.withName("host_alias_size_in_bytes"), JAVA_LONG.withName("host_temp_size_in_bytes"),
            JAVA_LONG.withName("peak_memory_in_bytes"), JAVA_LONG.withName("total_size_in_bytes"),
            JAVA_LONG.withName("total_allocation_bytes"), JAVA_LONG.withName("indefinite_allocations"),
            JAVA_LONG.withName("peak_unpadded_heap_bytes"));
    static final Struct OUTPUT_TYPES = args(ADDRESS.withName("executable"), ADDRESS.withName("types"),
            JAVA_LONG.withName("num_types"));
    static final Struct OUTPUT_DIMENSIONS = args(ADDRESS.withName("executable"), JAVA_LONG.withName("num_outputs"),
            ADDRESS.withName("dims"), ADDRESS.withName("dim_sizes"));
    static final Struct BUFFER_EVENT = args(ADDRESS.withName("buffer"), ADDRESS.withName("event"));
    static final Struct EXECUTE_OPTIONS = args(ADDRESS.withName("send_callbacks"), ADDRESS.withName("recv_callbacks"),
            JAVA_LONG.withName("num_send_ops"), JAVA_LONG.withName("num_recv_ops"), JAVA_INT.withName("launch_id"),
            ADDRESS.withName("non_donatable_input_indices"), JAVA_LONG.withName("num_non_donatable_input_indices"),
            ADDRESS.withName("context"), ADDRESS.withName("call_location"), JAVA_LONG.withName("num_tasks"),
            ADDRESS.withName("task_ids"), ADDRESS.withName("incarnation_ids"), ADDRESS.withName("multi_slice_config"),
            JAVA_BYTE.withName("use_major_to_minor_data_layout_for_callbacks"),
            ADDRESS.withName("hlo_output_callbacks"), JAVA_LONG.withName("num_hlo_output_callbacks"),
            ADDRESS.withName("custom_options"), JAVA_LONG.withName("num_custom_options"));
    static final Struct EXECUTE = args(ADDRESS.withName("executable"), ADDRESS.withName("options"),
            ADDRESS.withName("argument_lists"), JAVA_LONG.withName("num_devices"), JAVA_LONG.withName("num_args"),
            ADDRESS.withName("output_lists"), ADDRESS.withName("device_complete_events"), ADDRESS.withName("execute_device"));
    static final Struct TILED = args(ADDRESS.withName("minor_to_major"), JAVA_LONG.withName("minor_to_major_size"),
            ADDRESS.withName("tile_dims"), ADDRESS.withName("tile_dim_sizes"), JAVA_LONG.withName("num_tiles"));
    static final Struct STRIDES = args(ADDRESS.withName("byte_strides"), JAVA_LONG.withName("num_byte_strides"));
    static final Struct LAYOUT = args(MemoryLayout.unionLayout(TILED.layout, STRIDES.layout).withName("layout"),
            JAVA_INT.withName("type"));
    static final Struct TO_HOST = args(ADDRESS.withName("src"), ADDRESS.withName("host_layout"),
            ADDRESS.withName("dst"), JAVA_LONG.withName("dst_size"), ADDRESS.withName("event"));

    private static Struct args(MemoryLayout... members) {
        var fields = new MemoryLayout[members.length + 2];
        fields[0] = JAVA_LONG.withName("struct_size");
        fields[1] = ADDRESS.withName("extension_start");
        System.arraycopy(members, 0, fields, 2, members.length);
        return new Struct(fields);
    }

    static final class Struct {
        final MemoryLayout layout;
        final long structSize;
        private final Map<String, Long> offsets;

        private Struct(MemoryLayout[] fields) {
            var padded = new ArrayList<MemoryLayout>();
            var fieldOffsets = new HashMap<String, Long>();
            long cursor = 0;
            long alignment = 1;
            for (var field : fields) {
                long padding = Math.floorMod(-cursor, field.byteAlignment());
                if (padding != 0) padded.add(MemoryLayout.paddingLayout(padding));
                cursor += padding;
                fieldOffsets.put(field.name().orElseThrow(), cursor);
                padded.add(field);
                cursor += field.byteSize();
                alignment = Math.max(alignment, field.byteAlignment());
            }
            structSize = cursor; // PJRT_STRUCT_SIZE excludes trailing C alignment padding.
            long tail = Math.floorMod(-cursor, alignment);
            if (tail != 0) padded.add(MemoryLayout.paddingLayout(tail));
            layout = MemoryLayout.structLayout(padded.toArray(MemoryLayout[]::new));
            offsets = Map.copyOf(fieldOffsets);
        }

        MemorySegment allocate(Arena arena) {
            var result = arena.allocate(layout);
            result.set(JAVA_LONG, 0, structSize);
            return result;
        }

        void pointer(MemorySegment segment, String field, MemorySegment value) {
            segment.set(ADDRESS, offsets.get(field), value);
        }

        MemorySegment pointer(MemorySegment segment, String field) {
            return segment.get(ADDRESS, offsets.get(field));
        }

        void size(MemorySegment segment, String field, long value) {
            segment.set(JAVA_LONG, offsets.get(field), value);
        }

        long size(MemorySegment segment, String field) {
            return segment.get(JAVA_LONG, offsets.get(field));
        }

        void integer(MemorySegment segment, String field, int value) {
            segment.set(JAVA_INT, offsets.get(field), value);
        }

        int integer(MemorySegment segment, String field) {
            return segment.get(JAVA_INT, offsets.get(field));
        }

        MemorySegment field(MemorySegment segment, String field) {
            return segment.asSlice(offsets.get(field));
        }
    }
}
