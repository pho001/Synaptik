package io.github.pho001.synaptik.xla.internal;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;

/** CompileOptionsProto using pinned upstream field numbers and an explicit physical device. */
final class PjrtCompileOptions {
    private PjrtCompileOptions() {}

    static byte[] forDevice(int deviceId, boolean cpu) {
        return forDevice(deviceId, cpu, 3);
    }

    static byte[] forDevice(int deviceId, boolean cpu, int optimizationLevel) {
        var build = new Proto();
        build.integer(4, 1); // ExecutableBuildOptionsProto.num_replicas
        build.integer(5, 1); // num_partitions
        build.integer(10, 0); // alias_passthrough_params: never donate caller inputs
        build.integer(23, 1); // process_count
        var replicas = new Proto();
        replicas.integer(1, deviceId); // ComputationDevice.replica_device_ids (unpacked repeated int64)
        var assignment = new Proto();
        assignment.integer(1, 1);
        assignment.integer(2, 1);
        assignment.message(3, replicas);
        build.message(9, assignment); // ExecutableBuildOptionsProto.device_assignment
        var compile = new Proto();
        compile.message(3, build); // CompileOptionsProto.executable_build_options
        // Apply overrides on top of XLA's own defaults rather than accidentally zeroing
        // every unrelated DebugOptions setting. CPU CompileCpuExecutable applies them
        // before optimization. These names and OptionOverrideProto's bool_field (2)
        // are pinned by toolchain.properties, not accepted from a caller/environment.
        override(compile, "xla_enable_fast_math", false);
        override(compile, "xla_allow_excess_precision", false);
        if (cpu) {
            var option = new Proto(); option.integer(3, optimizationLevel);
            var entry = new Proto();
            entry.bytes(1, "xla_backend_optimization_level".getBytes(StandardCharsets.UTF_8));
            entry.message(2, option); compile.message(7, entry);
            override(compile, "xla_cpu_enable_fast_math", false);
            override(compile, "xla_cpu_ftz", false); // LLVM codegen preference; upstream worker FTZ/DAZ still applies.
            override(compile, "xla_cpu_fast_math_honor_nans", true);
            override(compile, "xla_cpu_fast_math_honor_infs", true);
            override(compile, "xla_cpu_fast_math_honor_division", true);
            override(compile, "xla_cpu_fast_math_honor_functions", true);
            override(compile, "xla_cpu_enable_fast_min_max", false);
            override(compile, "xla_cpu_strict_dot_conv_math", true);
        }
        return compile.bytes();
    }

    private static void override(Proto compile, String name, boolean value) {
        var option = new Proto();
        option.integer(2, value ? 1 : 0);
        var entry = new Proto();
        entry.bytes(1, name.getBytes(StandardCharsets.UTF_8));
        entry.message(2, option);
        compile.message(7, entry); // map<string, OptionOverrideProto> env_option_overrides
    }

    private static final class Proto {
        private final ByteArrayOutputStream output = new ByteArrayOutputStream();

        void integer(int field, long value) {
            varint((long) field << 3);
            varint(value);
        }

        void message(int field, Proto message) { bytes(field, message.bytes()); }

        void bytes(int field, byte[] value) {
            varint(((long) field << 3) | 2);
            varint(value.length);
            output.writeBytes(value);
        }

        byte[] bytes() { return output.toByteArray(); }

        private void varint(long value) {
            while ((value & ~0x7fL) != 0) {
                output.write((int) (value & 0x7f) | 0x80);
                value >>>= 7;
            }
            output.write((int) value);
        }
    }
}
