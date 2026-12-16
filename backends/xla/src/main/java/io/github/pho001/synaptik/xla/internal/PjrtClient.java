package io.github.pho001.synaptik.xla.internal;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.runtime.ExecutableInspection;
import io.github.pho001.synaptik.runtime.spi.BackendClient;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.xla.execution.XlaRuntimeOptions;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.ref.Reference;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;

import static io.github.pho001.synaptik.xla.internal.PjrtAbi.*;
import static java.lang.foreign.ValueLayout.ADDRESS;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_INT;
import static java.lang.foreign.ValueLayout.JAVA_LONG;

/** Serialized native PJRT ownership for the packaged CPU, optional Metal, and explicit plugins. */
public final class PjrtClient {
    public static final StableHloTarget GRAFT_TARGET = new StableHloTarget("xla", "metal", "graft", false);

    private PjrtClient() {}

    public static StableHloTarget cpuTarget(XlaRuntimeOptions options) {
        return new StableHloTarget("xla", "cpu", "o" + options.optimizationLevel(), true);
    }

    public static StableHloTarget metaljaxTarget(XlaRuntimeOptions options) {
        return new StableHloTarget("xla", "metal", "metaljax-" + options.sha256(), false);
    }

    public static Client open() { return open(XlaRuntimeOptions.cpu(1)); }

    public static Client open(XlaRuntimeOptions options) { return open(options, false); }

    /** Opens the checksum-pinned plugin admitted by the provider's metaljax opt-in. */
    public static Client openMetaljax(XlaRuntimeOptions options) { return open(options, true); }

    private static Client open(XlaRuntimeOptions options, boolean metaljax) {
        Objects.requireNonNull(options, "options");
        var api = switch (options.backend()) {
            case CPU -> PjrtApi.get();
            case METAL -> PjrtApi.metal();
            case PLUGIN -> PjrtApi.plugin(options.library(), options.sha256());
        };
        var client = new Client(api, options);
        try {
            client.initialize(metaljax);
            if (metaljax && !"metal".equalsIgnoreCase(client.platform()))
                throw new IllegalArgumentException("metaljax requires PJRT platform metal, got " + client.platform());
            return client;
        } catch (RuntimeException | Error failure) {
            try { client.close(); }
            catch (RuntimeException | Error cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    /** Parses and verifies StableHLO, runs the real XLA compiler, then releases the executable. */
    public static void verify(String mlir) {
        Objects.requireNonNull(mlir, "mlir");
        try (var client = open()) {
            client.verify(mlir);
        }
    }

    /** Executes with contiguous, row-major native-endian host bytes; predicates occupy one byte. */
    public static List<byte[]> execute(String mlir, List<TensorDescriptor> inputs,
                                       List<TensorDescriptor> outputs, List<byte[]> arguments) {
        Objects.requireNonNull(mlir, "mlir");
        inputs = List.copyOf(inputs);
        outputs = List.copyOf(outputs);
        arguments = List.copyOf(arguments);
        if (arguments.size() != inputs.size()) {
            throw new IllegalArgumentException("Expected " + inputs.size() + " arguments, got " + arguments.size());
        }
        for (int i = 0; i < inputs.size(); i++) {
            int size = Math.toIntExact(byteCount(inputs.get(i)));
            if (arguments.get(i).length != size) {
                throw new IllegalArgumentException("Argument " + i + " requires " + size + " bytes, got "
                        + arguments.get(i).length);
            }
        }
        for (var descriptor : outputs) Math.toIntExact(byteCount(descriptor));
        try (var client = open(); var executable = client.compile(mlir, inputs, outputs)) {
            var buffers = new ArrayList<Buffer>(inputs.size());
            for (int i = 0; i < inputs.size(); i++) {
                buffers.add(client.upload(inputs.get(i), MemorySegment.ofArray(arguments.get(i))));
            }
            var result = new ArrayList<byte[]>(outputs.size());
            for (var output : client.execute(executable, buffers)) result.add(client.download(output));
            return List.copyOf(result);
        }
    }

    private static long byteCount(TensorDescriptor descriptor) {
        Objects.requireNonNull(descriptor, "descriptor");
        if (!descriptor.shape().isFullyStatic()) {
            throw new IllegalArgumentException("PJRT host transfer requires a static shape: " + descriptor);
        }
        return Math.multiplyExact(descriptor.shape().elementCount(), descriptor.dataType().bitWidth() / 8);
    }

    // PJRT_Buffer_Type's exact enum values, not XLA PrimitiveType values.
    private static int elementType(DataType type) {
        return switch (type) {
            case BOOL -> 1;
            case INT32 -> 4;
            case INT64 -> 5;
            case FLOAT16 -> 10;
            case FLOAT32 -> 11;
            case FLOAT64 -> 12;
            case BFLOAT16 -> 13;
            case FLOAT8_E5M2 -> 16;
            case FLOAT8_E4M3 -> 17;
        };
    }

    /** Owns live executables and buffers; every native operation uses this client's monitor. */
    public static final class Client implements BackendClient {
        private final PjrtApi api;
        private final Set<PjrtClient.Executable> executables = new HashSet<>();
        private final Set<PjrtClient.Buffer> buffers = new HashSet<>();
        private MemorySegment pointer = MemorySegment.NULL;
        private List<PjrtClient.Device> devices = List.of();
        private String platform;
        private final XlaRuntimeOptions options;
        private boolean closed;

        private Client(PjrtApi api, XlaRuntimeOptions options) {
            this.api = api;
            this.options = options;
        }

        public List<PjrtClient.Device> devices() { return devices; }
        public String platform() { return platform; }

        private void initialize(boolean metaljax) {
            try (var arena = Arena.ofConfined()) {
                var args = CLIENT_CREATE.allocate(arena);
                PjrtClientOptions.configure(arena, args, options);
                var error = api.call(Function.CLIENT_CREATE, args);
                pointer = persistent(CLIENT_CREATE.pointer(args, "client"));
                api.check(error, "PJRT_Client_Create");
                requirePointer(pointer, "PJRT_Client_Create");
                platform = nativeString(Function.CLIENT_PLATFORM_NAME, pointer, arena);
                var target = switch (options.backend()) {
                    case CPU -> cpuTarget(options);
                    case METAL -> GRAFT_TARGET;
                    case PLUGIN -> metaljax ? metaljaxTarget(options) : new StableHloTarget("xla",
                            platform.toLowerCase(Locale.ROOT), "plugin-" + options.sha256(), false);
                };
                var getDevices = DEVICES.allocate(arena);
                DEVICES.pointer(getDevices, "owner", pointer);
                api.check(api.call(Function.CLIENT_ADDRESSABLE_DEVICES, getDevices), "PJRT_Client_AddressableDevices");
                int count = Math.toIntExact(DEVICES.size(getDevices, "num_devices"));
                if (count < 1) throw new IllegalStateException("PJRT client has no addressable devices");
                if (options.backend() == XlaRuntimeOptions.Backend.CPU && count != options.cpuDeviceCount()) {
                    throw new IllegalStateException("Pinned CPU client returned " + count
                            + " devices instead of requested " + options.cpuDeviceCount());
                }
                var pointers = requirePointer(DEVICES.pointer(getDevices, "devices"), "addressable devices")
                        .reinterpret(Math.multiplyExact((long) count, ADDRESS.byteSize()));
                var found = new ArrayList<PjrtClient.Device>(count);
                var ids = new HashSet<Integer>();
                var addresses = new HashSet<Long>();
                for (int i = 0; i < count; i++) {
                    var device = persistent(requirePointer(pointers.getAtIndex(ADDRESS, i), "addressable device"));
                    if (!addresses.add(device.address())) throw new IllegalStateException("Duplicate PJRT device");
                    var description = POINTER.allocate(arena);
                    POINTER.pointer(description, "owner", device);
                    api.check(api.call(Function.DEVICE_GET_DESCRIPTION, description), "PJRT_Device_GetDescription");
                    var handle = requirePointer(POINTER.pointer(description, "value"), "PJRT_Device_GetDescription");
                    var id = INTEGER.allocate(arena);
                    INTEGER.pointer(id, "owner", handle);
                    api.check(api.call(Function.DEVICE_DESCRIPTION_ID, id), "PJRT_DeviceDescription_Id");
                    int deviceId = INTEGER.integer(id, "value");
                    if (!ids.add(deviceId)) throw new IllegalStateException("Duplicate PJRT device id " + deviceId);
                    var kind = nativeString(Function.DEVICE_DESCRIPTION_KIND, handle, arena);
                    found.add(new PjrtClient.Device(device, deviceId, kind, target));
                }
                devices = List.copyOf(found);
                requireDevice(options.defaultOrdinal());
            }
        }

        private String nativeString(Function function, MemorySegment owner, Arena arena) {
            var args = STRING.allocate(arena);
            STRING.pointer(args, "owner", owner);
            api.check(api.call(function, args), function.toString());
            long size = STRING.size(args, "size");
            if (size < 1 || size > 1_048_576) throw new IllegalStateException("Invalid PJRT string size: " + size);
            return new String(requirePointer(STRING.pointer(args, "value"), function.toString())
                    .reinterpret(size).toArray(JAVA_BYTE), StandardCharsets.UTF_8);
        }

        private PjrtClient.Device requireDevice(int ordinal) {
            if (ordinal < 0 || ordinal >= devices.size()) throw new IllegalArgumentException("Invalid device ordinal: " + ordinal);
            return devices.get(ordinal);
        }

        public synchronized PjrtClient.Executable compile(String mlir, List<TensorDescriptor> inputs,
                                               List<TensorDescriptor> outputs) {
            return compile(mlir, inputs, outputs, options.defaultOrdinal());
        }

        public synchronized PjrtClient.Executable compile(String mlir, List<TensorDescriptor> inputs,
                                               List<TensorDescriptor> outputs, int ordinal) {
            requireOpen();
            var device = requireDevice(ordinal);
            Objects.requireNonNull(mlir, "mlir");
            inputs = List.copyOf(inputs);
            outputs = List.copyOf(outputs);
            for (var descriptor : inputs) byteCount(descriptor);
            for (var descriptor : outputs) byteCount(descriptor);
            try (var arena = Arena.ofConfined();
                 var loaded = new NativeResource(arena, Function.LOADED_EXECUTABLE_DESTROY, false)) {
                compile(mlir, device, arena, loaded);
                checkExecutable(loaded.pointer, outputs, device, arena);
                var executable = new PjrtClient.Executable(this, loaded.pointer, inputs, outputs, ordinal);
                try { executables.add(executable); }
                catch (RuntimeException | Error failure) {
                    executables.remove(executable);
                    throw failure;
                }
                loaded.release();
                return executable;
            }
        }

        @Override public synchronized PjrtClient.Executable compile(StableHloModule module, int ordinal) {
            return compile(module.text(), module.inputs(), module.outputs(), ordinal);
        }

        public synchronized void verify(String mlir) {
            requireOpen();
            Objects.requireNonNull(mlir, "mlir");
            try (var arena = Arena.ofConfined();
                 var loaded = new NativeResource(arena, Function.LOADED_EXECUTABLE_DESTROY, false)) {
                compile(mlir, requireDevice(options.defaultOrdinal()), arena, loaded);
            }
        }

        private void compile(String mlir, PjrtClient.Device device, Arena arena, NativeResource loaded) {
            var code = arena.allocateFrom(mlir);
            var program = PROGRAM.allocate(arena);
            PROGRAM.pointer(program, "code", code);
            PROGRAM.size(program, "code_size", code.byteSize() - 1);
            PROGRAM.pointer(program, "format", arena.allocateFrom("mlir"));
            PROGRAM.size(program, "format_size", 4);
            var options = arena.allocateFrom(JAVA_BYTE, PjrtCompileOptions.forDevice(device.id, platform.equalsIgnoreCase("cpu"), this.options.optimizationLevel()));
            var args = COMPILE.allocate(arena);
            COMPILE.pointer(args, "client", pointer);
            COMPILE.pointer(args, "program", program);
            COMPILE.pointer(args, "compile_options", options);
            COMPILE.size(args, "compile_options_size", options.byteSize());
            var error = api.call(Function.CLIENT_COMPILE, args);
            loaded.pointer = persistent(COMPILE.pointer(args, "executable"));
            api.check(error, "PJRT_Client_Compile (StableHLO verification/XLA compilation)");
            requirePointer(loaded.pointer, "PJRT_Client_Compile");
        }

        private void checkExecutable(MemorySegment loaded, List<TensorDescriptor> outputs, PjrtClient.Device device, Arena arena) {
            try (var executable = new NativeResource(arena, Function.EXECUTABLE_DESTROY, false)) {
                var get = GET_EXECUTABLE.allocate(arena);
                GET_EXECUTABLE.pointer(get, "loaded_executable", loaded);
                var error = api.call(Function.LOADED_EXECUTABLE_GET_EXECUTABLE, get);
                executable.pointer = persistent(GET_EXECUTABLE.pointer(get, "executable"));
                api.check(error, "PJRT_LoadedExecutable_GetExecutable");
                requirePointer(executable.pointer, "PJRT_LoadedExecutable_GetExecutable");
                var count = NUM_OUTPUTS.allocate(arena);
                NUM_OUTPUTS.pointer(count, "executable", executable.pointer);
                api.check(api.call(Function.EXECUTABLE_NUM_OUTPUTS, count), "PJRT_Executable_NumOutputs");
                checkOutputCount(NUM_OUTPUTS.size(count, "num_outputs"), outputs.size());
                var types = OUTPUT_TYPES.allocate(arena);
                OUTPUT_TYPES.pointer(types, "executable", executable.pointer);
                api.check(api.call(Function.EXECUTABLE_OUTPUT_ELEMENT_TYPES, types), "PJRT_Executable_OutputElementTypes");
                checkOutputCount(OUTPUT_TYPES.size(types, "num_types"), outputs.size());
                var outputTypes = OUTPUT_TYPES.pointer(types, "types").reinterpret((long) outputs.size() * JAVA_INT.byteSize());
                var dims = OUTPUT_DIMENSIONS.allocate(arena);
                OUTPUT_DIMENSIONS.pointer(dims, "executable", executable.pointer);
                api.check(api.call(Function.EXECUTABLE_OUTPUT_DIMENSIONS, dims), "PJRT_Executable_OutputDimensions");
                checkOutputCount(OUTPUT_DIMENSIONS.size(dims, "num_outputs"), outputs.size());
                var ranks = OUTPUT_DIMENSIONS.pointer(dims, "dim_sizes").reinterpret((long) outputs.size() * JAVA_LONG.byteSize());
                long dimensionCount = 0;
                for (var output : outputs) dimensionCount = Math.addExact(dimensionCount, output.shape().rank());
                var dimensions = OUTPUT_DIMENSIONS.pointer(dims, "dims").reinterpret(Math.multiplyExact(dimensionCount, JAVA_LONG.byteSize()));
                long offset = 0;
                for (int i = 0; i < outputs.size(); i++) {
                    var descriptor = outputs.get(i);
                    if (outputTypes.getAtIndex(JAVA_INT, i) != elementType(descriptor.dataType())) {
                        throw new IllegalArgumentException("Compiled output dtype does not match " + descriptor);
                    }
                    long[] expected = descriptor.shape().toLongArray();
                    if (ranks.getAtIndex(JAVA_LONG, i) != expected.length) {
                        throw new IllegalArgumentException("Compiled output rank does not match " + descriptor);
                    }
                    for (long dimension : expected) {
                        if (dimensions.getAtIndex(JAVA_LONG, offset++) != dimension) {
                            throw new IllegalArgumentException("Compiled output shape does not match " + descriptor);
                        }
                    }
                }
            }
            var devices = DEVICES.allocate(arena);
            DEVICES.pointer(devices, "owner", loaded);
            api.check(api.call(Function.LOADED_EXECUTABLE_ADDRESSABLE_DEVICES, devices), "PJRT_LoadedExecutable_AddressableDevices");
            if (singleDevice(devices, "PJRT_LoadedExecutable_AddressableDevices").address() != device.pointer.address()) {
                throw new IllegalStateException("Compiled executable does not use the requested PJRT device");
            }
        }

        /** Explicit cold inspection of the same loaded code; does not compile or execute. */
        public synchronized ExecutableInspection inspect(BackendClient.Executable handle) {
            PjrtClient.Executable loaded = nativeExecutable(handle);
            requireOpen();
            requireExecutable(loaded);
            if (!api.supports(Function.EXECUTABLE_GET_COMPILED_MEMORY_STATS)
                    || !api.supports(Function.EXECUTABLE_OPTIMIZED_PROGRAM)) {
                throw new UnsupportedOperationException("This PJRT plugin does not support executable inspection");
            }
            try (var arena = Arena.ofConfined();
                 var executable = new NativeResource(arena, Function.EXECUTABLE_DESTROY, false)) {
                var get = GET_EXECUTABLE.allocate(arena);
                GET_EXECUTABLE.pointer(get, "loaded_executable", loaded.pointer);
                var error = api.call(Function.LOADED_EXECUTABLE_GET_EXECUTABLE, get);
                executable.pointer = persistent(GET_EXECUTABLE.pointer(get, "executable"));
                api.check(error, "PJRT_LoadedExecutable_GetExecutable (inspection)");
                requirePointer(executable.pointer, "PJRT_LoadedExecutable_GetExecutable (inspection)");

                var program = PROGRAM.allocate(arena);
                PROGRAM.pointer(program, "format", arena.allocateFrom(HloInspection.FORMAT));
                PROGRAM.size(program, "format_size", HloInspection.FORMAT.length());
                var optimized = OPTIMIZED_PROGRAM.allocate(arena);
                OPTIMIZED_PROGRAM.pointer(optimized, "executable", executable.pointer);
                OPTIMIZED_PROGRAM.pointer(optimized, "program", program);
                api.check(api.call(Function.EXECUTABLE_OPTIMIZED_PROGRAM, optimized),
                        "PJRT_Executable_OptimizedProgram (size)");
                String format = optimizedFormat(program);
                if (!HloInspection.FORMAT.equals(format)) {
                    throw new IllegalStateException("Unsupported optimized PJRT program format: " + format);
                }
                long size = PROGRAM.size(program, "code_size");
                if (size <= 0 || size >= Integer.MAX_VALUE) {
                    throw new IllegalStateException("Invalid optimized PJRT program size: " + size);
                }
                var code = arena.allocate(size);
                PROGRAM.pointer(program, "code", code);
                api.check(api.call(Function.EXECUTABLE_OPTIMIZED_PROGRAM, optimized),
                        "PJRT_Executable_OptimizedProgram (serialization)");
                if (PROGRAM.size(program, "code_size") != size || !format.equals(optimizedFormat(program))) {
                    throw new IllegalStateException("Optimized PJRT program changed during inspection");
                }

                var stats = COMPILED_MEMORY_STATS.allocate(arena);
                COMPILED_MEMORY_STATS.pointer(stats, "executable", executable.pointer);
                api.check(api.call(Function.EXECUTABLE_GET_COMPILED_MEMORY_STATS, stats),
                        "PJRT_Executable_GetCompiledMemoryStats");
                var memory = new ExecutableInspection.MemoryStats(
                        COMPILED_MEMORY_STATS.size(stats, "argument_size_in_bytes"),
                        COMPILED_MEMORY_STATS.size(stats, "output_size_in_bytes"),
                        COMPILED_MEMORY_STATS.size(stats, "alias_size_in_bytes"),
                        COMPILED_MEMORY_STATS.size(stats, "temp_size_in_bytes"),
                        COMPILED_MEMORY_STATS.size(stats, "generated_code_size_in_bytes"),
                        COMPILED_MEMORY_STATS.size(stats, "peak_memory_in_bytes"),
                        COMPILED_MEMORY_STATS.size(stats, "total_allocation_bytes"));
                return HloInspection.parse(format, code, memory);
            }
        }

        private static String optimizedFormat(MemorySegment program) {
            long size = PROGRAM.size(program, "format_size");
            if (size < 1 || size > 1024) throw new IllegalStateException("Invalid optimized PJRT format size: " + size);
            return new String(requirePointer(PROGRAM.pointer(program, "format"), "PJRT optimized program format")
                    .reinterpret(size).toArray(JAVA_BYTE), StandardCharsets.UTF_8);
        }

        /**
         * Copies host bytes to an immutable device buffer. The source is borrowed only for
         * this call; callers must keep it alive and unmodified until the call returns.
         */
        public synchronized PjrtClient.Buffer upload(TensorDescriptor descriptor, MemorySegment source) {
            return upload(descriptor, source, options.defaultOrdinal());
        }

        public synchronized PjrtClient.Buffer upload(TensorDescriptor descriptor, MemorySegment source, int ordinal) {
            requireOpen();
            var device = requireDevice(ordinal);
            long size = byteCount(descriptor);
            checkSegment(source, size, false);
            try (var arena = Arena.ofConfined();
                 var buffer = new NativeResource(arena, Function.BUFFER_DESTROY, false);
                 var hostDone = new NativeResource(arena, Function.EVENT_DESTROY, true);
                 var ready = new NativeResource(arena, Function.EVENT_DESTROY, true)) {
                var data = source;
                if (!source.isNative() || size == 0) {
                    data = arena.allocate(Math.max(1L, size), 64);
                    MemorySegment.copy(source, 0, data, 0, size);
                }
                long[] dimensions = descriptor.shape().toLongArray();
                var args = FROM_HOST.allocate(arena);
                FROM_HOST.pointer(args, "client", pointer);
                FROM_HOST.pointer(args, "data", data);
                FROM_HOST.integer(args, "type", elementType(descriptor.dataType()));
                FROM_HOST.pointer(args, "dims", longs(arena, dimensions));
                FROM_HOST.size(args, "num_dims", dimensions.length);
                // kImmutableOnlyDuringCall: the caller's memory must never be retained or donated.
                FROM_HOST.integer(args, "host_buffer_semantics", 0);
                FROM_HOST.pointer(args, "device", device.pointer);
                var error = api.call(Function.CLIENT_BUFFER_FROM_HOST_BUFFER, args);
                buffer.pointer = persistent(FROM_HOST.pointer(args, "buffer"));
                hostDone.pointer = persistent(FROM_HOST.pointer(args, "done_with_host_buffer"));
                api.check(error, "PJRT_Client_BufferFromHostBuffer");
                requirePointer(buffer.pointer, "PJRT_Client_BufferFromHostBuffer");
                hostDone.await();
                var readyArgs = BUFFER_EVENT.allocate(arena);
                BUFFER_EVENT.pointer(readyArgs, "buffer", buffer.pointer);
                error = api.call(Function.BUFFER_READY_EVENT, readyArgs);
                ready.pointer = persistent(BUFFER_EVENT.pointer(readyArgs, "event"));
                api.check(error, "PJRT_Buffer_ReadyEvent");
                requirePointer(ready.pointer, "PJRT_Buffer_ReadyEvent");
                ready.await();
                ready.close();
                hostDone.close();
                checkBuffer(buffer.pointer, descriptor, ordinal, arena);
                var result = ownBuffer(buffer.pointer, descriptor, ordinal);
                buffer.release();
                return result;
            }
            finally { Reference.reachabilityFence(source); }
        }

        /** Real same-client device-to-device transfer; no host staging or input donation. */
        public synchronized PjrtClient.Buffer copy(BackendClient.Buffer handle, int ordinal) {
            PjrtClient.Buffer source = nativeBuffer(handle);
            requireOpen();
            requireBuffer(source);
            var device = requireDevice(ordinal);
            try (var arena = Arena.ofConfined();
                 var buffer = new NativeResource(arena, Function.BUFFER_DESTROY, false);
                 var ready = new NativeResource(arena, Function.EVENT_DESTROY, true)) {
                var args = COPY_TO_DEVICE.allocate(arena);
                COPY_TO_DEVICE.pointer(args, "buffer", source.pointer);
                COPY_TO_DEVICE.pointer(args, "device", device.pointer);
                var error = api.call(Function.BUFFER_COPY_TO_DEVICE, args);
                buffer.pointer = persistent(COPY_TO_DEVICE.pointer(args, "result"));
                api.check(error, "PJRT_Buffer_CopyToDevice");
                requirePointer(buffer.pointer, "PJRT_Buffer_CopyToDevice");
                var event = BUFFER_EVENT.allocate(arena);
                BUFFER_EVENT.pointer(event, "buffer", buffer.pointer);
                error = api.call(Function.BUFFER_READY_EVENT, event);
                ready.pointer = persistent(BUFFER_EVENT.pointer(event, "event"));
                api.check(error, "PJRT_Buffer_ReadyEvent (copy)");
                requirePointer(ready.pointer, "PJRT_Buffer_ReadyEvent (copy)");
                ready.await();
                ready.close();
                checkBuffer(buffer.pointer, source.descriptor, ordinal, arena);
                var result = ownBuffer(buffer.pointer, source.descriptor, ordinal);
                buffer.release();
                return result;
            }
        }

        private void checkBuffer(MemorySegment buffer, TensorDescriptor descriptor, int ordinal, Arena arena) {
            checkBuffer(buffer, descriptor, ordinal, POINTER.allocate(arena), INTEGER.allocate(arena),
                    DIMENSIONS.allocate(arena));
        }

        private void checkBuffer(MemorySegment buffer, TensorDescriptor descriptor, int ordinal,
                                 MemorySegment placement, MemorySegment type, MemorySegment dimensions) {
            POINTER.pointer(placement, "owner", buffer);
            api.check(api.call(Function.BUFFER_DEVICE, placement), "PJRT_Buffer_Device");
            if (POINTER.pointer(placement, "value").address() != requireDevice(ordinal).pointer.address()) {
                throw new IllegalStateException("Native buffer is not on the requested device");
            }
            INTEGER.pointer(type, "owner", buffer);
            api.check(api.call(Function.BUFFER_ELEMENT_TYPE, type), "PJRT_Buffer_ElementType");
            if (INTEGER.integer(type, "value") != elementType(descriptor.dataType())) {
                throw new IllegalArgumentException("Native buffer dtype differs from " + descriptor);
            }
            DIMENSIONS.pointer(dimensions, "buffer", buffer);
            api.check(api.call(Function.BUFFER_DIMENSIONS, dimensions), "PJRT_Buffer_Dimensions");
            var expected = descriptor.shape().toLongArray();
            if (DIMENSIONS.size(dimensions, "rank") != expected.length) {
                throw new IllegalArgumentException("Native buffer rank differs from " + descriptor);
            }
            if (expected.length > 0) {
                var actual = requirePointer(DIMENSIONS.pointer(dimensions, "dims"), "PJRT_Buffer_Dimensions")
                        .reinterpret((long) expected.length * JAVA_LONG.byteSize());
                for (int i = 0; i < expected.length; i++) {
                    if (actual.getAtIndex(JAVA_LONG, i) != expected[i]) {
                        throw new IllegalArgumentException("Native buffer shape differs from " + descriptor);
                    }
                }
            }
        }

        public synchronized List<PjrtClient.Buffer> execute(BackendClient.Executable handle, List<? extends BackendClient.Buffer> inputs) {
            PjrtClient.Executable executable = nativeExecutable(handle);
            requireOpen();
            requireExecutable(executable);
            inputs = List.copyOf(inputs);
            if (inputs.size() != executable.inputs.size()) {
                throw new IllegalArgumentException("Expected " + executable.inputs.size() + " arguments, got " + inputs.size());
            }
            var frame = executable.frame;
            if (frame == null) executable.frame = frame = new ExecuteFrame(executable);
            for (int i = 0; i < inputs.size(); i++) {
                var buffer = nativeBuffer(inputs.get(i));
                requireBuffer(buffer);
                if (buffer.ordinal != executable.ordinal) throw new IllegalArgumentException("Argument " + i + " is on another device");
                if (!buffer.descriptor.equals(executable.inputs.get(i))) {
                    throw new IllegalArgumentException("Argument " + i + " descriptor does not match " + executable.inputs.get(i));
                }
                frame.inputs.setAtIndex(ADDRESS, i, buffer.pointer);
            }
            var result = new ArrayList<PjrtClient.Buffer>(executable.outputs.size());
            try (var outputs = frame.outputs; var completion = frame.completion) {
                frame.eventSlot.setAtIndex(ADDRESS, 0, MemorySegment.NULL);
                var error = api.call(Function.LOADED_EXECUTABLE_EXECUTE, frame.args);
                completion.take(frame.eventSlot.getAtIndex(ADDRESS, 0));
                api.check(error, "PJRT_LoadedExecutable_Execute");
                requirePointer(completion.pointer, "PJRT_LoadedExecutable_Execute completion event");
                completion.await();
                completion.close();
                // The pinned PJRT C wrapper creates a distinct owned PJRT_Buffer for
                // each output, even when their device allocations alias each other.
                for (int i = 0; i < executable.outputs.size(); i++) {
                    var pointer = requirePointer(outputs.pointers.getAtIndex(ADDRESS, i), "PJRT execution output " + i);
                    var descriptor = executable.outputs.get(i);
                    checkBuffer(pointer, descriptor, executable.ordinal, frame.placement, frame.type, frame.dimensions);
                    result.add(ownBuffer(pointer, descriptor, executable.ordinal));
                    outputs.pointers.setAtIndex(ADDRESS, i, MemorySegment.NULL);
                }
                return List.copyOf(result);
            } catch (RuntimeException | Error failure) {
                for (var buffer : result) {
                    try { buffer.close(); }
                    catch (RuntimeException | Error cleanup) { failure.addSuppressed(cleanup); }
                }
                throw failure;
            }
        }

        /**
         * Copies dense row-major bytes into the exact-sized destination. Callers must
         * keep the destination alive and exclusively borrowed until this call returns.
         */
        public synchronized void download(BackendClient.Buffer handle, MemorySegment destination) {
            PjrtClient.Buffer source = nativeBuffer(handle);
            requireOpen();
            requireBuffer(source);
            checkSegment(destination, source.byteSize, true);
            try (var arena = Arena.ofConfined();
                 var completion = new NativeResource(arena, Function.EVENT_DESTROY, true)) {
                var data = destination;
                if (!destination.isNative() || source.byteSize == 0) data = arena.allocate(Math.max(1L, source.byteSize), 64);
                var layout = rowMajorLayout(arena, source.descriptor.shape().rank());
                var args = TO_HOST.allocate(arena);
                TO_HOST.pointer(args, "src", source.pointer);
                TO_HOST.pointer(args, "host_layout", layout);
                TO_HOST.pointer(args, "dst", data);
                TO_HOST.size(args, "dst_size", source.byteSize);
                var error = api.call(Function.BUFFER_TO_HOST_BUFFER, args);
                completion.pointer = persistent(TO_HOST.pointer(args, "event"));
                api.check(error, "PJRT_Buffer_ToHostBuffer");
                requirePointer(completion.pointer, "PJRT_Buffer_ToHostBuffer completion event");
                completion.await();
                completion.close();
                if (data != destination) MemorySegment.copy(data, 0, destination, 0, source.byteSize);
            }
            finally { Reference.reachabilityFence(destination); }
        }

        public synchronized byte[] download(BackendClient.Buffer handle) {
            PjrtClient.Buffer source = nativeBuffer(handle);
            requireOpen();
            requireBuffer(source);
            if (source.byteSize > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("PjrtClient.Buffer requires " + source.byteSize
                        + " bytes, exceeding Java byte[] capacity; download to a MemorySegment instead");
            }
            var result = new byte[(int) source.byteSize];
            download(source, MemorySegment.ofArray(result));
            return result;
        }

        public synchronized boolean isClosed() { return closed; }

        @Override
        public synchronized void close() {
            if (closed) return;
            Throwable failure = null;
            try (var arena = Arena.ofConfined()) {
                closed = true;
                for (var buffer : buffers) {
                    try { closeBuffer(buffer, arena); }
                    catch (RuntimeException | Error cleanup) { failure = accumulate(failure, cleanup); }
                }
                buffers.clear();
                for (var executable : executables) {
                    try { closeExecutable(executable, arena); }
                    catch (RuntimeException | Error cleanup) { failure = accumulate(failure, cleanup); }
                }
                executables.clear();
                var client = pointer;
                pointer = MemorySegment.NULL;
                // Immutable device metadata remains available after client close.
                try { destroy(client, Function.CLIENT_DESTROY, arena); }
                catch (RuntimeException | Error cleanup) { failure = accumulate(failure, cleanup); }
            }
            if (failure != null) throw unchecked(failure);
        }

        private PjrtClient.Buffer ownBuffer(MemorySegment pointer, TensorDescriptor descriptor, int ordinal) {
            var buffer = new PjrtClient.Buffer(this, persistent(pointer), descriptor, byteCount(descriptor), ordinal);
            try { buffers.add(buffer); }
            catch (RuntimeException | Error failure) {
                buffers.remove(buffer);
                throw failure;
            }
            return buffer;
        }

        private static PjrtClient.Buffer nativeBuffer(BackendClient.Buffer buffer) {
            if (!(buffer instanceof PjrtClient.Buffer nativeBuffer))
                throw new IllegalArgumentException("PjrtClient.Buffer does not belong to PJRT");
            return nativeBuffer;
        }

        private static PjrtClient.Executable nativeExecutable(BackendClient.Executable executable) {
            if (!(executable instanceof PjrtClient.Executable nativeExecutable))
                throw new IllegalArgumentException("PjrtClient.Executable does not belong to PJRT");
            return nativeExecutable;
        }

        private void requireOpen() {
            if (closed) throw new IllegalStateException("PJRT client is closed");
        }

        private void requireExecutable(PjrtClient.Executable executable) {
            Objects.requireNonNull(executable, "executable");
            if (executable.owner != this) throw new IllegalArgumentException("PjrtClient.Executable belongs to a different PJRT client");
            if (executable.pointer.address() == 0) throw new IllegalStateException("PJRT executable is closed");
        }

        private void requireBuffer(PjrtClient.Buffer buffer) {
            Objects.requireNonNull(buffer, "buffer");
            if (buffer.owner != this) throw new IllegalArgumentException("PjrtClient.Buffer belongs to a different PJRT client");
            if (buffer.pointer.address() == 0) throw new IllegalStateException("PJRT buffer is closed");
        }

        private void closeBuffer(PjrtClient.Buffer buffer, Arena arena) {
            var pointer = buffer.pointer;
            buffer.pointer = MemorySegment.NULL;
            destroy(pointer, Function.BUFFER_DESTROY, arena);
        }

        private void closeExecutable(PjrtClient.Executable executable, Arena arena) {
            var pointer = executable.pointer;
            executable.pointer = MemorySegment.NULL;
            var frame = executable.frame;
            executable.frame = null;
            try (frame) {
                destroy(pointer, Function.LOADED_EXECUTABLE_DESTROY, arena);
            }
        }

        private void destroy(MemorySegment pointer, Function function, Arena arena) {
            if (pointer.address() == 0) return;
            destroy(pointer, function, HANDLE.allocate(arena));
        }

        private void destroy(MemorySegment pointer, Function function, MemorySegment args) {
            HANDLE.pointer(args, "handle", pointer);
            api.check(api.call(function, args), "PJRT cleanup " + function);
        }

        /** Reused under the client monitor; no published output borrows this arena. */
        private final class ExecuteFrame implements AutoCloseable {
            private final Arena arena = Arena.ofShared(); // Calls and close may occur on different threads.
            private final MemorySegment inputs, args, eventSlot, placement, type, dimensions;
            private final NativeOutputs outputs;
            private final NativeResource completion;

            private ExecuteFrame(PjrtClient.Executable executable) {
                try {
                    int count = executable.inputs.size();
                    inputs = pointers(arena, count);
                    var argumentLists = pointers(arena, 1);
                    argumentLists.setAtIndex(ADDRESS, 0, inputs);
                    var handleArgs = HANDLE.allocate(arena);
                    outputs = new NativeOutputs(arena, executable.outputs.size(), handleArgs);
                    var outputLists = pointers(arena, 1);
                    outputLists.setAtIndex(ADDRESS, 0, outputs.pointers);
                    eventSlot = pointers(arena, 1);
                    completion = new NativeResource(arena, Function.EVENT_DESTROY, true, handleArgs);
                    var nonDonatable = arena.allocate(Math.max(1L, count) * JAVA_LONG.byteSize(), JAVA_LONG.byteAlignment());
                    for (int i = 0; i < count; i++) nonDonatable.setAtIndex(JAVA_LONG, i, i);
                    var options = EXECUTE_OPTIONS.allocate(arena);
                    EXECUTE_OPTIONS.pointer(options, "non_donatable_input_indices", nonDonatable);
                    EXECUTE_OPTIONS.size(options, "num_non_donatable_input_indices", count);
                    args = EXECUTE.allocate(arena);
                    EXECUTE.pointer(args, "executable", executable.pointer);
                    EXECUTE.pointer(args, "options", options);
                    EXECUTE.pointer(args, "argument_lists", argumentLists);
                    EXECUTE.size(args, "num_devices", 1);
                    EXECUTE.size(args, "num_args", count);
                    EXECUTE.pointer(args, "output_lists", outputLists);
                    EXECUTE.pointer(args, "device_complete_events", eventSlot);
                    placement = POINTER.allocate(arena);
                    type = INTEGER.allocate(arena);
                    dimensions = DIMENSIONS.allocate(arena);
                } catch (RuntimeException | Error failure) {
                    try { arena.close(); }
                    catch (RuntimeException | Error cleanup) { accumulate(failure, cleanup); }
                    throw failure;
                }
            }

            @Override
            public void close() { arena.close(); }
        }

        private final class NativeResource implements AutoCloseable {
            private final Arena arena;
            private final Function destroy;
            private final boolean event;
            private MemorySegment handleArgs;
            private MemorySegment pointer = MemorySegment.NULL;
            private boolean awaited;

            private NativeResource(Arena arena, Function destroy, boolean event) {
                this(arena, destroy, event, null);
            }

            private NativeResource(Arena arena, Function destroy, boolean event, MemorySegment handleArgs) {
                this.arena = arena;
                this.destroy = destroy;
                this.event = event;
                this.handleArgs = handleArgs;
            }

            private void take(MemorySegment pointer) {
                this.pointer = persistent(pointer);
                awaited = false;
            }

            private MemorySegment handleArgs() {
                if (handleArgs == null) handleArgs = HANDLE.allocate(arena);
                return handleArgs;
            }

            private void release() { pointer = MemorySegment.NULL; }

            private void await() {
                if (!event || awaited || pointer.address() == 0) return;
                var args = handleArgs();
                HANDLE.pointer(args, "handle", pointer);
                var error = api.call(Function.EVENT_AWAIT, args);
                awaited = true; // Failed events are complete too.
                api.check(error, "PJRT_Event_Await");
            }

            @Override
            public void close() {
                if (pointer.address() == 0) return;
                Throwable failure = null;
                try { await(); }
                catch (RuntimeException | Error cleanup) { failure = cleanup; }
                var nativePointer = pointer;
                pointer = MemorySegment.NULL;
                try { destroy(nativePointer, destroy, handleArgs()); }
                catch (RuntimeException | Error cleanup) { failure = accumulate(failure, cleanup); }
                if (failure != null) throw unchecked(failure);
            }
        }

        private final class NativeOutputs implements AutoCloseable {
            private final MemorySegment handleArgs;
            private final MemorySegment pointers;
            private final int count;

            private NativeOutputs(Arena arena, int count, MemorySegment handleArgs) {
                this.handleArgs = handleArgs;
                this.pointers = pointers(arena, count);
                this.count = count;
            }

            @Override
            public void close() {
                Throwable failure = null;
                for (int i = 0; i < count; i++) {
                    var pointer = pointers.getAtIndex(ADDRESS, i);
                    if (pointer.address() == 0) continue;
                    pointers.setAtIndex(ADDRESS, i, MemorySegment.NULL);
                    try { destroy(pointer, Function.BUFFER_DESTROY, handleArgs); }
                    catch (RuntimeException | Error cleanup) { failure = accumulate(failure, cleanup); }
                }
                if (failure != null) throw unchecked(failure);
            }
        }
    }

    /** Native handle is private; public consumers see only immutable metadata. */
    public static final class Device implements BackendClient.Device {
        private final MemorySegment pointer;
        private final int id;
        private final String kind;
        private final StableHloTarget target;

        private Device(MemorySegment pointer, int id, String kind, StableHloTarget target) {
            this.pointer = pointer;
            this.id = id;
            this.kind = kind;
            this.target = target;
        }

        public int id() { return id; }
        public String kind() { return kind; }
        @Override public StableHloTarget target() { return target; }
    }

    /** A compiled executable owns no buffers and may be released independently of its outputs. */
    public static final class Executable implements BackendClient.Executable {
        private final Client owner;
        private final List<TensorDescriptor> inputs;
        private final List<TensorDescriptor> outputs;
        private final int ordinal;
        private MemorySegment pointer;
        private Client.ExecuteFrame frame;

        private Executable(Client owner, MemorySegment pointer, List<TensorDescriptor> inputs,
                           List<TensorDescriptor> outputs, int ordinal) {
            this.owner = owner;
            this.pointer = pointer;
            this.inputs = inputs;
            this.outputs = outputs;
            this.ordinal = ordinal;
        }

        public List<TensorDescriptor> inputs() { synchronized (owner) { return inputs; } }
        public List<TensorDescriptor> outputs() { synchronized (owner) { return outputs; } }
        public int deviceOrdinal() { return ordinal; }
        public boolean isClosed() { synchronized (owner) { return pointer.address() == 0; } }

        @Override
        public void close() {
            synchronized (owner) {
                if (pointer.address() == 0) return;
                try (var arena = Arena.ofConfined()) {
                    owner.executables.remove(this);
                    owner.closeExecutable(this, arena);
                }
            }
        }
    }

    /** An immutable device value, owned by its client rather than by a producing executable. */
    public static final class Buffer implements BackendClient.Buffer {
        private final Client owner;
        private final TensorDescriptor descriptor;
        private final long byteSize;
        private final int ordinal;
        private MemorySegment pointer;

        private Buffer(Client owner, MemorySegment pointer, TensorDescriptor descriptor, long byteSize, int ordinal) {
            this.owner = owner;
            this.pointer = pointer;
            this.descriptor = descriptor;
            this.byteSize = byteSize;
            this.ordinal = ordinal;
        }

        public TensorDescriptor descriptor() { synchronized (owner) { return descriptor; } }
        public long byteSize() { synchronized (owner) { return byteSize; } }
        public int deviceOrdinal() { return ordinal; }
        public boolean isClosed() { synchronized (owner) { return pointer.address() == 0; } }

        @Override
        public void close() {
            synchronized (owner) {
                if (pointer.address() == 0) return;
                try (var arena = Arena.ofConfined()) {
                    owner.buffers.remove(this);
                    owner.closeBuffer(this, arena);
                }
            }
        }
    }

    private static MemorySegment singleDevice(MemorySegment args, String operation) {
        long count = DEVICES.size(args, "num_devices");
        if (count != 1) throw new IllegalStateException("Single-device executable has " + count + " devices");
        var devices = requirePointer(DEVICES.pointer(args, "devices"), operation);
        return persistent(requirePointer(devices.reinterpret(ADDRESS.byteSize()).get(ADDRESS, 0), operation));
    }

    private static void checkOutputCount(long actual, int expected) {
        if (actual != expected) {
            throw new IllegalArgumentException("Compiled module has " + actual + " outputs, descriptors declare " + expected);
        }
    }

    private static void checkSegment(MemorySegment segment, long expected, boolean destination) {
        Objects.requireNonNull(segment, destination ? "destination" : "source");
        if (segment.byteSize() != expected) {
            throw new IllegalArgumentException("Transfer requires " + expected + " bytes, got " + segment.byteSize());
        }
        if (!segment.scope().isAlive()) throw new IllegalStateException("Transfer segment is closed");
        if (!segment.isAccessibleBy(Thread.currentThread())) throw new WrongThreadException("Transfer segment belongs to another thread");
        if (destination && segment.isReadOnly()) throw new IllegalArgumentException("Transfer destination is read-only");
    }

    private static MemorySegment rowMajorLayout(Arena arena, int rank) {
        var layout = LAYOUT.allocate(arena);
        var tiled = LAYOUT.field(layout, "layout");
        tiled.set(JAVA_LONG, 0, TILED.structSize);
        var order = arena.allocate(Math.max(1L, rank) * JAVA_LONG.byteSize(), JAVA_LONG.byteAlignment());
        for (int i = 0; i < rank; i++) order.setAtIndex(JAVA_LONG, i, rank - 1L - i);
        TILED.pointer(tiled, "minor_to_major", order);
        TILED.size(tiled, "minor_to_major_size", rank);
        LAYOUT.integer(layout, "type", 0); // PJRT_Buffer_MemoryLayout_Type_Tiled
        return layout;
    }

    private static MemorySegment pointers(Arena arena, int count) {
        return arena.allocate(Math.max(1L, count) * ADDRESS.byteSize(), ADDRESS.byteAlignment());
    }

    private static MemorySegment longs(Arena arena, long[] values) {
        var result = arena.allocate(Math.max(1L, values.length) * JAVA_LONG.byteSize(), JAVA_LONG.byteAlignment());
        MemorySegment.copy(values, 0, result, JAVA_LONG, 0, values.length);
        return result;
    }

    // Persistent handles carry native ownership, never the scope of a per-call confined arena.
    private static MemorySegment persistent(MemorySegment pointer) { return MemorySegment.ofAddress(pointer.address()); }

    private static MemorySegment requirePointer(MemorySegment pointer, String operation) {
        if (pointer.address() == 0) throw new IllegalStateException(operation + " returned a null native handle");
        return pointer;
    }

    private static Throwable accumulate(Throwable failure, Throwable cleanup) {
        if (failure == null) return cleanup;
        if (failure != cleanup) failure.addSuppressed(cleanup);
        return failure;
    }

    private static RuntimeException unchecked(Throwable failure) {
        if (failure instanceof Error error) throw error;
        return (RuntimeException) failure;
    }
}
