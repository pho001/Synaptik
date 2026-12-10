package io.github.pho001.synaptik.iree.internal;

import io.github.pho001.synaptik.runtime.ExecutableInspection;
import io.github.pho001.synaptik.runtime.Program;
import io.github.pho001.synaptik.runtime.spi.BackendClient;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Set;

import static java.lang.foreign.ValueLayout.*;

/** Single-device, synchronous HAL/VM client. DeviceRuntime owns the public lease/state engines. */
public final class IreeClient implements BackendClient {
    private final NativeResources resources;
    private final IreeApi api;
    private final MemorySegment context;
    private final String driver;
    private final int optimizationLevel;
    private final boolean aggressiveFusion;
    private final List<Device> devices;
    private final Set<Code> codes = new HashSet<>();
    private final Set<Value> values = new HashSet<>();
    private boolean closed;

    public IreeClient(String driver) {
        this(driver, 2, 0, false);
    }

    public IreeClient(String driver, int optimizationLevel, int workers, boolean aggressiveFusion) {
        if (optimizationLevel < 1 || optimizationLevel > 3) throw new IllegalArgumentException("Invalid IREE optimization level");
        this.optimizationLevel = optimizationLevel;
        this.aggressiveFusion = aggressiveFusion;
        if (!driver.equals("local-task") && !driver.equals("metal"))
            throw new IllegalArgumentException("Unsupported IREE driver: " + driver);
        this.driver = driver;
        resources = new NativeResources(driver);
        IreeApi loaded = null;
        MemorySegment opened = MemorySegment.NULL;
        try {
            loaded = new IreeApi(resources.runtime);
            try (var arena = Arena.ofConfined()) {
                MemorySegment error = arena.allocate(ADDRESS);
                opened = loaded.contextCreate(arena.allocateFrom(driver), workers, error);
                loaded.check(error, "opening " + driver);
                requireHandle(opened, "context");
            }
            context = opened;
            api = loaded;
            devices = List.of(new NativeDevice(0, driver.equals("metal") ? "metal" : "cpu"));
        } catch (RuntimeException | Error failure) {
            if (loaded != null && !opened.equals(MemorySegment.NULL))
                try { loaded.contextRelease(opened); } catch (RuntimeException | Error cleanup) { failure.addSuppressed(cleanup); }
            if (loaded != null) try { loaded.close(); } catch (RuntimeException | Error cleanup) { failure.addSuppressed(cleanup); }
            try { resources.close(); } catch (RuntimeException | Error cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    private record NativeDevice(int id, String kind) implements Device {}
    @Override public List<Device> devices() { return devices; }
    @Override public String platform() { return "iree"; }

    @Override public synchronized Executable compile(Program program, int ordinal) {
        requireOpen();
        requireOrdinal(ordinal);
        if (!(program instanceof StableHloModule module))
            throw new IllegalArgumentException("IREE compilation requires a StableHloModule");
        for (var input : module.inputs()) bytes(input);
        for (var output : module.outputs()) bytes(output);
        Path directory = compileModule(module);
        MemorySegment handle = MemorySegment.NULL;
        try (var arena = Arena.ofConfined()) {
            MemorySegment error = arena.allocate(ADDRESS);
            handle = api.executableLoad(context, arena.allocateFrom(directory.resolve("module.vmfb").toString()), error);
            api.check(error, "loading VMFB");
            requireHandle(handle, "executable");
            Code code = new Code(handle, module, directory);
            codes.add(code);
            return code;
        } catch (RuntimeException | Error failure) {
            if (!handle.equals(MemorySegment.NULL)) api.executableRelease(handle);
            removeDirectory(directory, failure);
            throw failure;
        }
    }

    private Path compileModule(StableHloModule module) {
        try {
            Path directory = Files.createTempDirectory(resources.directory, "code-");
            Path source = directory.resolve("module.mlir");
            Path output = directory.resolve("module.vmfb");
            Path log = directory.resolve("compiler.log");
            Files.writeString(source, module.text(), StandardCharsets.UTF_8);
            var command = new ArrayList<String>();
            command.add(resources.compiler.toString());
            command.add("--iree-input-type=stablehlo");
            // Preserve the public ABI; unsupported arithmetic must fail, not change stored dtypes.
            command.add("--iree-input-demote-f64-to-f32=false");
            command.add("--iree-vm-target-truncate-unsupported-floats=false");
            if (driver.equals("local-task")) {
                command.add("--iree-hal-target-backends=llvm-cpu");
                command.add("--iree-llvmcpu-target-cpu=host");
                // The pinned IREE compiler inserts this path directly into a POSIX shell command.
                String linker = "'" + resources.linker.toString().replace("'", "'\\''") + "'";
                command.add("--iree-llvmcpu-embedded-linker-path=" + linker);
            } else {
                command.add("--iree-hal-target-backends=metal-spirv");
                command.add("--iree-metal-target-platform=macos");
                command.add("--iree-metal-compile-to-metallib=false");
            }
            command.add("--iree-opt-level=O" + optimizationLevel);
            // Aggressive fusion bypasses stack-avoidance checks and is not supported by all targets.
            command.add("--iree-dispatch-creation-enable-aggressive-fusion=" + aggressiveFusion);
            command.add(source.toString());
            command.add("-o");
            command.add(output.toString());
            ProcessBuilder builder = new ProcessBuilder(command).directory(directory.toFile())
                    .redirectErrorStream(true).redirectOutput(log.toFile());
            // Do not let a host toolchain/library environment replace bundled siblings.
            builder.environment().remove("LD_PRELOAD");
            builder.environment().remove("LD_LIBRARY_PATH");
            builder.environment().keySet().removeIf(key -> key.startsWith("DYLD_"));
            builder.environment().remove("IREE_LLVM_EMBEDDED_LINKER_PATH");
            builder.environment().put("TMPDIR", directory.toString());
            builder.environment().put("TMP", directory.toString());
            builder.environment().put("TEMP", directory.toString());
            int status = CompilerProcess.waitFor(builder.start());
            if (status != 0) throw new IllegalArgumentException("IREE compiler exited " + status + ":\n" + diagnostics(log));
            if (!Files.isRegularFile(output) || Files.size(output) == 0)
                throw new IllegalStateException("IREE compiler produced no VMFB:\n" + diagnostics(log));
            Files.delete(source);
            Files.delete(log);
            return directory;
        } catch (IOException failure) {
            throw new UncheckedIOException("Cannot compile with bundled IREE compiler", failure);
        }
    }

    /** File redirection prevents pipe deadlock/unbounded heap. Full failure logs live until client close. */
    private static String diagnostics(Path log) throws IOException {
        int limit = 1024 * 1024;
        long size = Files.size(log);
        if (size <= limit) return Files.readString(log);
        byte[] head = new byte[limit / 2];
        byte[] tail = new byte[limit / 2];
        try (var input = java.nio.channels.FileChannel.open(log)) {
            readFully(input, java.nio.ByteBuffer.wrap(head));
            input.position(size - tail.length);
            readFully(input, java.nio.ByteBuffer.wrap(tail));
        }
        return new String(head, StandardCharsets.UTF_8) + "\n[" + (size - limit)
                + " bytes omitted; full compiler diagnostics: " + log + "]\n"
                + new String(tail, StandardCharsets.UTF_8);
    }

    private static void readFully(java.nio.channels.FileChannel channel, java.nio.ByteBuffer destination) throws IOException {
        while (destination.hasRemaining()) if (channel.read(destination) < 0) throw new IOException("Incomplete compiler log");
    }

    @Override public synchronized Buffer upload(TensorDescriptor descriptor, MemorySegment source, int ordinal) {
        requireOpen();
        requireOrdinal(ordinal);
        long length = bytes(descriptor);
        if (source.byteSize() != length) throw new IllegalArgumentException("IREE upload byte length mismatch");
        try (var arena = Arena.ofConfined()) {
            int rank = descriptor.shape().rank();
            MemorySegment dimensions = arena.allocate(JAVA_LONG, Math.max(1, rank));
            for (int axis = 0; axis < rank; axis++) dimensions.setAtIndex(JAVA_LONG, axis, extent(descriptor, axis));
            MemorySegment nativeSource = source;
            if (!source.isNative()) {
                nativeSource = arena.allocate(Math.max(1, length));
                MemorySegment.copy(source, 0, nativeSource, 0, length);
            }
            MemorySegment error = arena.allocate(ADDRESS);
            MemorySegment handle = api.upload(context, dtype(descriptor.dataType()), rank, dimensions, nativeSource, length, error);
            api.check(error, "upload");
            return own(handle, descriptor);
        }
    }

    @Override public synchronized Buffer copy(Buffer source, int ordinal) {
        requireOpen();
        requireOrdinal(ordinal);
        Value value = requireValue(source);
        // Values are immutable and never donated. A same-device copy is an independent owning lease.
        value.handle.references++;
        Value copy = new Value(value.handle, value.descriptor, value.length);
        values.add(copy);
        return copy;
    }

    @Override public synchronized List<Value> execute(Executable executable, List<? extends Buffer> inputs) {
        requireOpen();
        Code code = requireCode(executable);
        if (inputs.size() != code.inputs.size()) throw new IllegalArgumentException("IREE input count mismatch");
        for (int index = 0; index < inputs.size(); index++) {
            Value input = requireValue(inputs.get(index));
            if (!input.descriptor.equals(code.inputs.get(index)))
                throw new IllegalArgumentException("IREE input " + index + " descriptor mismatch");
            code.inputPointers.setAtIndex(ADDRESS, index, input.handle.pointer);
        }
        code.outputPointers.fill((byte) 0);
        code.error.fill((byte) 0);
        api.execute(code.pointer, code.inputPointers, inputs.size(), code.outputPointers, code.outputs.size(), code.error);
        api.check(code.error, "execute");
        var outputs = new ArrayList<Value>(code.outputs.size());
        int index = 0;
        try {
            for (; index < code.outputs.size(); index++) {
                MemorySegment pointer = code.outputPointers.getAtIndex(ADDRESS, index);
                // own releases this pointer if validation fails; advance the slot before calling it.
                code.outputPointers.setAtIndex(ADDRESS, index, MemorySegment.NULL);
                outputs.add(own(pointer, code.outputs.get(index)));
            }
            return outputs;
        } catch (RuntimeException | Error failure) {
            for (Value output : outputs) output.close();
            for (; index < code.outputs.size(); index++) {
                MemorySegment pointer = code.outputPointers.getAtIndex(ADDRESS, index);
                if (!pointer.equals(MemorySegment.NULL)) api.bufferRelease(pointer);
            }
            throw failure;
        }
    }

    private Value own(MemorySegment pointer, TensorDescriptor descriptor) {
        requireHandle(pointer, "buffer");
        long length = bytes(descriptor);
        try {
            if (api.byteLength(pointer) != length || api.dtype(pointer) != dtype(descriptor.dataType())
                    || api.rank(pointer) != descriptor.shape().rank())
                throw new IllegalStateException("IREE native buffer metadata differs from expected " + descriptor);
            for (int axis = 0; axis < descriptor.shape().rank(); axis++)
                if (api.dimension(pointer, axis) != extent(descriptor, axis))
                    throw new IllegalStateException("IREE native buffer dimension differs at axis " + axis);
            Value value = new Value(new BufferHandle(pointer), descriptor, length);
            values.add(value);
            return value;
        } catch (RuntimeException | Error failure) {
            api.bufferRelease(pointer);
            throw failure;
        }
    }

    @Override public synchronized void download(Buffer source, MemorySegment destination) {
        requireOpen();
        Value value = requireValue(source);
        if (destination.byteSize() != value.length) throw new IllegalArgumentException("IREE download byte length mismatch");
        if (destination.isReadOnly()) throw new IllegalArgumentException("IREE download destination is read-only");
        try (var arena = Arena.ofConfined()) {
            MemorySegment nativeDestination = destination.isNative() ? destination : arena.allocate(Math.max(1, value.length));
            MemorySegment error = arena.allocate(ADDRESS);
            api.download(context, value.handle.pointer, nativeDestination, value.length, error);
            api.check(error, "download");
            if (!destination.isNative()) MemorySegment.copy(nativeDestination, 0, destination, 0, value.length);
        }
    }

    @Override public synchronized byte[] download(Buffer source) {
        requireOpen();
        Value value = requireValue(source);
        byte[] result = new byte[Math.toIntExact(value.length)];
        download(source, MemorySegment.ofArray(result));
        return result;
    }

    @Override public synchronized ExecutableInspection inspect(Executable executable) {
        requireOpen();
        requireCode(executable);
        throw new UnsupportedOperationException("IREE does not expose equivalent optimized HLO and executable memory estimates");
    }

    private Code requireCode(Executable executable) {
        if (!(executable instanceof IreeClient.Code code) || code.owner() != this)
            throw new IllegalArgumentException("Foreign IREE executable");
        if (code.released) throw new IllegalStateException("IREE executable is closed");
        return code;
    }

    private Value requireValue(Buffer buffer) {
        if (!(buffer instanceof IreeClient.Value value) || value.owner() != this)
            throw new IllegalArgumentException("Foreign IREE buffer");
        if (value.released) throw new IllegalStateException("IREE buffer is closed");
        return value;
    }

    private void requireOpen() { if (closed) throw new IllegalStateException("IREE client is closed"); }
    private static void requireOrdinal(int ordinal) {
        if (ordinal != 0) throw new IllegalArgumentException("IREE supports only selected device ordinal 0; cross-device copy is unsupported");
    }
    private static void requireHandle(MemorySegment pointer, String name) {
        if (pointer.equals(MemorySegment.NULL)) throw new IllegalStateException("IREE returned null " + name + " without an error");
    }

    private static long extent(TensorDescriptor descriptor, int axis) {
        return descriptor.shape().dimension(axis).staticSize().orElseThrow(() ->
                new IllegalArgumentException("IREE requires fully static tensor shapes"));
    }

    private static long bytes(TensorDescriptor descriptor) {
        dtype(descriptor.dataType());
        long count = 1;
        for (int axis = 0; axis < descriptor.shape().rank(); axis++) count = Math.multiplyExact(count, extent(descriptor, axis));
        return Math.multiplyExact(count, descriptor.dataType().bitWidth() / Byte.SIZE);
    }

    private static int dtype(DataType type) {
        return switch (type) {
            case BOOL -> 0;
            case INT32 -> 3;
            case INT64 -> 4;
            case FLOAT16 -> 9;
            case BFLOAT16 -> 10;
            case FLOAT32 -> 11;
            case FLOAT64 -> 12;
            case FLOAT8_E4M3, FLOAT8_E5M2 -> throw new UnsupportedOperationException("IREE native ABI does not support " + type);
        };
    }

    private static final class BufferHandle {
        final MemorySegment pointer;
        int references = 1;
        BufferHandle(MemorySegment pointer) { this.pointer = pointer; }
    }

    private final class Value implements Buffer {
        private final BufferHandle handle;
        private final TensorDescriptor descriptor;
        private final long length;
        private boolean released;
        private Value(BufferHandle handle, TensorDescriptor descriptor, long length) {
            this.handle = handle;
            this.descriptor = descriptor;
            this.length = length;
        }
        private IreeClient owner() { return IreeClient.this; }
        @Override public TensorDescriptor descriptor() { return descriptor; }
        @Override public long byteSize() { return length; }
        @Override public int deviceOrdinal() { return 0; }
        @Override public boolean isClosed() { synchronized (IreeClient.this) { return released; } }
        @Override public void close() {
            synchronized (IreeClient.this) {
                if (released) return;
                released = true;
                values.remove(this);
                if (--handle.references == 0) api.bufferRelease(handle.pointer);
            }
        }
    }

    private final class Code implements Executable {
        private final MemorySegment pointer;
        private final List<TensorDescriptor> inputs, outputs;
        private final Path directory;
        private final Arena invocation = Arena.ofShared();
        private final MemorySegment inputPointers, outputPointers, error;
        private boolean released;
        private Code(MemorySegment pointer, StableHloModule module, Path directory) {
            this.pointer = pointer;
            this.inputs = module.inputs();
            this.outputs = module.outputs();
            this.directory = directory;
            try {
                inputPointers = invocation.allocate(ADDRESS, Math.max(1, inputs.size()));
                outputPointers = invocation.allocate(ADDRESS, Math.max(1, outputs.size()));
                error = invocation.allocate(ADDRESS);
            } catch (RuntimeException | Error failure) {
                invocation.close();
                throw failure;
            }
        }
        private IreeClient owner() { return IreeClient.this; }
        @Override public List<TensorDescriptor> inputs() { return inputs; }
        @Override public List<TensorDescriptor> outputs() { return outputs; }
        @Override public int deviceOrdinal() { return 0; }
        @Override public boolean isClosed() { synchronized (IreeClient.this) { return released; } }
        @Override public void close() {
            synchronized (IreeClient.this) {
                if (released) return;
                released = true;
                codes.remove(this);
                try { api.executableRelease(pointer); }
                finally {
                    invocation.close();
                    try { NativeResources.deleteTree(directory); }
                    catch (IOException failure) { throw new UncheckedIOException("Cannot remove IREE code files", failure); }
                }
            }
        }
    }

    private static void removeDirectory(Path directory, Throwable failure) {
        try { NativeResources.deleteTree(directory); }
        catch (IOException cleanup) { failure.addSuppressed(cleanup); }
    }

    @Override public synchronized void close() {
        if (closed) return;
        closed = true;
        Throwable failure = null;
        for (Code code : codes.toArray(Code[]::new)) failure = close(code, failure);
        for (Value value : values.toArray(Value[]::new)) failure = close(value, failure);
        try { api.contextRelease(context); }
        catch (RuntimeException | Error cleanup) { failure = combine(failure, cleanup); }
        failure = close(api, failure);
        failure = close(resources, failure);
        if (failure instanceof Error error) throw error;
        if (failure instanceof RuntimeException runtime) throw runtime;
        if (failure != null) throw new IllegalStateException("Cannot close IREE client", failure);
    }

    private static Throwable close(AutoCloseable resource, Throwable failure) {
        try { resource.close(); }
        catch (Throwable cleanup) { return combine(failure, cleanup); }
        return failure;
    }
    private static Throwable combine(Throwable failure, Throwable cleanup) {
        if (failure == null) return cleanup;
        failure.addSuppressed(cleanup);
        return failure;
    }
}
