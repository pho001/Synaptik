package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.spi.BackendClient;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.stablehlo.StableHloModule.GradientResult;
import io.github.pho001.synaptik.stablehlo.StatefulProgram;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.trace.TraceCacheStatus;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceOutcome;
import io.github.pho001.synaptik.trace.TracePayload;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.trace.TraceSpan;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Supplier;

import static java.lang.foreign.ValueLayout.JAVA_INT;

/**
 * Owns one backend client and all of its compiled executables and device values. Operations are
 * synchronous and serialized, including close, but may be invoked from different Java threads.
 * Input memory/lists must remain accessible and unmodified for the duration of a call.
 * No invocation donates its inputs. Runtime close invalidates every remaining child.
 *
 * <p>The exact-module cache shares code between live function leases. The last lease releases
 * its executable: there is no unbounded idle cache, disk cache or process-global program registry.
 * The runtime scope fixes the devices, native build and compilation policy. Trace sinks
 * must be nonblocking and cannot reenter this runtime's execution or resource-mutating methods.</p>
 * <p>Loaded native libraries may have a wider provider-defined scope: XLA caches PJRT libraries
 * for the process, while IREE owns its private library/installation per client. Closing this runtime
 * invalidates all public children regardless of that installation lifetime.</p>
 * <p>Typical capture/lower/compile/execute and explicit readback:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="executeGradient"}
 */
public final class DeviceRuntime implements AutoCloseable {
    private static final AtomicLong RUNTIME_IDS = new AtomicLong();
    private static final Comparator<GradientResult> GRADIENT_ORDER =
            Comparator.comparingInt(GradientResult::requestIndex)
                    .thenComparingInt(GradientResult::targetIndex);

    private final BackendClient client;
    private final List<Device> devices;
    private final Device device;
    private final TraceContext trace;
    private final long id;
    private record ModuleKey(StableHloModule module, Device device) {}
    private final Map<ModuleKey, Entry> programs = new HashMap<>();
    private long nextExecutableId;
    private long nextBufferId;
    private boolean closed;
    private boolean notifying;
    private int activeOperations;
    private Throwable closeFailure;
    private Arena statusArena;
    private MemorySegment statusMemory;

    static final class Entry {
        final StableHloModule module;
        final BackendClient.Executable executable;
        final Device device;
        final long id;
        final GradientResult[] gradients;
        int leases;

        Entry(StableHloModule module, BackendClient.Executable executable, Device device, long id,
              GradientResult[] gradients) {
            this.module = module;
            this.executable = executable;
            this.device = device;
            this.id = id;
            this.gradients = gradients;
        }

        int gradientSlot(int request, int target) {
            if (request < 0 || target < 0) throw new IllegalArgumentException("Negative gradient publication slot");
            int low = 0, high = gradients.length - 1;
            while (low <= high) {
                int middle = (low + high) >>> 1;
                var gradient = gradients[middle];
                int comparison = Integer.compare(request, gradient.requestIndex());
                if (comparison == 0) comparison = Integer.compare(target, gradient.targetIndex());
                if (comparison == 0) return gradient.resultIndex();
                if (comparison < 0) high = middle - 1;
                else low = middle + 1;
            }
            throw new IllegalArgumentException("No gradient publication for request " + request + ", target " + target);
        }
    }

    /**
     * Takes ownership of an already opened native client.
     * Provider implementations normally call this constructor; applications use {@link Runtimes}.
     * If device enumeration/default selection fails, the client is closed before propagating failure.
     * @param client owned native implementation; must enumerate actual addressable devices and their lowering targets
     * @param defaultOrdinal position in the client's addressable devices, not a native device id
     * @param trace nonblocking runtime observer; callbacks cannot reenter resource-mutating operations
     */
    public DeviceRuntime(BackendClient client, int defaultOrdinal, TraceContext trace) {
        this.trace = Objects.requireNonNull(trace, "trace");
        id = trace == TraceContext.disabled() ? 0 : RUNTIME_IDS.incrementAndGet();
        this.client = Objects.requireNonNull(client, "client");
        try {
            var addressable = client.devices();
            var platform = client.platform();
            var found = new ArrayList<Device>(addressable.size());
            for (int i = 0; i < addressable.size(); i++) {
                var nativeDevice = addressable.get(i);
                found.add(new Device(this, i, nativeDevice.id(), platform, nativeDevice.kind(), nativeDevice.target()));
            }
            devices = List.copyOf(found);
            device = devices.get(defaultOrdinal);
        } catch (RuntimeException | Error failure) {
            try { client.close(); }
            catch (RuntimeException | Error cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    /** {@return immutable actual addressable devices; identities are scoped to this runtime} */
    public List<Device> devices() { return devices; }
    /** {@return selected default device used by overloads without an explicit device} */
    public Device device() { return device; }
    /** {@return whether close has invalidated this runtime and its children} */
    public synchronized boolean isClosed() { return closed; }

    /**
     * Admits a higher-level operation before it changes its own lifecycle or state.
     * This performs no native work and rejects both a closed runtime and synchronous trace reentry.
     * @throws IllegalStateException if this runtime is closed or is notifying a trace sink
     */
    public synchronized void checkAccess() {
        requireOpen();
    }

    /**
     * Runs a synchronous operation while borrowing this open runtime. Nested operations are
     * allowed, but none can close this runtime before the outermost operation has finished.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="runtimeOperation"}
     * @param operation synchronous work on the calling thread, not retained beyond this call
     * @param <T> result type of the operation
     * @return the result of the operation
     * @throws IllegalStateException if this runtime is closed or is notifying a native trace sink
     */
    public synchronized <T> T withOperation(Supplier<T> operation) {
        requireOpen();
        activeOperations++;
        try {
            return operation.get();
        } finally {
            activeOperations--;
        }
    }

    /**
     * {@return detached StableHLO module for the default device; tracing disabled, no native compile}
     * @param graph captured logical publications with already concrete dimensions
     */
    public StableHloModule lower(CapturedGraph graph) { return lower(graph, ShapeBindings.empty(), TraceContext.disabled()); }
    /**
     * {@return detached StableHLO module for the default device; no native executable is created}
     * @param graph captured logical publications with concrete dimensions
     * @param trace observer for specialization/lowering, independent of runtime compilation tracing
     */
    public StableHloModule lower(CapturedGraph graph, TraceContext trace) { return lower(graph, ShapeBindings.empty(), trace); }
    /**
     * {@return detached StableHLO module for the default device; tracing disabled}
     * @param graph captured logical publications, possibly with symbolic dimensions
     * @param bindings concrete substitutions resolving every required symbolic dimension
     */
    public StableHloModule lower(CapturedGraph graph, ShapeBindings bindings) { return lower(graph, bindings, TraceContext.disabled()); }
    /**
     * {@return detached StableHLO module for the default device}
     * @param graph captured logical graph, including any prepared gradient publications
     * @param bindings concrete substitutions used by specialization
     * @param trace specialization/lowering observer; no backend compilation occurs
     */
    public StableHloModule lower(CapturedGraph graph, ShapeBindings bindings, TraceContext trace) {
        return withOperation(() -> StableHloLowering.lower(graph, bindings, device.target(), trace));
    }

    /**
     * {@return detached program and bindings for the default device; tracing disabled, no native compile}
     * @param graph captured pure state transition with concrete dimensions
     */
    public StatefulProgram lower(StatefulGraph graph) { return lower(graph, ShapeBindings.empty(), TraceContext.disabled()); }
    /**
     * {@return detached checked program and physical state bindings for the default device}
     * @param graph captured pure state transition with concrete dimensions
     * @param trace specialization/lowering observer
     */
    public StatefulProgram lower(StatefulGraph graph, TraceContext trace) { return lower(graph, ShapeBindings.empty(), trace); }
    /**
     * {@return detached checked program and physical state bindings for the default device; tracing disabled}
     * @param graph captured pure state transition, possibly dimension-polymorphic
     * @param bindings concrete substitutions resolving required symbols
     */
    public StatefulProgram lower(StatefulGraph graph, ShapeBindings bindings) { return lower(graph, bindings, TraceContext.disabled()); }
    /**
     * {@return detached static program and schema-ordered physical state bindings for the default device}
     * @param graph logical state transition, not mutable device state
     * @param bindings concrete shape substitutions for specialization
     * @param trace specialization/lowering observer
     */
    public StatefulProgram lower(StatefulGraph graph, ShapeBindings bindings, TraceContext trace) {
        return withOperation(() -> StableHloLowering.lower(graph, bindings, device.target(), trace));
    }

    /**
     * {@return independent code lease on the default device; equal live modules share native code}
     * @param module detached StableHLO module
     * @throws IllegalArgumentException if the module's lowering target is incompatible with the default device
     */
    public synchronized CompiledFunction compile(StableHloModule module) {
        return compile(module, device);
    }

    /**
     * {@return owned code lease; the last close releases native code, without an idle executable cache}
     * @param module detached StableHLO module; portable modules can be compiled on any device
     * @param device actual device from this runtime's devices list
     * @throws IllegalArgumentException if the device belongs to another runtime or the module's lowering target is incompatible
     */
    public CompiledFunction compile(StableHloModule module, Device device) {
        return withOperation(() -> compileOpen(module, device));
    }

    private CompiledFunction compileOpen(StableHloModule module, Device device) {
        Objects.requireNonNull(module, "module");
        requireDevice(device);
        TraceSpan span = trace.start(TracePhase.COMPILE);
        Entry entry;
        TraceCacheStatus cache;
        CompiledFunction result;
        try {
            if (!device.target().accepts(module.target())) {
                throw new IllegalArgumentException("Module lowered for " + module.target()
                        + " is incompatible with device target " + device.target());
            }
            var key = new ModuleKey(module, device);
            entry = programs.get(key);
            cache = entry == null ? TraceCacheStatus.MISS : TraceCacheStatus.HIT;
            if (entry == null) {
                var gradients = module.gradients().toArray(GradientResult[]::new);
                Arrays.sort(gradients, GRADIENT_ORDER);
                for (int i = 1; i < gradients.length; i++) {
                    if (GRADIENT_ORDER.compare(gradients[i - 1], gradients[i]) == 0) {
                        throw new IllegalArgumentException("Duplicate gradient publication slot");
                    }
                }
                var executable = client.compile(module, device.ordinal());
                entry = new Entry(module, executable, device, id == 0 ? 0 : ++nextExecutableId, gradients);
                try { programs.put(key, entry); }
                catch (RuntimeException | Error failure) {
                    try { executable.close(); }
                    catch (RuntimeException | Error cleanup) { failure.addSuppressed(cleanup); }
                    throw failure;
                }
            }
            entry.leases = Math.incrementExact(entry.leases);
            result = new CompiledFunction(this, entry);
        } catch (RuntimeException | Error failure) {
            if (span != null) complete(span, TraceOutcome.FAILURE, null, failure);
            throw failure;
        }
        if (span != null) {
            try {
                complete(span, TraceOutcome.SUCCESS, new TracePayload.Compilation(id, entry.id,
                        cache, module.inputs().size(), module.outputs().size()), null);
            } catch (RuntimeException | Error failure) {
                try { result.close(); }
                catch (RuntimeException | Error cleanup) { if (cleanup != failure) failure.addSuppressed(cleanup); }
                throw failure;
            }
        }
        return result;
    }

    /**
     * {@return owned pure-transition function on the default device, sharing equal live native code}
     * @param module static checked StableHLO program plus schema-ordered state bindings
     * @throws IllegalArgumentException if the module's lowering target is incompatible with the default device
     */
    public synchronized StatefulFunction compile(StatefulProgram module) {
        return compile(module, device);
    }

    /**
     * {@return owned pure-transition function; closing it does not close states or results}
     * @param module static checked StableHLO program and state bindings, not the current device state
     * @param device actual device belonging to this runtime
     * @throws IllegalArgumentException if the device belongs to another runtime or the module's lowering target is incompatible
     */
    public StatefulFunction compile(StatefulProgram module, Device device) {
        return withOperation(() -> {
            requireDevice(device);
            return new StatefulFunction(this, Objects.requireNonNull(module, "module"), device);
        });
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="snapshotNamedState"}
     * @param snapshot detached host values matching their schema; borrowed only during upload
     * @return independently owned immutable state on the default device; snapshot remains usable
     */
    public synchronized DeviceState uploadState(StateSnapshot snapshot) {
        requireOpen();
        return DeviceState.upload(this, Objects.requireNonNull(snapshot, "snapshot"));
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="snapshotNamedState"}
     * @param device target device belonging to this runtime
     * @param snapshot detached host state borrowed during synchronous transfer
     * @return independently owned immutable device state
     */
    public synchronized DeviceState uploadState(Device device, StateSnapshot snapshot) {
        requireOpen();
        requireDevice(device);
        return DeviceState.upload(this, Objects.requireNonNull(snapshot, "snapshot"), device);
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="uploadNamedState"}
     * @param device target device belonging to this runtime
     * @param schema canonical names/roles/descriptors for the supplied values
     * @param values exact-name map of accessible exact-size native-endian row-major segments
     * @return owned immutable state after synchronous uploads; host segments are no longer borrowed
     */
    public synchronized DeviceState uploadState(Device device, StateSchema schema, Map<String, MemorySegment> values) {
        requireOpen();
        requireDevice(device);
        return DeviceState.upload(this, schema, values, device);
    }

    /**
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="uploadNamedState"}
     * @param schema canonical declarations defining exact names and byte counts
     * @param values exact-name map of host segments, borrowed until synchronous upload completes
     * @return owned immutable state on the default device; permits values larger than Java arrays
     */
    public synchronized DeviceState uploadState(StateSchema schema, Map<String, MemorySegment> values) {
        requireOpen();
        return DeviceState.upload(this, schema, values);
    }

    /**
     * {@return state owning independent leases, without transfer or mutation}
     * @param schema exact declarations for the supplied named values
     * @param values borrowed live buffers on the default device with exactly matching descriptors
     */
    public synchronized DeviceState retainState(StateSchema schema, Map<String, DeviceBuffer> values) {
        return retainState(device, schema, values);
    }

    /**
     * {@return independently closeable state retaining the same allocations}
     * @param device device to which every supplied buffer must belong
     * @param schema exact declarations defining canonical state order
     * @param values borrowed buffers indexed by exact state names; no ownership is consumed
     */
    public synchronized DeviceState retainState(Device device, StateSchema schema, Map<String, DeviceBuffer> values) {
        requireOpen();
        requireDevice(device);
        return DeviceState.retain(this, schema, values, device);
    }

    /**
     * {@return owned buffer on the default device after synchronous upload}
     * @param descriptor concrete dtype and shape defining the exact required byte count
     * @param source borrowed dense row-major native-endian bytes; must remain unchanged until return
     */
    public DeviceBuffer upload(TensorDescriptor descriptor, byte[] source) {
        return upload(descriptor, MemorySegment.ofArray(Objects.requireNonNull(source, "source")));
    }

    /**
     * {@return owned buffer on the default device after synchronous upload}
     * @param descriptor concrete dtype and shape, without implicit conversion
     * @param source exact-size accessible host segment borrowed until return; native memory avoids Java staging
     */
    public synchronized DeviceBuffer upload(TensorDescriptor descriptor, MemorySegment source) {
        return upload(device, descriptor, source);
    }

    /**
     * {@return owned target-device buffer after synchronous transfer}
     * @param device actual target device from this runtime
     * @param descriptor concrete dtype and shape defining the exact byte count
     * @param source borrowed native-endian row-major bytes, unchanged until return
     */
    public DeviceBuffer upload(Device device, TensorDescriptor descriptor, byte[] source) {
        return upload(device, descriptor, MemorySegment.ofArray(Objects.requireNonNull(source, "source")));
    }

    /**
     * {@return owned immutable device buffer}
     * Raw host lanes must be canonical: BOOL is 0 or 1, narrow INT32 values stay in range,
     * and encoded logical formats fit their declared code width.
     * @param device actual target device belonging to this runtime
     * @param descriptor concrete dtype and shape; provider support is validated without demotion
     * @param source exact-size host memory, accessible and unmodified until transfer returns
     */
    public synchronized DeviceBuffer upload(Device device, TensorDescriptor descriptor, MemorySegment source) {
        requireOpen();
        requireDevice(device);
        return transfer(device, descriptor, source, true);
    }

    // Only DeviceState calls this, under this runtime's lock, with prevalidated or snapshot-owned sources.
    DeviceBuffer uploadValidated(Device device, TensorDescriptor descriptor, MemorySegment source) {
        return transfer(device, descriptor, source, false);
    }

    private DeviceBuffer transfer(Device device, TensorDescriptor descriptor, MemorySegment source, boolean validate) {
        TraceSpan span = trace.start(TracePhase.HOST_TO_DEVICE);
        DeviceBuffer result;
        try {
            if (validate) {
                if (!descriptor.shape().isFullyStatic()) throw new IllegalArgumentException("Upload requires a static descriptor");
                long bytes = Math.multiplyExact(descriptor.shape().elementCount(), descriptor.dataType().bitWidth() / Byte.SIZE);
                if (source.byteSize() != bytes) throw new IllegalArgumentException("Wrong upload byte size: expected " + bytes);
                if (!source.scope().isAlive()) throw new IllegalStateException("Upload source is closed");
                if (!source.isAccessibleBy(Thread.currentThread()))
                    throw new WrongThreadException("Upload source is thread-inaccessible");
                descriptor.requireCanonicalLanes(source);
            }
            result = wrap(client.upload(descriptor, source, device.ordinal()));
        } catch (RuntimeException | Error failure) {
            if (span != null) complete(span, TraceOutcome.FAILURE, null, failure);
            throw failure;
        }
        if (span != null) complete(span, TraceOutcome.SUCCESS,
                new TracePayload.Transfer(id, result.value.id, result.byteSize()), null);
        return result;
    }

    /**
     * Requests a same-runtime device copy. The same device yields an independent lease on
     * the original immutable value without a native transfer. Distinct devices use a synchronous backend transfer.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="copyBetweenDevices"}
     * @param source borrowed live source buffer owned by this runtime
     * @param targetDevice target device belonging to this runtime
     * @return independently owned target-device value after synchronous completion
     * @throws IllegalArgumentException for foreign resources
     * @throws IllegalStateException if the runtime or source is closed
     * @throws UnsupportedOperationException if the backend cannot transfer between distinct devices
     */
    public synchronized DeviceBuffer copy(DeviceBuffer source, Device targetDevice) {
        requireOpen(source);
        requireDevice(targetDevice);
        int target = targetDevice.ordinal();
        if (source.value.nativeBuffer.deviceOrdinal() == target) return retainOpen(source);
        TraceSpan span = trace.start(TracePhase.DEVICE_TO_DEVICE);
        DeviceBuffer result;
        try {
            result = wrap(client.copy(source.value.nativeBuffer, target));
        } catch (RuntimeException | Error failure) {
            if (span != null) complete(span, TraceOutcome.FAILURE, null, failure);
            throw failure;
        }
        if (span != null) complete(span, TraceOutcome.SUCCESS,
                new TracePayload.Transfer(id, result.value.id, result.byteSize()), null);
        return result;
    }

    synchronized ExecutableInspection inspect(CompiledFunction function) {
        requireOpen(function);
        return client.inspect(function.entry.executable);
    }

    synchronized ExecutionResult execute(CompiledFunction function, List<DeviceBuffer> arguments) {
        requireOpen(function);
        TraceSpan span = trace.start(TracePhase.EXECUTE);
        var outputs = new ArrayList<DeviceBuffer>(function.entry.module.outputs().size());
        boolean rejected = false;
        ExecutionResult result;
        try {
            Objects.requireNonNull(arguments, "arguments");
            var inputs = new ArrayList<BackendClient.Buffer>(arguments.size());
            for (DeviceBuffer buffer : arguments) {
                requireOpen(buffer);
                inputs.add(buffer.value.nativeBuffer);
            }
            for (var buffer : client.execute(function.entry.executable, inputs)) outputs.add(wrap(buffer));
            StableHloModule module = function.entry.module;
            if (module.errorResult().isPresent()) {
                // Only the private four-byte status leaves the device automatically.
                try (DeviceBuffer status = outputs.removeLast()) {
                    if (statusArena == null) {
                        statusArena = Arena.ofShared();
                        statusMemory = statusArena.allocate(JAVA_INT);
                    }
                    download(status, statusMemory, span == null ? 0 : span.id());
                    int code = statusMemory.get(JAVA_INT, 0);
                    if (code != 0) {
                        if (code < 1 || code > module.runtimeChecks().size()) {
                            throw new IllegalStateException("Invalid device runtime status: " + code);
                        }
                        rejected = true;
                        throw new IllegalArgumentException(module.runtimeChecks().get(code - 1));
                    }
                }
            }
            result = new ExecutionResult(this, function.entry, outputs);
        } catch (RuntimeException | Error failure) {
            closeBuffers(outputs, failure);
            if (span != null) complete(span, rejected ? TraceOutcome.REJECTED : TraceOutcome.FAILURE,
                    rejected ? executionPayload(function.entry) : null, failure);
            throw failure;
        }
        if (span != null) complete(span, TraceOutcome.SUCCESS, executionPayload(function.entry), null);
        return result;
    }

    synchronized List<byte[]> run(CompiledFunction function, List<byte[]> arguments) {
        requireOpen(function);
        Objects.requireNonNull(arguments, "arguments");
        List<TensorDescriptor> descriptors = function.entry.module.inputs();
        if (arguments.size() != descriptors.size()) {
            throw new IllegalArgumentException("Expected " + descriptors.size() + " arguments, got " + arguments.size());
        }
        var inputs = new ArrayList<DeviceBuffer>(arguments.size());
        Throwable primary = null;
        try {
            for (int i = 0; i < arguments.size(); i++) inputs.add(upload(function.entry.device, descriptors.get(i), arguments.get(i)));
            try (ExecutionResult result = execute(function, inputs)) {
                var values = new ArrayList<byte[]>(result.buffers.size());
                for (DeviceBuffer buffer : result.buffers) values.add(download(buffer));
                return List.copyOf(values);
            }
        } catch (RuntimeException | Error failure) {
            primary = failure;
            throw failure;
        } finally {
            closeBuffers(inputs, primary);
        }
    }

    synchronized byte[] download(DeviceBuffer source) {
        requireOpen(source);
        TraceSpan span = trace.start(TracePhase.DEVICE_TO_HOST);
        byte[] result;
        try {
            result = client.download(source.value.nativeBuffer);
        } catch (RuntimeException | Error failure) {
            if (span != null) complete(span, TraceOutcome.FAILURE, null, failure);
            throw failure;
        }
        if (span != null) complete(span, TraceOutcome.SUCCESS,
                new TracePayload.Transfer(id, source.value.id, source.byteSize()), null);
        return result;
    }

    synchronized void download(DeviceBuffer source, MemorySegment destination) { download(source, destination, 0); }

    private void download(DeviceBuffer source, MemorySegment destination, long parentOperationId) {
        requireOpen(source);
        TraceSpan span = trace.start(TracePhase.DEVICE_TO_HOST, parentOperationId);
        try {
            client.download(source.value.nativeBuffer, destination);
        } catch (RuntimeException | Error failure) {
            if (span != null) complete(span, TraceOutcome.FAILURE, null, failure);
            throw failure;
        }
        if (span != null) complete(span, TraceOutcome.SUCCESS,
                new TracePayload.Transfer(id, source.value.id, source.byteSize()), null);
    }

    private DeviceBuffer wrap(BackendClient.Buffer buffer) {
        return new DeviceBuffer(this, buffer, id == 0 ? 0 : ++nextBufferId);
    }

    synchronized DeviceBuffer retain(DeviceBuffer buffer) {
        requireOpen(buffer);
        return retainOpen(buffer);
    }

    private DeviceBuffer retainOpen(DeviceBuffer buffer) {
        var retained = new DeviceBuffer(this, buffer.value);
        buffer.value.references = Math.incrementExact(buffer.value.references);
        return retained;
    }

    private TracePayload.Execution executionPayload(Entry entry) {
        return new TracePayload.Execution(id, entry.id, entry.module.inputs().size(), entry.module.outputs().size());
    }

    /** All completion callbacks run after native completion; forbid reentrant native mutations. */
    private void complete(TraceSpan span, TraceOutcome outcome, TracePayload payload, Throwable failure) {
        notifying = true;
        try {
            switch (outcome) {
                case SUCCESS -> span.success(payload);
                case FAILURE -> span.failure(failure);
                case REJECTED -> span.rejected(payload, failure);
            }
        } finally {
            notifying = false;
        }
    }

    void requireOpen() {
        if (closed) throw new IllegalStateException("device runtime is closed");
        requireNotNotifying();
    }

    void requireNotNotifying() {
        if (notifying) throw new IllegalStateException("A trace sink cannot reenter its device runtime");
    }


    private void requireDevice(Device device) {
        Objects.requireNonNull(device, "device");
        if (device.owner != this) throw new IllegalArgumentException("Device belongs to another device runtime");
    }
    private void requireOpen(CompiledFunction function) {
        requireOpen();
        if (function.owner != this || function.closed) throw new IllegalStateException("Compiled function is closed or foreign");
    }

    private void requireOpen(DeviceBuffer buffer) {
        requireOpen();
        Objects.requireNonNull(buffer, "buffer");
        if (buffer.owner != this) throw new IllegalArgumentException("Device buffer belongs to another device runtime");
        if (buffer.closed || buffer.value.nativeBuffer.isClosed()) throw new IllegalStateException("Device buffer is closed");
    }

    void requireOpen(ExecutionResult result) {
        requireOpen();
        if (result.owner != this || result.closed) throw new IllegalStateException("Execution result is closed or foreign");
    }

    synchronized boolean isClosed(CompiledFunction function) { return closed || function.closed; }
    synchronized boolean isClosed(DeviceBuffer buffer) { return closed || buffer.closed || buffer.value.nativeBuffer.isClosed(); }
    synchronized boolean isClosed(ExecutionResult result) { return closed || result.closed; }

    synchronized void release(CompiledFunction function) {
        requireNotNotifying();
        if (function.closed) return;
        function.closed = true;
        if (closed) return;
        Entry entry = function.entry;
        if (--entry.leases == 0) {
            programs.remove(new ModuleKey(entry.module, entry.device));
            entry.executable.close();
        }
    }

    synchronized void release(DeviceBuffer buffer) {
        requireNotNotifying();
        if (buffer.closed) return;
        buffer.closed = true;
        if (--buffer.value.references == 0) buffer.value.nativeBuffer.close();
    }

    synchronized void release(ExecutionResult result) {
        requireNotNotifying();
        if (result.closed) return;
        result.closed = true;
        closeBuffers(result.buffers, null);
    }

    private static void closeBuffers(List<DeviceBuffer> buffers, Throwable primary) {
        Throwable failure = primary;
        for (int i = buffers.size() - 1; i >= 0; i--) {
            try { buffers.get(i).close(); }
            catch (RuntimeException | Error cleanup) {
                if (failure == null) failure = cleanup;
                else if (failure != cleanup) failure.addSuppressed(cleanup);
            }
        }
        if (primary == null && failure != null) throw unchecked(failure);
    }

    /**
     * Rejects later operations, then releases every remaining native child and host scratch.
     * @throws IllegalStateException if called reentrantly while this runtime is in use
     */
    @Override public synchronized void close() {
        requireNotNotifying();
        if (activeOperations != 0) throw new IllegalStateException("Cannot close a device runtime during an active operation");
        if (closed) {
            if (closeFailure != null) throw unchecked(closeFailure);
            return;
        }
        closed = true;
        programs.clear();
        Throwable failure = null;
        try { client.close(); }
        catch (RuntimeException | Error cleanup) { failure = cleanup; }
        if (statusArena != null) {
            try { statusArena.close(); }
            catch (RuntimeException | Error cleanup) {
                if (failure == null) failure = cleanup;
                else if (failure != cleanup) failure.addSuppressed(cleanup);
            }
        }
        closeFailure = failure;
        if (failure != null) throw unchecked(failure);
    }

    private static RuntimeException unchecked(Throwable failure) {
        if (failure instanceof Error error) throw error;
        return (RuntimeException) failure;
    }
}
