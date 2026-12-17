package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.util.Arrays;
import java.util.Map;
import java.util.Objects;

/**
 * One owned, immutable version of named device values. Execution returns a new version, never
 * mutates this one. Versions can share native allocations through independently closeable leases.
 * Runtime closure invalidates all versions. Snapshotting is an explicit cold host readback.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="stateLeases"}
 */
public final class DeviceState implements AutoCloseable {
    final DeviceRuntime owner;
    final StateSchema schema;
    final DeviceBuffer[] buffers;
    private final Device device;
    private boolean closed;

    DeviceState(DeviceRuntime owner, StateSchema schema, DeviceBuffer[] buffers, Device device) {
        this.owner = owner;
        this.schema = schema;
        this.buffers = buffers;
        this.device = device;
    }

    static DeviceState upload(DeviceRuntime owner, StateSnapshot snapshot) {
        return upload(owner, snapshot, owner.device());
    }

    static DeviceState upload(DeviceRuntime owner, StateSnapshot snapshot, Device device) {
        var schema = snapshot.schema();
        var entries = schema.entries();
        var validated = new MemorySegment[entries.size()];
        for (int i = 0; i < validated.length; i++) validated[i] = snapshot.data(entries.get(i).name());
        return uploadValidated(owner, schema, validated, device);
    }

    static DeviceState upload(DeviceRuntime owner, StateSchema schema, Map<String, MemorySegment> sources) {
        return upload(owner, schema, sources, owner.device());
    }

    static DeviceState upload(DeviceRuntime owner, StateSchema schema, Map<String, MemorySegment> sources, Device device) {
        Objects.requireNonNull(schema, "schema");
        Objects.requireNonNull(sources, "sources");
        var entries = schema.entries();
        if (sources.size() != entries.size()) throw new IllegalArgumentException("State values differ from schema names");
        // Capture every admitted segment before a transfer can run user trace callbacks.
        var validated = new MemorySegment[entries.size()];
        for (int i = 0; i < validated.length; i++) {
            var entry = entries.get(i);
            var source = sources.get(entry.name());
            if (source == null) throw new IllegalArgumentException("Missing state value: " + entry.name());
            if (source.byteSize() != entry.byteSize()) throw new IllegalArgumentException("Wrong state byte size: " + entry.name());
            if (!source.scope().isAlive()) throw new IllegalStateException("State source is closed: " + entry.name());
            if (!source.isAccessibleBy(Thread.currentThread())) throw new WrongThreadException("State source is thread-inaccessible: " + entry.name());
            try {
                entry.descriptor().requireCanonicalLanes(source);
            } catch (IllegalArgumentException invalid) {
                throw new IllegalArgumentException("Invalid state value " + entry.name() + ": " + invalid.getMessage(), invalid);
            }
            validated[i] = source;
        }
        owner.requireOpen(); // The supplied map can call user code while resolving a segment.
        return uploadValidated(owner, schema, validated, device);
    }

    private static DeviceState uploadValidated(DeviceRuntime owner, StateSchema schema,
                                               MemorySegment[] sources, Device device) {
        var buffers = new DeviceBuffer[sources.length];
        try {
            for (int i = 0; i < buffers.length; i++) {
                var entry = schema.entries().get(i);
                buffers[i] = owner.uploadValidated(device, entry.descriptor(), sources[i]);
            }
            return new DeviceState(owner, schema, buffers, device);
        } catch (RuntimeException | Error failure) {
            closeBuffers(buffers, failure);
            throw failure;
        }
    }

    static DeviceState retain(DeviceRuntime owner, StateSchema schema, Map<String, DeviceBuffer> sources, Device device) {
        Objects.requireNonNull(schema, "schema");
        Objects.requireNonNull(sources, "sources");
        if (sources.size() != schema.entries().size()) throw new IllegalArgumentException("State values differ from schema names");
        for (var entry : schema.entries()) {
            var source = sources.get(entry.name());
            if (source == null) throw new IllegalArgumentException("Missing state value: " + entry.name());
            if (source.owner != owner) throw new IllegalArgumentException("State value belongs to another XLA runtime: " + entry.name());
            if (source.isClosed()) throw new IllegalStateException("State value is closed: " + entry.name());
            if (source.device() != device) throw new IllegalArgumentException("State value is on another XLA device: " + entry.name());
            if (!entry.descriptor().equals(source.descriptor())) {
                throw new IllegalArgumentException("State value descriptor differs: " + entry.name());
            }
        }
        var buffers = new DeviceBuffer[schema.entries().size()];
        try {
            for (int i = 0; i < buffers.length; i++) buffers[i] = sources.get(schema.entries().get(i).name()).retain();
            return new DeviceState(owner, schema, buffers, device);
        } catch (RuntimeException | Error failure) {
            closeBuffers(buffers, failure);
            throw failure;
        }
    }

    /** {@return immutable canonical names, roles and descriptors of this version} */
    public StateSchema schema() { return schema; }
    /** {@return device shared by all values in this version} */
    public Device device() { return device; }
    /** {@return whether this version or its owning runtime has closed} */
    public boolean isClosed() { synchronized (owner) { return closed || owner.isClosed(); } }

    /**
     * {@return independent buffer lease; closing it cannot invalidate this state}
     * @param name exact schema entry name, not an ordinal
     */
    public DeviceBuffer retain(String name) {
        synchronized (owner) {
            requireOpen();
            return buffers[schema.indexOf(name)].retain();
        }
    }

    /**
     * {@return new owned version retaining all values; no transfers, mutation or ownership consumption}
     * @param name exact schema entry to replace in the new version
     * @param replacement borrowed live buffer on the same runtime/device with the declared descriptor
     */
    public DeviceState withValue(String name, DeviceBuffer replacement) {
        synchronized (owner) {
            requireOpen();
            int index = replacementIndex(name, replacement);
            var next = new DeviceBuffer[buffers.length];
            next[index] = replacement;
            return retainVersion(next);
        }
    }

    /**
     * Retains one new state version with all named replacements, sharing the untouched allocations.
     * No transfers or mutation occur, and replacement buffers remain caller-owned.
     * @param replacements exact state names mapped to borrowed live buffers of the declared descriptors
     * @return independently closeable state version on the same runtime and device
     */
    public DeviceState withValues(Map<String, DeviceBuffer> replacements) {
        synchronized (owner) {
            requireOpen();
            Objects.requireNonNull(replacements, "replacements");
            var next = new DeviceBuffer[buffers.length];
            for (var entry : replacements.entrySet()) {
                var replacement = entry.getValue();
                next[replacementIndex(entry.getKey(), replacement)] = replacement;
            }
            return retainVersion(next);
        }
    }

    /**
     * Retains a new version overlaying all values from an exact state subset.
     * Both states remain caller-owned; no native values are copied.
     * @param subset open state on the same runtime and device with matching named declarations
     * @return independently closeable new version of this full schema
     */
    public DeviceState withState(DeviceState subset) {
        synchronized (owner) {
            requireOpen();
            Objects.requireNonNull(subset, "subset");
            if (subset.owner != owner || subset.device != device) {
                throw new IllegalArgumentException("Replacement state belongs to another runtime or device");
            }
            subset.requireOpen();
            var next = new DeviceBuffer[buffers.length];
            for (int i = 0; i < subset.buffers.length; i++) {
                var entry = subset.schema.entries().get(i);
                int index = schema.indexOf(entry.name());
                if (!entry.equals(schema.entries().get(index))) {
                    throw new IllegalArgumentException("Replacement state declaration differs: " + entry.name());
                }
                next[index] = subset.buffers[i];
            }
            return retainVersion(next);
        }
    }

    private int replacementIndex(String name, DeviceBuffer replacement) {
        int index = schema.indexOf(name);
        Objects.requireNonNull(replacement, "replacement");
        if (replacement.owner != owner) throw new IllegalArgumentException("Replacement belongs to another XLA runtime");
        if (replacement.isClosed()) throw new IllegalStateException("Replacement buffer is closed");
        if (replacement.device() != device) throw new IllegalArgumentException("Replacement is on another XLA device");
        if (!schema.entries().get(index).descriptor().equals(replacement.descriptor())) {
            throw new IllegalArgumentException("Replacement descriptor differs: " + name);
        }
        return index;
    }

    private DeviceState retainVersion(DeviceBuffer[] next) {
        int i = 0;
        try {
            for (; i < next.length; i++) {
                next[i] = (next[i] == null ? buffers[i] : next[i]).retain();
            }
            return new DeviceState(owner, schema, next, device);
        } catch (RuntimeException | Error failure) {
            // Only the prefix holds owned leases; the unused replacements are still borrowed.
            Arrays.fill(next, i, next.length, null);
            closeBuffers(next, failure);
            throw failure;
        }
    }

    /**
     * Retains an independently closeable view of an exact subset of this state's declarations.
     * Names, roles and descriptors must match; no native data is allocated, copied or downloaded.
     * The complete subset is checked before any leases are created. Closing either version
     * cannot invalidate the other; both remain bounded by their owning runtime's lifetime.
     * @param projection immutable subset schema, including an empty schema, never null
     * @return new state view owning independent leases of the selected device values
     * @throws NullPointerException if projection is null
     * @throws IllegalArgumentException if an entry is missing or its role/descriptor differs
     * @throws IllegalStateException if this state/runtime is closed or a trace callback reenters
     */
    public DeviceState project(StateSchema projection) {
        synchronized (owner) {
            requireOpen();
            Objects.requireNonNull(projection, "projection");
            int[] indices = new int[projection.entries().size()];
            for (int i = 0; i < indices.length; i++) {
                var selected = projection.entries().get(i);
                int index = schema.indexOf(selected.name());
                if (!selected.equals(schema.entries().get(index))) {
                    throw new IllegalArgumentException("Projected state declaration differs: " + selected.name());
                }
                indices[i] = index;
            }
            var selected = new DeviceBuffer[indices.length];
            try {
                for (int i = 0; i < selected.length; i++) selected[i] = buffers[indices[i]].retain();
                return new DeviceState(owner, projection, selected, device);
            } catch (RuntimeException | Error failure) {
                closeBuffers(selected, failure);
                throw failure;
            }
        }
    }

    /**
     * Downloads a detached, read-only host snapshot; it survives state/runtime closure.
     * Heap snapshot entries obey the Java byte-array ceiling; large device values can be read
     * through a retained buffer's MemorySegment transfer API instead.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="snapshotNamedState"}
     * @return detached snapshot in canonical schema order; closing it is not required
     */
    public StateSnapshot snapshot() {
        synchronized (owner) {
            requireOpen();
            try {
                return StateSnapshot.read(schema, (entry, destination) ->
                        destination.write(buffers[schema.indexOf(entry.name())].toHost()));
            } catch (IOException failure) {
                throw new UncheckedIOException("Cannot assemble device state snapshot", failure);
            }
        }
    }

    void requireOpen() {
        owner.requireOpen();
        if (closed) throw new IllegalStateException("XLA state is closed");
    }

    /** Releases this version's independent buffer leases without closing other versions. */
    @Override public void close() {
        synchronized (owner) {
            owner.requireNotNotifying();
            if (closed) return;
            closed = true;
            closeBuffers(buffers, null);
        }
    }

    static void closeBuffers(DeviceBuffer[] buffers, Throwable primary) {
        Throwable failure = primary;
        for (int i = buffers.length - 1; i >= 0; i--) {
            if (buffers[i] == null) continue;
            try { buffers[i].close(); }
            catch (RuntimeException | Error cleanup) {
                if (failure == null) failure = cleanup;
                else if (failure != cleanup) failure.addSuppressed(cleanup);
            }
        }
        if (primary == null && failure != null) {
            if (failure instanceof Error error) throw error;
            throw (RuntimeException) failure;
        }
    }
}
