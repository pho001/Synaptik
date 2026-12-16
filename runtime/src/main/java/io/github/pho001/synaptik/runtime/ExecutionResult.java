package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.stablehlo.StableHloModule;

import java.util.ArrayList;
import java.util.List;

/**
 * Owns one checked invocation's device outputs, excluding its private error status.
 * Keep this result open while borrowing its buffers as inputs to another invocation.
 * Forward/gradient aliases return the same physical buffer; close frees each output once.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="executeGradient"}
 */
public final class ExecutionResult implements AutoCloseable {
    final DeviceRuntime owner;
    final DeviceRuntime.Entry entry;
    final List<DeviceBuffer> buffers;
    boolean closed;
    private List<DeviceBuffer> forward;

    ExecutionResult(DeviceRuntime owner, DeviceRuntime.Entry entry, List<DeviceBuffer> buffers) {
        this.owner = owner;
        this.entry = entry;
        this.buffers = List.copyOf(buffers);
    }

    /** {@return immutable StableHLO module with ABI metadata for this checked invocation} */
    public StableHloModule module() { return entry.module; }
    /** {@return whether this result or its owning runtime has closed} */
    public boolean isClosed() { return owner.isClosed(this); }

    /** {@return borrowed physical outputs in ABI order, excluding private status; retain to outlive this result} */
    public List<DeviceBuffer> outputs() {
        synchronized (owner) {
            owner.requireOpen(this);
            return buffers;
        }
    }

    /** {@return borrowed forward publications in requested order, preserving physical aliases} */
    public List<DeviceBuffer> forwardOutputs() {
        synchronized (owner) {
            owner.requireOpen(this);
            if (forward == null) {
                var values = new ArrayList<DeviceBuffer>(entry.module.forwardResults().size());
                for (int slot : entry.module.forwardResults()) values.add(buffers.get(slot));
                forward = List.copyOf(values);
            }
            return forward;
        }
    }

    /**
     * {@return borrowed physical gradient buffer; retain it to survive result closure}
     * @param requestIndex zero-based gradient request position during capture
     * @param targetIndex zero-based target position within that request
     * @throws IllegalArgumentException if this request/target publication does not exist
     */
    public DeviceBuffer gradient(int requestIndex, int targetIndex) {
        synchronized (owner) {
            owner.requireOpen(this);
            return buffers.get(entry.gradientSlot(requestIndex, targetIndex));
        }
    }

    /** Releases each owned physical output once; independent retained leases survive. */
    @Override public void close() { owner.release(this); }
}
