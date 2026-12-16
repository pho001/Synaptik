package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.stablehlo.StatefulProgram;

import java.util.List;

/**
 * Owns one transition's user publications and unclaimed next state. Closing releases both unless
 * takeState transferred that state to the caller. The transferred state's independent buffer leases
 * outlive this result, its compiled function and the previous state (but not their owning runtime).
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="stateTransition"}
 */
public final class StatefulResult implements AutoCloseable {
    private final DeviceRuntime owner;
    private final StatefulProgram module;
    private final ExecutionResult result;
    private DeviceState next;
    private List<DeviceBuffer> outputs;
    private boolean closed;

    StatefulResult(DeviceRuntime owner, StatefulProgram module, ExecutionResult result, DeviceState next) {
        this.owner = owner;
        this.module = module;
        this.result = result;
        this.next = next;
    }

    /** {@return immutable transition metadata and state bindings} */
    public StatefulProgram module() { return module; }
    /** {@return whether this result or its runtime has closed} */
    public boolean isClosed() { synchronized (owner) { return closed || owner.isClosed(); } }

    /** {@return borrowed user forward publications only; appended state updates stay private} */
    public List<DeviceBuffer> outputs() {
        synchronized (owner) {
            requireOpen();
            if (outputs == null) outputs = result.forwardOutputs().subList(0, module.forwardOutputCount());
            return outputs;
        }
    }

    /**
     * {@return borrowed gradient buffer; retain to keep it after result closure}
     * @param requestIndex zero-based captured gradient-request position
     * @param targetIndex zero-based target position within that request
     */
    public DeviceBuffer gradient(int requestIndex, int targetIndex) {
        synchronized (owner) {
            requireOpen();
            return result.gradient(requestIndex, targetIndex);
        }
    }

    /**
     * Borrows the unclaimed next state; closing this result also closes that borrowed state.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="borrowNextState"}
     * @return result-owned next state; takeState transfers it, retain(name) retains only one value
     */
    public DeviceState nextState() {
        synchronized (owner) {
            requireOpen();
            if (next == null) throw new IllegalStateException("Next state was already transferred");
            next.requireOpen();
            return next;
        }
    }

    /**
     * Transfers ownership exactly once; result closure no longer closes this state.
     * @return next state now owned by the caller, valid until it or its runtime closes
     * @throws IllegalStateException if the state was already transferred or the result is closed
     */
    public DeviceState takeState() {
        synchronized (owner) {
            DeviceState state = nextState();
            next = null;
            return state;
        }
    }

    private void requireOpen() {
        owner.requireOpen();
        if (closed) throw new IllegalStateException("Stateful result is closed");
    }

    /** Releases publications and any unclaimed next state; transferred state leases survive. */
    @Override public void close() {
        synchronized (owner) {
            owner.requireNotNotifying();
            if (closed) return;
            closed = true;
            Throwable failure = null;
            try { result.close(); }
            catch (RuntimeException | Error cleanup) { failure = cleanup; }
            if (next != null) {
                try { next.close(); }
                catch (RuntimeException | Error cleanup) {
                    if (failure == null) failure = cleanup;
                    else if (failure != cleanup) failure.addSuppressed(cleanup);
                }
                next = null;
            }
            if (failure instanceof Error error) throw error;
            if (failure != null) throw (RuntimeException) failure;
        }
    }
}
