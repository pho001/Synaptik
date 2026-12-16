package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.stablehlo.StatefulProgram;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * A compiled pure transition: previous named state plus ordered transient inputs yields user
 * publications and a new owned state version. Neither success nor rejection changes the old state.
 * Bindings are resolved once, not by name during each execution. Close releases only the code lease.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="stateTransition"}
 */
public final class StatefulFunction implements AutoCloseable {
    private final DeviceRuntime owner;
    private final StatefulProgram module;
    private final CompiledFunction function;
    private final int[] stateInputs;
    private final int[] updateResults;
    private final int[] dataInputs;
    private boolean closed;

    StatefulFunction(DeviceRuntime owner, StatefulProgram module, Device device) {
        this.owner = owner;
        this.module = module;
        int count = module.module().inputs().size();
        var bound = new boolean[count];
        stateInputs = new int[module.bindings().size()];
        updateResults = new int[stateInputs.length];
        for (int i = 0; i < stateInputs.length; i++) {
            var binding = module.bindings().get(i);
            stateInputs[i] = binding.inputIndex();
            updateResults[i] = binding.resultIndex().orElse(-1);
            bound[stateInputs[i]] = true;
        }
        dataInputs = new int[count - stateInputs.length];
        for (int i = 0, data = 0; i < count; i++) if (!bound[i]) dataInputs[data++] = i;
        function = owner.compile(module.module(), device);
    }

    /** {@return immutable checked ABI and resolved state bindings} */
    public StatefulProgram module() { return module; }
    /** {@return device shared by state, transient inputs and outputs} */
    public Device device() { return function.device(); }
    /** {@return whether this code lease or its runtime is closed} */
    public boolean isClosed() { synchronized (owner) { return closed || owner.isClosed(); } }

    /**
     * {@return actual optimized transition summary, including private state/status results}
     * @throws UnsupportedOperationException if the provider does not implement inspection
     */
    public ExecutableInspection inspect() {
        synchronized (owner) {
            owner.requireOpen();
            if (closed) throw new IllegalStateException("Stateful function is closed");
            return function.inspect();
        }
    }

    /**
     * Executes once, checking private status before creating the next state. Transient arguments
     * follow graph input order with state inputs omitted. Inputs are borrowed only until return.
     * The returned result owns its new state until takeState transfers it; no numerical state
     * download, input donation or in-place update occurs.
     * @param previous borrowed open version with exactly the bound schema and this runtime/device
     * @param inputs borrowed transient values in physical graph-input order with state inputs omitted
     * @return owned publications and next state; use takeState to transfer the latter
     * @throws IllegalArgumentException if schema/device/arguments differ or checked execution rejects
     */
    public StatefulResult execute(DeviceState previous, List<DeviceBuffer> inputs) {
        synchronized (owner) {
            owner.requireOpen();
            if (closed) throw new IllegalStateException("Stateful function is closed");
            Objects.requireNonNull(previous, "previous");
            Objects.requireNonNull(inputs, "inputs");
            if (previous.owner != owner) throw new IllegalArgumentException("State belongs to another XLA runtime");
            previous.requireOpen();
            if (previous.device() != device()) throw new IllegalArgumentException("State is on another XLA device");
            if (!previous.schema.equals(module.schema())) throw new IllegalArgumentException("State schema differs from compiled bindings");
            if (inputs.size() != dataInputs.length) {
                throw new IllegalArgumentException("Expected " + dataInputs.length + " transient inputs, got " + inputs.size());
            }
            var arguments = new DeviceBuffer[module.module().inputs().size()];
            for (int i = 0; i < stateInputs.length; i++) arguments[stateInputs[i]] = previous.buffers[i];
            for (int i = 0; i < dataInputs.length; i++) arguments[dataInputs[i]] = inputs.get(i);
            var next = new DeviceBuffer[stateInputs.length];
            ExecutionResult result = function.execute(Arrays.asList(arguments));
            try {
                for (int i = 0; i < next.length; i++) {
                    DeviceBuffer source = updateResults[i] < 0 ? previous.buffers[i] : result.buffers.get(updateResults[i]);
                    next[i] = source.retain();
                }
                return new StatefulResult(owner, module, result, new DeviceState(owner, module.schema(), next, device()));
            } catch (RuntimeException | Error failure) {
                DeviceState.closeBuffers(next, failure);
                try { result.close(); }
                catch (RuntimeException | Error cleanup) { if (cleanup != failure) failure.addSuppressed(cleanup); }
                throw failure;
            }
        }
    }

    /** Releases only this transition's code lease, not old states or returned results. */
    @Override public void close() {
        synchronized (owner) {
            owner.requireNotNotifying();
            if (closed) return;
            closed = true;
            function.close();
        }
    }
}
