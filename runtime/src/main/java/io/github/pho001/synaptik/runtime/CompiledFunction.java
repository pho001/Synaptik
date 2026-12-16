package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.stablehlo.StableHloModule;

import java.util.List;

/**
 * One closeable lease of a compiled static program. Repeated runs never compile again.
 * Equal modules share native code while their leases remain open on the same runtime and device.
 * Closing a function does not close input buffers or previously returned results.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="executeGradient"}
 */
public final class CompiledFunction implements AutoCloseable {
    final DeviceRuntime owner;
    final DeviceRuntime.Entry entry;
    boolean closed;

    CompiledFunction(DeviceRuntime owner, DeviceRuntime.Entry entry) {
        this.owner = owner;
        this.entry = entry;
    }

    /** {@return detached StableHLO module with physical ABI metadata, not a native executable handle} */
    public StableHloModule module() { return entry.module; }
    /** {@return device to which arguments must belong} */
    public Device device() { return entry.device; }
    /** {@return whether this code lease or the owning runtime is closed} */
    public boolean isClosed() { return owner.isClosed(this); }

    /**
     * Obtains a detached summary of the actual optimized native program.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="inspectExecutable"}
     * @return detached actual optimized program and compiler memory estimates
     * @throws UnsupportedOperationException if the provider has no executable inspection
     */
    public ExecutableInspection inspect() { return owner.inspect(this); }

    /**
     * Executes synchronously; checks private status before publishing outputs, with no input donation.
     * @param arguments borrowed live buffers in physical input order, with exact descriptors and device
     * @return caller-owned checked result; numerical buffers stay on device until explicitly read
     * @throws IllegalArgumentException if arguments or a checked device precondition are invalid
     */
    public ExecutionResult execute(List<DeviceBuffer> arguments) { return owner.execute(this, arguments); }

    /**
     * Host convenience that uploads inputs, executes and downloads every non-status physical output.
     * Temporary buffers/results are closed, while this compiled code lease stays open.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="hostRun"}
     * @param arguments native-endian dense row-major byte arrays in physical argument order
     * @return detached output arrays in physical result order, excluding private status
     */
    public List<byte[]> run(List<byte[]> arguments) { return owner.run(this, arguments); }

    /** Releases this code lease; previously returned results and input buffers are not closed. */
    @Override public void close() { owner.release(this); }
}
