package io.github.pho001.synaptik.runtime.spi;

import io.github.pho001.synaptik.runtime.ExecutableInspection;
import io.github.pho001.synaptik.stablehlo.StableHloModule;
import io.github.pho001.synaptik.stablehlo.StableHloTarget;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.lang.foreign.MemorySegment;
import java.util.List;

/**
 * Native ownership boundary for StableHLO compilation and device execution.
 * Calls complete before return and never donate inputs. Every returned executable/buffer is an
 * owned native child; closing the client releases all remaining children before its owned context.
 * Library/installations can instead be deliberately process-scoped: XLA caches PJRT libraries using
 * Arena.global() and schedules extracted files for deleteOnExit(), whereas IREE owns and releases
 * its private library/installation per client. Client close must not unload a shared process library.
 * For a production implementation see the XLA PjrtClient and IREE IreeClient sources, not a mock.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
 */
public interface BackendClient extends AutoCloseable {
    /**
     * {@return actual addressable devices in stable ordinal order for this client lifetime}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     */
    List<? extends Device> devices();
    /**
     * {@return actual platform name used in public device metadata}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     */
    String platform();
    /**
     * {@return owned executable whose physical signature exactly matches the StableHLO module}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     * @param module immutable static StableHLO module compatible with the selected device
     * @param ordinal target addressable-device position, not native device id
     */
    Executable compile(StableHloModule module, int ordinal);
    /**
     * {@return owned immutable device value after completed transfer}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     * @param descriptor concrete dtype/static-shape and exact byte count; never silently demoted
     * @param source accessible exact-size native-endian row-major memory borrowed until return
     * @param ordinal target addressable-device position
     */
    Buffer upload(TensorDescriptor descriptor, MemorySegment source, int ordinal);
    /**
     * {@return independently owned device value after a completed transfer between distinct devices}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     * @param source borrowed live buffer belonging to this client
     * @param ordinal target addressable-device position, different from the source position
     * @throws UnsupportedOperationException if the client does not transfer between devices
     */
    default Buffer copy(Buffer source, int ordinal) {
        throw new UnsupportedOperationException("The backend does not transfer values between devices");
    }
    /**
     * Validates arity, descriptors and device identity before native invocation. On failure, any
     * partially created outputs must be released. Checked status is interpreted by DeviceRuntime.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     * @param executable borrowed live executable belonging to this client
     * @param inputs borrowed immutable buffers in physical input order; never donated
     * @return owned buffers in physical output order, including private final status when present
     */
    List<? extends Buffer> execute(Executable executable, List<? extends Buffer> inputs);
    /**
     * Copies the borrowed device value synchronously into caller-owned host storage.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     * @param source borrowed live value belonging to this client
     * @param destination writable accessible exact-size host segment, borrowed until completion
     */
    void download(Buffer source, MemorySegment destination);
    /**
     * {@return detached native-endian row-major bytes; reject values exceeding Java's array limit}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     * @param source borrowed live value belonging to this client
     */
    byte[] download(Buffer source);
    /**
     * {@return detached structural summary and native memory estimates}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     * @param executable borrowed native executable, not merely source IR
     * @throws UnsupportedOperationException if real native inspection is unsupported
     */
    ExecutableInspection inspect(Executable executable);
    /**
     * Releases remaining native children and client-owned context/resources; subsequent work is
     * invalid. Process-scoped shared native libraries/installations follow their separate documented
     * lifetime and need not be unloaded/deleted here.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     */
    @Override void close();

    /**
     * Native device metadata; its list position, rather than id(), defines the public ordinal.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     */
    interface Device {
        /**
         * {@return native device identifier}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        int id();
        /**
         * {@return native hardware description}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        String kind();
        /** {@return actual StableHLO lowering target and capabilities for this opened device} */
        StableHloTarget target();
    }

    /**
     * Owned compiled code; result buffers must remain usable after this executable closes.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     */
    interface Executable extends AutoCloseable {
        /**
         * {@return immutable exact physical argument descriptors}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        List<TensorDescriptor> inputs();
        /**
         * {@return immutable physical result descriptors, including any checked status}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        List<TensorDescriptor> outputs();
        /**
         * {@return target position in this client's addressable-device list}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        int deviceOrdinal();
        /**
         * {@return whether this executable is no longer usable}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        boolean isClosed();
        /**
         * Releases native code once, not input or result allocations.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        @Override void close();
    }

    /**
     * Owned immutable native allocation; public independent leases are managed by DeviceRuntime.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
     */
    interface Buffer extends AutoCloseable {
        /**
         * {@return exact immutable dtype/static-shape metadata, including after close}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        TensorDescriptor descriptor();
        /**
         * {@return dense physical byte count}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        long byteSize();
        /**
         * {@return position in this client's addressable-device list}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        int deviceOrdinal();
        /**
         * {@return whether this native allocation is no longer usable}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        boolean isClosed();
        /**
         * Releases the underlying allocation once; implementation must tolerate client cleanup.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="nativeSpi"}
         */
        @Override void close();
    }
}
