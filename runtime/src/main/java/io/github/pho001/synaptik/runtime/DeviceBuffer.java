package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.runtime.spi.BackendClient;
import java.lang.foreign.MemorySegment;

/**
 * An independent lease of an immutable device value owned by one device runtime. Host memory is
 * borrowed only during synchronous transfers; no raw native pointer is exposed. Closing releases
 * this lease, not retained leases. Runtime closure invalidates every lease. Metadata survives close.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="executeGradient"}
 */
public final class DeviceBuffer implements AutoCloseable {
    final DeviceRuntime owner;
    final Value value;
    boolean closed;

    /** Reference count is protected by the owning runtime; PJRT tracks only the native allocation. */
    static final class Value {
        final BackendClient.Buffer nativeBuffer;
        final long id;
        int references = 1;

        Value(BackendClient.Buffer nativeBuffer, long id) {
            this.nativeBuffer = nativeBuffer;
            this.id = id;
        }
    }

    DeviceBuffer(DeviceRuntime owner, BackendClient.Buffer nativeBuffer, long id) {
        this.owner = owner;
        this.value = new Value(nativeBuffer, id);
    }

    DeviceBuffer(DeviceRuntime owner, Value value) {
        this.owner = owner;
        this.value = value;
    }

    /** {@return immutable dtype/static-shape metadata, available after this lease closes} */
    public TensorDescriptor descriptor() { return value.nativeBuffer.descriptor(); }
    /** {@return physical byte count of the dense row-major value} */
    public long byteSize() { return value.nativeBuffer.byteSize(); }
    /** {@return owning runtime's addressable device} */
    public Device device() { return owner.devices().get(value.nativeBuffer.deviceOrdinal()); }
    /** {@return whether this lease, its native value or its runtime has closed} */
    public boolean isClosed() { return owner.isClosed(this); }

    /**
     * Retains the same immutable allocation without a device copy.
     * @return independently closeable lease, still bounded by the runtime lifetime
     */
    public DeviceBuffer retain() { return owner.retain(this); }

    /**
     * Copies native-endian row-major bytes synchronously; the destination is borrowed until return.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="copyToHostSegment"}
     * @param destination accessible writable host segment whose byte size exactly matches byteSize()
     */
    public void copyTo(MemorySegment destination) { owner.download(this, destination); }

    /**
     * {@return independent native-endian row-major byte array}
     * @throws IllegalArgumentException if the value exceeds the Java array limit; use {@link #copyTo(MemorySegment)}
     */
    public byte[] toHost() { return owner.download(this); }

    /** Releases this lease once; retained leases remain valid until they or the runtime close. */
    @Override public void close() { owner.release(this); }
}
