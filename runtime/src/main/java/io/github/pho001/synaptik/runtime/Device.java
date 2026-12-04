package io.github.pho001.synaptik.runtime;

/**
 * A real addressable device. Identity is scoped to the runtime that enumerated it.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
 */
public final class Device {
    final DeviceRuntime owner;
    private final int ordinal;
    private final int id;
    private final String platform;
    private final String kind;

    Device(DeviceRuntime owner, int ordinal, int id, String platform, String kind) {
        this.owner = owner;
        this.ordinal = ordinal;
        this.id = id;
        this.platform = platform;
        this.kind = kind;
    }

    /**
     * {@return zero-based position in this runtime's addressable-device list}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     */
    public int ordinal() { return ordinal; }
    /**
     * {@return backend-native device id; not interchangeable with the ordinal}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     */
    public int id() { return id; }
    /**
     * {@return actual backend platform string, not necessarily the provider id}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     */
    public String platform() { return platform; }
    /**
     * {@return backend-reported hardware description}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     */
    public String kind() { return kind; }
    /**
     * {@return diagnostic platform/ordinal/kind/native-id text, not a persistent device key}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     */
    @Override public String toString() { return platform + ":" + ordinal + " (" + kind + ", id=" + id + ")"; }
}
