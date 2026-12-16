package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.stablehlo.StableHloTarget;

import java.util.Objects;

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
    private final StableHloTarget target;

    Device(DeviceRuntime owner, int ordinal, int id, String platform, String kind, StableHloTarget target) {
        this.owner = owner;
        this.ordinal = ordinal;
        this.id = id;
        this.platform = platform;
        this.kind = kind;
        this.target = Objects.requireNonNull(target, "target");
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
    /** {@return actual StableHLO lowering target and capabilities for this opened device} */
    public StableHloTarget target() { return target; }
    /**
     * {@return diagnostic platform/ordinal/kind/native-id text, not a persistent device key}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     */
    @Override public String toString() { return platform + ":" + ordinal + " (" + kind + ", id=" + id + ")"; }
}
