package io.github.pho001.synaptik.stablehlo;

import java.util.Objects;

/**
 * Backend, device family and compilation profile used for StableHLO lowering. A catalogue
 * declaration describes a compile policy, not an available or qualified device.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="lowerWithoutRuntime"}
 * @param provider provider identifier
 * @param deviceType device family identifier within that provider
 * @param profile compiler profile identifier within that family
 * @param nativeFft whether lowering may emit {@code stablehlo.fft} rather than expand it
 */
public record StableHloTarget(String provider, String deviceType, String profile, boolean nativeFft) {
    /** Lowers without using any provider-specific capabilities; accepted by all Synaptik backends. */
    public static final StableHloTarget PORTABLE = new StableHloTarget("portable", "any", "default", false);

    /** Creates the detached compilation target; none of its fields opens native code. */
    public StableHloTarget {
        Objects.requireNonNull(provider, "provider");
        Objects.requireNonNull(deviceType, "deviceType");
        Objects.requireNonNull(profile, "profile");
    }

    /**
     * Tests compatibility without recompiling or substituting a device or profile.
     * @param loweredFor target recorded by the module's lowering pass
     * @return whether the module uses this exact target or is portable
     */
    public boolean accepts(StableHloTarget loweredFor) {
        return equals(loweredFor) || PORTABLE.equals(loweredFor);
    }
}
