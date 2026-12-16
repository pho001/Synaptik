package io.github.pho001.synaptik.runtime;

import java.util.HashMap;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;

/**
 * Detached selection; construction does not load native code. Options are admitted by the chosen
 * provider only when opened. For example
 * {@code RuntimeConfiguration.cpu("iree").option("optimization-level", "1")}.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
 * @param provider installed provider id; stripped and lowercased using the root locale
 * @param deviceType provider device token, such as cpu/metal; stripped and lowercased
 * @param deviceOrdinal nonnegative position in the provider's addressable-device list, not native id
 * @param options copied provider option map; keys and values are not case-normalized
 * @see Runtimes#open(RuntimeConfiguration)
 */
public record RuntimeConfiguration(String provider, String deviceType, int deviceOrdinal,
                                   Map<String, String> options) {
    private static final RuntimeConfiguration DEFAULT = cpu("xla");

    /**
     * Copies a cold provider selection; native admission is deferred until opening.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @param provider installed selection id; stripped and lowercased, not looked up yet
     * @param deviceType provider target token; stripped and lowercased, not hardware-probed yet
     * @param deviceOrdinal nonnegative addressable-device position, validated by the provider on open
     * @param options copied provider-specific textual options; names must be nonblank
     * @throws IllegalArgumentException if ids are empty, the ordinal is negative or an option key is blank
     */
    public RuntimeConfiguration {
        provider = Objects.requireNonNull(provider, "provider").strip().toLowerCase(Locale.ROOT);
        deviceType = Objects.requireNonNull(deviceType, "deviceType").strip().toLowerCase(Locale.ROOT);
        if (provider.isEmpty() || deviceType.isEmpty() || deviceOrdinal < 0)
            throw new IllegalArgumentException("Invalid runtime selection");
        options = Map.copyOf(options);
        if (options.keySet().stream().anyMatch(String::isBlank))
            throw new IllegalArgumentException("Blank runtime option");
    }

    /**
     * {@return cold default selection, XLA CPU at ordinal zero without provider options}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     */
    public static RuntimeConfiguration defaults() { return DEFAULT; }

    /**
     * {@return CPU/ordinal-zero selection with no options}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @param provider installed provider id to target; this does not test installation
     */
    public static RuntimeConfiguration cpu(String provider) {
        return new RuntimeConfiguration(provider, "cpu", 0, Map.of());
    }

    /**
     * {@return explicit Metal/ordinal-zero selection with no CPU fallback}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @param provider installed provider id to target; Metal support is checked only on open
     */
    public static RuntimeConfiguration metal(String provider) {
        return new RuntimeConfiguration(provider, "metal", 0, Map.of());
    }

    /**
     * {@return new configuration; this selection is unchanged}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @param ordinal nonnegative addressable-device position, admitted on open
     */
    public RuntimeConfiguration device(int ordinal) {
        return new RuntimeConfiguration(provider, deviceType, ordinal, options);
    }

    /**
     * Adds or replaces one option; provider validation is deliberately deferred to opening.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @param name nonblank provider-specific key, for example {@code optimization-level}
     * @param value provider-specific textual encoding, for example {@code 2}
     * @return new configuration preserving the other options and device selection
     */
    public RuntimeConfiguration option(String name, String value) {
        var updated = new HashMap<>(options);
        updated.put(Objects.requireNonNull(name, "name"), Objects.requireNonNull(value, "value"));
        return new RuntimeConfiguration(provider, deviceType, deviceOrdinal, updated);
    }
}
