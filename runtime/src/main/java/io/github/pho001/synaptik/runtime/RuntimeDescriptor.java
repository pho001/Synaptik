package io.github.pho001.synaptik.runtime;

import io.github.pho001.synaptik.stablehlo.StableHloTarget;

import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;

/**
 * Detached, cold compiler catalogue; listing it never admits native code on the host.
 * Targets describe policy, not detected hardware. The first profile is the default; additional
 * profiles are candidates for explicit autotuning in the execution layer.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
 * @param id stable ServiceLoader provider identifier, for example {@code xla}
 * @param version compiler-policy/native-manifest fingerprint distinguishing tuning contexts
 * @param targets declared device types and compilation profiles; defensively copied
 * @see RuntimeConfiguration
 */
public record RuntimeDescriptor(String id, String version, List<Target> targets) {
    /**
     * Fingerprints packaged manifests without loading native binaries. Missing resources still
     * contribute their names; each present resource is limited to 128 KiB.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @param owner class resolving the resource paths
     * @param resources ordered manifest paths, normally absolute classpath names
     * @return lowercase SHA-256 of the names and present contents
     * @throws IllegalStateException if a manifest exceeds 128 KiB
     * @throws java.io.UncheckedIOException if reading fails
     */
    public static String resourceVersion(Class<?> owner, String... resources) {
        try {
            var digest = java.security.MessageDigest.getInstance("SHA-256");
            for (String resource : resources) {
                digest.update(resource.getBytes(java.nio.charset.StandardCharsets.UTF_8));
                try (var input = owner.getResourceAsStream(resource)) {
                    if (input != null) {
                        byte[] bytes = input.readNBytes(128 * 1024 + 1);
                        if (bytes.length > 128 * 1024) throw new IllegalStateException("Runtime manifest is too large");
                        digest.update(bytes);
                    }
                }
            }
            return java.util.HexFormat.of().formatHex(digest.digest());
        } catch (java.io.IOException failure) { throw new java.io.UncheckedIOException(failure); }
        catch (java.security.NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }
    /**
     * Named compilation-policy candidate and its declared StableHLO lowering target.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @param name human-readable label, not a device identifier
     * @param parameters provider option map; does not change the graph's dtype
     * @param target declared lowering target for these options, not a live device qualification
     */
    public record Profile(String name, Map<String, String> parameters, StableHloTarget target) {
        /**
         * Copies a named compiler-option candidate without opening a runtime.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
         * @param name nonnull display label for one compiler-policy candidate
         * @param parameters option map copied without loading native resources
         * @param target declared lowering target for this profile
         */
        public Profile {
            Objects.requireNonNull(name, "name");
            parameters = Map.copyOf(parameters);
            Objects.requireNonNull(target, "target");
        }
    }
    /**
     * Declared device family; native host admission can still reject it.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @param deviceType provider selection token, such as {@code cpu} or {@code metal}
     * @param deviceClass exactly {@code cpu} or {@code gpu}
     * @param profiles nonempty ordered candidates; the first is the default
     * @param bindingOptions request options that pin a native library and disable profile substitution
     * @param tuningReference independent reference for numerical checks when comparing profiles
     */
    public record Target(String deviceType, String deviceClass, List<Profile> profiles,
                         Set<String> bindingOptions, Optional<RuntimeConfiguration> tuningReference) {
        /** Declares ordinary compiler profiles with no library selection or comparison requirement. */
        public Target(String deviceType, String deviceClass, List<Profile> profiles) {
            this(deviceType, deviceClass, profiles, Set.of(), Optional.empty());
        }

        /** {@return whether the request explicitly binds the native implementation} */
        public boolean pinned(Map<String, String> options) {
            return bindingOptions.stream().anyMatch(options::containsKey);
        }

        /**
         * Copies a declared device family and its default-first compilation profiles.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
         * @param deviceType concrete provider selection token, not a host-detected device
         * @param deviceClass exactly cpu or gpu, used to filter automatic target requests
         * @param profiles copied nonempty default-first list of compiler option candidates
         * @param bindingOptions provider options that select a particular native library
         * @param tuningReference target to compare against during automated profile search
         * @throws IllegalArgumentException if the class is invalid or no default profile exists
         */
        public Target {
            if (!List.of("cpu", "gpu").contains(deviceClass)) throw new IllegalArgumentException("Invalid device class");
            profiles = List.copyOf(profiles);
            bindingOptions = Set.copyOf(bindingOptions);
            Objects.requireNonNull(tuningReference, "tuningReference");
            if (profiles.isEmpty()) throw new IllegalArgumentException("A target requires a default profile");
        }
        /**
         * {@return whether multiple compilation profiles are available for explicit comparison}
         * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
         */
        public boolean supportsAutotuning() { return profiles.size() > 1; }
    }
    /**
     * Copies a cold provider catalogue and its policy fingerprint.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.BackendExamples" region="providerContracts"}
     * @param id nonnull provider identifier agreeing with {@link io.github.pho001.synaptik.runtime.spi.RuntimeProvider#id()}
     * @param version nonnull policy/native fingerprint for saved tuning compatibility
     * @param targets copied declaration list; no actual host admission occurs
     */
    public RuntimeDescriptor {
        Objects.requireNonNull(id); Objects.requireNonNull(version); targets = List.copyOf(targets);
    }
}
