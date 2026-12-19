package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.runtime.*;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.training.GradientMode;
import java.io.*;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.security.*;
import java.util.*;
import java.util.concurrent.CancellationException;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Measured compiler/profile selection over detached host inputs and a private model state.
 *
 * <p>This explicit preparation API probes detached representative batches on private restored state, never the user source cursor or live session. AUTO/OFF consider compatible default targets; ON adds advertised profiles. The budget gates additional candidates and cannot forcibly interrupt native compilation. Measurement includes host uploads/downloads, two warmup traversals and five timed traversals with median selection. Resume restoration refuses to silently retune.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class RuntimeOptimization {
    private RuntimeOptimization() {}
    /**
     * Whether profile selection also searches advertised nondefault compiler settings.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimePolicies"}
     */
    public enum Autotuning {
        /**
         * Resolve/measure automatic default targets; do not enumerate extra tuning profiles.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimePolicies"}
         */
        AUTO,
        /**
         * Also measure advertised extra profiles; reject targets that advertise no such support.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimePolicies"}
         */
        ON,
        /**
         * Disable extra profile search; an automatic target may still require default-target measurements.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimePolicies"}
         */
        OFF
    }
    /**
     * Explicit profile-selection search policy; the budget gates extra candidates rather than interrupting native calls.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimePolicies"}
     * @param autotuning AUTO/OFF default-target selection or ON advertised additional-profile search; explicit targets need not be measured
     * @param budgetSeconds selection budget in [1, 3600] seconds; only additional candidates are skipped once it expires
     * @param refresh whether to bypass reusable saved/cache profiles and request fresh selection
     */
    public record Settings(Autotuning autotuning, int budgetSeconds, boolean refresh) {
        /**
         * Validates and snapshots the immutable Settings components described by this record.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimePolicies"}
         * @param autotuning AUTO/OFF default-target selection or ON advertised additional-profile search; explicit targets need not be measured
         * @param budgetSeconds selection budget in [1, 3600] seconds; only additional candidates are skipped once it expires
         * @param refresh whether to bypass reusable saved/cache profiles and request fresh selection
         * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
         */
        public Settings {
            Objects.requireNonNull(autotuning);
            if (budgetSeconds < 1 || budgetSeconds > 3600) throw new IllegalArgumentException("tuning-budget must be 1..3600 seconds");
        }
        /**
         * Returns AUTO selection with a 30-second additional-candidate budget and refresh disabled.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimePolicies"}
         * @return immutable AUTO/30-seconds/no-refresh settings
         */
        public static Settings defaults() { return new Settings(Autotuning.AUTO, 30, false); }

        /**
         * Reads the saved search policy, using the defaults for absent settings. Refresh is never persisted.
         * @param configuration saved selection provenance
         * @return the policy to use when reopening the workload
         */
        public static Settings saved(Map<String, String> configuration) {
            return new Settings(Autotuning.valueOf(configuration.getOrDefault("optimization.autotuning", "auto").toUpperCase(Locale.ROOT)),
                    Integer.parseInt(configuration.getOrDefault("optimization.budget-seconds", "30")), false);
        }

        /**
         * Encodes the policy for a reopen recipe before a selected profile is available.
         * @return immutable persistence properties, excluding the one-shot refresh flag
         */
        public Map<String, String> configuration() {
            return Map.of("optimization.autotuning", autotuning.name().toLowerCase(Locale.ROOT),
                    "optimization.budget-seconds", Integer.toString(budgetSeconds));
        }
    }
    /**
     * Detached representative inputs and private frozen state used for measurement, never the live run cursor.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param model detached frozen inference/training program and complete matching named values
     * @param batches detached representative batches, constrained to 1 through 64 for runtime selection
     * @param training true to benchmark private training updates; false to benchmark read-only inference
     * @param accumulationSteps positive microbatch window; gradients are summed rather than implicitly averaged
     * @param sourceIdentity stable identity of the source/batching workload included in selection provenance
     * @param validationBatches up to 64 representative validation batches for training-program preparation; empty for inference workloads
     */
    public record Workload(ModelArtifact model, List<TrainingBatch> batches, boolean training,
                           int accumulationSteps, String sourceIdentity, List<TrainingBatch> validationBatches) {
        /**
         * Creates a private representative workload; the short overload has no validation batches.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
         * @param model detached frozen inference/training program and complete matching named values
         * @param batches detached representative batches, constrained to 1 through 64 for runtime selection
         * @param training true to benchmark private training updates; false to benchmark read-only inference
         * @param accumulationSteps positive microbatch window; gradients are summed rather than implicitly averaged
         * @param sourceIdentity stable identity of the source/batching workload included in selection provenance
         */
        public Workload(ModelArtifact model, List<TrainingBatch> batches, boolean training, int accumulationSteps, String sourceIdentity) {
            this(model, batches, training, accumulationSteps, sourceIdentity, List.of());
        }
        /**
         * Validates and snapshots the immutable Workload components described by this record.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
         * @param model detached frozen inference/training program and complete matching named values
         * @param batches detached representative batches, constrained to 1 through 64 for runtime selection
         * @param training true to benchmark private training updates; false to benchmark read-only inference
         * @param accumulationSteps positive microbatch window; gradients are summed rather than implicitly averaged
         * @param sourceIdentity stable identity of the source/batching workload included in selection provenance
         * @param validationBatches up to 64 representative validation batches for training-program preparation; empty for inference workloads
         * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
         */
        public Workload {
            Objects.requireNonNull(model); batches = List.copyOf(batches); Objects.requireNonNull(sourceIdentity);
            validationBatches = List.copyOf(validationBatches);
            if (batches.isEmpty() || batches.size() > 64 || validationBatches.size() > 64 || accumulationSteps < 1 || !training && !validationBatches.isEmpty())
                throw new IllegalArgumentException("Optimization requires 1..64 representative batches and a positive accumulation window");
        }
    }
    /**
     * Detached selection and its immutable persistence properties.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param profile typed selection and measurement results
     * @param configuration opaque properties to persist for cache reuse and exact restoration
     * @param cached whether the selection was restored rather than freshly prepared
     */
    public record Result(Profile profile, Map<String, String> configuration, boolean cached) {
        /**
         * Copies the selection's persistence properties.
         * @param profile typed selection and measurement results
         * @param configuration opaque properties to persist for cache reuse and exact restoration
         * @param cached whether the selection was restored rather than freshly prepared
         */
        public Result { Objects.requireNonNull(profile); configuration = Map.copyOf(configuration); }

        /** {@return the concrete provider, device, ordinal and option values to open} */
        public RuntimeConfiguration selected() { return profile.selected(); }
    }

    /**
     * The concrete selection, policy and ordered candidate comparisons, detached from any live runtime.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param requestedProvider the original provider request, possibly automatic
     * @param requestedDevice the original device type request, possibly automatic
     * @param settings the recorded search policy, excluding the one-shot refresh flag
     * @param selected the concrete runtime configuration
     * @param deviceName the selected device description
     * @param name the selected compiler profile name
     * @param preparationNanos setup and warmup in nanoseconds, zero for an unmeasured selection
     * @param medianBatchNanos median host-to-host batch time, empty for an unmeasured selection
     * @param attempts ordered candidate comparisons, empty if no benchmarking was needed
     */
    public record Profile(String requestedProvider, String requestedDevice, Settings settings,
                          RuntimeConfiguration selected, String deviceName, String name, long preparationNanos,
                          OptionalLong medianBatchNanos, List<Attempt> attempts) {
        /** Requires a selected runtime and copies the candidate comparisons. */
        public Profile { Objects.requireNonNull(selected); attempts = List.copyOf(attempts); }
    }

    /**
     * Outcome of an individual compiler candidate, independent of how an application labels it.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     */
    public enum Outcome {
        /** Completed setup, warmup and timed traversals. */
        MEASURED,
        /** Not started because the additional-candidate budget expired. */
        SKIPPED,
        /** Could not complete preparation or measurement. */
        UNAVAILABLE
    }

    /**
     * A single attempted or skipped candidate, including its available raw timings.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param target recorded provider, device and compiler profile description
     * @param outcome measurement outcome
     * @param preparationNanos setup and warmup in nanoseconds, if measured
     * @param medianBatchNanos median host-to-host batch time in nanoseconds, if measured
     * @param elapsedNanos total elapsed time in nanoseconds, if attempted
     * @param parameters recorded compiler option description, or empty
     * @param details parity validation or the reason the candidate did not complete, or empty
     */
    public record Attempt(String target, Outcome outcome, OptionalLong preparationNanos, OptionalLong medianBatchNanos,
                          OptionalLong elapsedNanos, String parameters, String details) {}

    private record Candidate(RuntimeConfiguration target, String name, boolean additional) {}
    private record Measurement(Candidate candidate, String device, long compileNanos, long medianNanos) {}
    private static final String METAL_VALIDATION = "XLA CPU parity";
    private static final int MAX_REUSABLE_CANDIDATES = 128;

    /**
     * Lists concrete targets for preparing a workload before it can be benchmarked.
     * Uses the same catalog and profile rules as {@link #select}. Measured selections may
     * try the next listed target if opening fails, preferring the default provider and device
     * family when eligible. A concrete untuned selection has only one target. No device is opened.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param requested detached provider/device/options request
     * @param settings explicit optimization policy
     * @return immutable configurations in preparation order, not measured recommendations
     * @throws IllegalArgumentException if the catalog has no eligible targets or does not support requested tuning
     */
    public static List<RuntimeConfiguration> preparationTargets(RuntimeConfiguration requested, Settings settings) {
        var candidates = eligibleCandidates(requested, settings, Runtimes.catalog());
        if (!requiresMeasurement(requested, settings)) return List.of(candidates.getFirst().target());
        var preferred = RuntimeConfiguration.defaults();
        var targets = new ArrayList<RuntimeConfiguration>(candidates.size());
        int preferredIndex = -1;
        for (var candidate : candidates) {
            var target = candidate.target();
            if (preferredIndex < 0 && !candidate.additional() && preferred.provider().equals(target.provider())
                    && preferred.deviceType().equals(target.deviceType())) preferredIndex = targets.size();
            targets.add(target);
        }
        if (preferredIndex > 0) targets.addFirst(targets.remove(preferredIndex));
        return List.copyOf(targets);
    }

    /**
     * Reuses a matching profile unless refresh is requested, otherwise benchmarks private candidate runtimes and returns detached selection provenance.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param requested provider/device/options request to resolve against the installed runtime catalog
     * @param settings explicit measured-selection policy, bounded budget and refresh decision
     * @param workload detached representative model state, host inputs, signatures and accumulation plan; probes use private state only
     * @param saved persisted optimization provenance whose fingerprint must match before reuse
     * @param cacheDirectory optional directory for fingerprint-keyed profile properties; null disables the disk cache
     * @param cancelled cooperative cancellation predicate checked between preparation steps; native work already in progress is not forcibly interrupted
     * @param progress synchronous preparation status observer; this callback does not own or advance the user run
     * @return the selected concrete runtime configuration, detached measurement provenance, and reuse flag
     * @throws java.io.IOException if preparation input/output fails; inability to write a profile cache is reported through progress instead
     */
    public static Result select(RuntimeConfiguration requested, Settings settings, Workload workload,
                                Map<String, String> saved, Path cacheDirectory,
                                BooleanSupplier cancelled, Consumer<String> progress) throws IOException {
        Objects.requireNonNull(requested); Objects.requireNonNull(settings); Objects.requireNonNull(workload);
        Objects.requireNonNull(cancelled); Objects.requireNonNull(progress);
        check(cancelled);
        var catalog = Runtimes.catalog();
        boolean metalParity = requiresMetalParity(requested, settings, catalog);
        String identity = Artifacts.programFingerprint(workload.model().program());
        String fingerprint = fingerprint(requested, settings, workload, catalog, metalParity, identity);
        Path cache = cacheDirectory == null ? null : cacheDirectory.resolve(fingerprint + ".properties");
        if (!settings.refresh()) {
            var reused = compatible(reuseMigrated(saved, fingerprint, identity, requested, settings, workload, catalog, metalParity),
                    requested, settings, catalog, metalParity);
            if (reused == null && cache != null)
                reused = compatible(reuse(read(cache), fingerprint), requested, settings, catalog, metalParity);
            if (reused != null) { progress.accept("Using saved optimization profile"); return reused; }
        }
        var candidates = eligibleCandidates(requested, settings, catalog);
        // Explicit selections keep their existing compilation path unless tuning/measurement is requested.
        if (!requiresMeasurement(requested, settings)) {
            var selected = candidates.getFirst();
            return result(requested, settings, fingerprint, unmeasured(selected), List.of(), false);
        }
        var parity = metalParity ? new MetalParity(workload, catalog) : null;
        long started = System.nanoTime();
        long budget = settings.budgetSeconds() * 1_000_000_000L;
        Measurement best = null;
        var attempts = new ArrayList<Attempt>(candidates.size());
        for (var candidate : candidates) {
            check(cancelled);
            String target = label(candidate);
            if (candidate.additional() && System.nanoTime() - started >= budget) {
                attempts.add(new Attempt(target, Outcome.SKIPPED, OptionalLong.empty(), OptionalLong.empty(),
                        OptionalLong.empty(), "", "tuning budget exhausted"));
                continue;
            }
            progress.accept((candidate.additional() ? "Autotuning " : "Benchmarking ") + target
                    + " (" + (attempts.size() + 1) + "/" + candidates.size() + ")");
            long attemptStarted = System.nanoTime();
            try {
                boolean verify = metalParity && isXlaMetal(candidate.target());
                var measured = measure(candidate, workload, parity, verify, cancelled);
                attempts.add(new Attempt(target, Outcome.MEASURED, OptionalLong.of(measured.compileNanos()),
                        OptionalLong.of(measured.medianNanos()), OptionalLong.of(System.nanoTime() - attemptStarted),
                        parameters(candidate), verify ? METAL_VALIDATION : ""));
                if (best == null || measured.medianNanos() < best.medianNanos()) best = measured;
            } catch (CancellationException failure) { throw failure; }
            catch (RuntimeException | LinkageError failure) {
                check(cancelled);
                String message = diagnostic(failure);
                // Run checkpoints bound each UTF-8 configuration string; leave room for prefixes and Unicode.
                attempts.add(new Attempt(target, Outcome.UNAVAILABLE, OptionalLong.empty(), OptionalLong.empty(),
                        OptionalLong.of(System.nanoTime() - attemptStarted), "", message.substring(0, Math.min(512, message.length()))));
            }
        }
        check(cancelled);
        if (best == null) throw new IllegalArgumentException("No compatible compiler/device completed the benchmark: "
                + attempts.stream().map(RuntimeOptimization::failureDiagnostic).toList());
        var result = result(requested, settings, fingerprint, best, attempts, false);
        if (cache != null) {
            try { write(cache, result.configuration()); }
            catch (IOException failure) { progress.accept("Profile selected; cache could not be written: " + failure.getMessage()); }
        }
        progress.accept("Selected " + label(best.candidate()));
        return result;
    }

    private static List<Candidate> eligibleCandidates(RuntimeConfiguration requested, Settings settings,
                                                      List<RuntimeDescriptor> catalog) {
        var candidates = candidates(requested, settings, catalog);
        if (settings.autotuning() == Autotuning.ON && candidates.stream().noneMatch(Candidate::additional))
            throw new IllegalArgumentException("Compiler autotuning is not supported for this target; choose Auto or Off");
        if (candidates.isEmpty())
            throw new IllegalArgumentException("No installed compiler supports device type " + requested.deviceType() + " for " + requested.provider());
        return candidates;
    }

    private static boolean requiresMeasurement(RuntimeConfiguration requested, Settings settings) {
        return requested.provider().equals("auto") || requested.deviceType().equals("auto") || requested.deviceType().equals("gpu")
                || settings.autotuning() == Autotuning.ON || settings.refresh();
    }

    private static boolean selectsDevice(RuntimeConfiguration request, RuntimeDescriptor.Target target) {
        return request.deviceType().equals("auto") || request.deviceType().equals(target.deviceClass())
                || request.deviceType().equals(target.deviceType());
    }

    private static boolean isXlaMetal(RuntimeConfiguration target) {
        return target.provider().equals("xla") && target.deviceType().equals("metal");
    }

    private static boolean hasNativeBinding(Map<String, String> options) {
        return options.containsKey("library") || options.containsKey("sha256");
    }

    private static boolean requiresMetalParity(RuntimeConfiguration request, Settings settings, List<RuntimeDescriptor> catalog) {
        if (settings.autotuning() != Autotuning.ON || hasNativeBinding(request.options())
                || !(request.provider().equals("xla") || request.provider().equals("auto"))) return false;
        for (var provider : catalog) {
            if (!provider.id().equals("xla")) continue;
            for (var target : provider.targets()) {
                if (!target.deviceType().equals("metal") || !selectsDevice(request, target)) continue;
                var profiles = target.profiles();
                if (hasNativeBinding(profiles.getFirst().parameters())) continue;
                for (int i = 1; i < profiles.size(); i++) {
                    var parameters = profiles.get(i).parameters();
                    if (parameters.containsKey("library") && parameters.containsKey("sha256")) return true;
                }
            }
        }
        return false;
    }

    private static List<Candidate> candidates(RuntimeConfiguration request, Settings settings, List<RuntimeDescriptor> catalog) {
        var defaults = new ArrayList<Candidate>(); var extra = new ArrayList<Candidate>();
        for (var provider : catalog) {
            if (!request.provider().equals("auto") && !request.provider().equals(provider.id())) continue;
            for (var target : provider.targets()) {
                if (!selectsDevice(request, target)) continue;
                var base = new RuntimeConfiguration(provider.id(), target.deviceType(), request.deviceOrdinal(), request.options());
                var profiles = target.profiles();
                var parameters = new HashMap<>(profiles.getFirst().parameters()); parameters.putAll(request.options());
                defaults.add(new Candidate(new RuntimeConfiguration(base.provider(), base.deviceType(), base.deviceOrdinal(), parameters),
                        parameters.equals(profiles.getFirst().parameters()) ? profiles.getFirst().name() : "Explicit parameters", false));
                // An explicitly pinned plugin binding must not be replaced by a process-configured one.
                if (settings.autotuning() == Autotuning.ON && !(isXlaMetal(base) && hasNativeBinding(request.options()))) {
                    for (int i = 1; i < profiles.size(); i++) {
                        var profile = profiles.get(i); parameters = new HashMap<>(request.options()); parameters.putAll(profile.parameters());
                        extra.add(new Candidate(new RuntimeConfiguration(base.provider(), base.deviceType(), base.deviceOrdinal(), parameters), profile.name(), true));
                    }
                }
            }
        }
        if (defaults.isEmpty() && !request.provider().equals("auto") && !Set.of("auto", "cpu", "gpu").contains(request.deviceType()))
            defaults.add(new Candidate(request, "Explicit target", false));
        defaults.addAll(extra); return List.copyOf(defaults);
    }

    private static Measurement measure(Candidate candidate, Workload workload, MetalParity parity, boolean verify,
                                       BooleanSupplier cancelled) {
        check(cancelled);
        if (verify) parity.checkAvailable();
        boolean capture = parity != null && parity.needsCapture(candidate.target());
        long compileStart = System.nanoTime();
        try (var runtime = Runtimes.open(candidate.target())) {
            if (workload.training()) {
                try (var session = Execution.on(runtime).load(workload.model()).compileTraining()) {
                    warmupEvaluation(runtime, session, workload, cancelled);
                    long step = initialStep(session, workload);
                    int warmup = 0;
                    if (verify || capture) {
                        if (verify) {
                            compileStart += parity.prepare(cancelled);
                            parity.verifyTraining(session, step, cancelled);
                        } else parity.captureTraining(session, step, cancelled);
                        step += workload.batches().size();
                        warmup = 1;
                    }
                    for (; warmup < 2; warmup++) for (var batch : workload.batches()) { check(cancelled); session.run(batch.inputs(), mode(workload, step++)); }
                    long compiled = System.nanoTime() - compileStart;
                    var timings = new long[5];
                    for (int sample = 0; sample < timings.length; sample++) {
                        check(cancelled); long tick = System.nanoTime();
                        for (var batch : workload.batches()) session.run(batch.inputs(), mode(workload, step++));
                        timings[sample] = (System.nanoTime() - tick) / workload.batches().size();
                    }
                    Arrays.sort(timings);
                    return new Measurement(candidate, runtime.device().toString(), compiled, Math.max(1, timings[2]));
                }
            } else {
                try (var session = compileInference(runtime, workload)) {
                    int warmup = 0;
                    if (verify || capture) {
                        if (verify) {
                            compileStart += parity.prepare(cancelled);
                            parity.verifyInference(session, cancelled);
                        } else parity.captureInference(session, cancelled);
                        warmup = 1;
                    }
                    for (; warmup < 2; warmup++) for (var batch : workload.batches()) { check(cancelled); session.run(batch.inputs()); }
                    long compiled = System.nanoTime() - compileStart; var timings = new long[5];
                    for (int sample = 0; sample < timings.length; sample++) {
                        check(cancelled); long tick = System.nanoTime();
                        for (var batch : workload.batches()) session.run(batch.inputs());
                        timings[sample] = (System.nanoTime() - tick) / workload.batches().size();
                    }
                    Arrays.sort(timings);
                    return new Measurement(candidate, runtime.device().toString(), compiled, Math.max(1, timings[2]));
                }
            }
        } catch (CancellationException failure) { throw failure; }
        catch (RuntimeException | LinkageError failure) {
            if (capture && parity.missing()) parity.referenceFailed(failure);
            throw failure;
        }
    }

    private static InferenceSession compileInference(DeviceRuntime runtime, Workload workload) {
        return Execution.on(runtime).load(workload.model())
                .specializationLimit(Math.max(StatefulSpecializations.DEFAULT_CACHE_LIMIT, workload.batches().size() * 2))
                .compileInference();
    }

    private static void warmupEvaluation(DeviceRuntime runtime, TrainingSession session, Workload workload, BooleanSupplier cancelled) {
        for (var batch : workload.validationBatches()) {
            check(cancelled);
            var uploaded = new ArrayList<DeviceBuffer>();
            try {
                for (var value : batch.inputs()) uploaded.add(runtime.upload(value.descriptor(), value.data()));
                try (var result = session.evaluate(uploaded)) { for (var value : result.outputs()) value.toHost(); }
            } finally { for (int i = uploaded.size() - 1; i >= 0; i--) uploaded.get(i).close(); }
        }
    }

    private static long initialStep(TrainingSession session, Workload workload) {
        return workload.accumulationSteps() > 1 ? session.accumulationState().pendingBatches() : 0;
    }

    private record TrainingReference(long step, List<HostValue> losses, StateSnapshot state) {}

    // At most one CPU traversal, retained as detached host results so each Metal candidate opens only once.
    private static final class MetalParity {
        private final Workload workload;
        private final RuntimeConfiguration target;
        private TrainingReference training;
        private List<List<HostValue>> inference;
        private IllegalStateException unavailable;

        private MetalParity(Workload workload, List<RuntimeDescriptor> catalog) {
            this.workload = workload;
            var parameters = catalog.stream().filter(provider -> provider.id().equals("xla"))
                    .flatMap(provider -> provider.targets().stream()).filter(device -> device.deviceType().equals("cpu"))
                    .findFirst().map(device -> device.profiles().getFirst().parameters()).orElse(Map.of());
            this.target = new RuntimeConfiguration("xla", "cpu", 0, parameters);
        }

        private boolean missing() { return training == null && inference == null; }
        private boolean needsCapture(RuntimeConfiguration candidate) { return unavailable == null && missing() && target.equals(candidate); }
        private void referenceFailed(Throwable failure) {
            unavailable = new IllegalStateException("XLA CPU reference unavailable: " + diagnostic(failure), failure);
        }
        private void checkAvailable() { if (unavailable != null) throw unavailable; }

        // A matching CPU candidate can supply the reference during its own first warmup.
        // Otherwise open a private reference only once an eligible Metal session has compiled.
        private long prepare(BooleanSupplier cancelled) {
            checkAvailable();
            if (!missing()) return 0;
            check(cancelled);
            long start = System.nanoTime();
            try (var runtime = Runtimes.open(target)) {
                if (workload.training()) {
                    try (var session = Execution.on(runtime).load(workload.model()).compileTraining()) {
                        warmupEvaluation(runtime, session, workload, cancelled);
                        captureTraining(session, initialStep(session, workload), cancelled);
                    }
                } else {
                    try (var session = compileInference(runtime, workload)) {
                        captureInference(session, cancelled);
                    }
                }
            } catch (CancellationException failure) { throw failure; }
            catch (RuntimeException | LinkageError failure) {
                referenceFailed(failure);
                throw unavailable;
            }
            return System.nanoTime() - start;
        }

        private void captureTraining(TrainingSession session, long step, BooleanSupplier cancelled) {
            var losses = new ArrayList<HostValue>(workload.batches().size());
            long index = step;
            for (var batch : workload.batches()) {
                check(cancelled);
                losses.add(session.run(batch.inputs(), mode(workload, index++)));
            }
            check(cancelled);
            training = new TrainingReference(step, losses, session.snapshot());
        }

        private void verifyTraining(TrainingSession session, long step, BooleanSupplier cancelled) {
            if (step != training.step())
                throw new IllegalArgumentException(METAL_VALIDATION + " changed initial pending gradient batches");
            int index = 0;
            for (var batch : workload.batches()) {
                check(cancelled);
                var loss = session.run(batch.inputs(), mode(workload, step++));
                compareValue("loss/" + index, training.losses().get(index), loss, cancelled);
                index++;
            }
            check(cancelled);
            var actual = session.snapshot();
            var expected = training.state();
            if (!expected.schema().equals(actual.schema()))
                throw new IllegalArgumentException(METAL_VALIDATION + " changed the final training state schema");
            for (var entry : expected.schema().entries())
                compare("state/" + entry.name(), entry.descriptor(), expected.data(entry.name()), actual.data(entry.name()), cancelled);
        }

        private void captureInference(InferenceSession session, BooleanSupplier cancelled) {
            var outputs = new ArrayList<List<HostValue>>(workload.batches().size());
            for (var batch : workload.batches()) {
                check(cancelled);
                outputs.add(session.run(batch.inputs()));
            }
            inference = outputs;
        }

        private void verifyInference(InferenceSession session, BooleanSupplier cancelled) {
            int index = 0;
            for (var batch : workload.batches()) {
                check(cancelled);
                var actual = session.run(batch.inputs());
                var expected = inference.get(index);
                if (expected.size() != actual.size())
                    throw new IllegalArgumentException(METAL_VALIDATION + " changed the output count for batch " + index);
                for (int output = 0; output < expected.size(); output++)
                    compareValue("output/" + index + "/" + output, expected.get(output), actual.get(output), cancelled);
                index++;
            }
        }
    }

    private static void compareValue(String name, HostValue expected, HostValue actual, BooleanSupplier cancelled) {
        if (!expected.descriptor().equals(actual.descriptor()))
            throw new IllegalArgumentException(METAL_VALIDATION + " changed the tensor type or shape: " + name);
        compare(name, expected.descriptor(), expected.data(), actual.data(), cancelled);
    }

    private static void compare(String name, TensorDescriptor descriptor, MemorySegment expected, MemorySegment actual,
                                BooleanSupplier cancelled) {
        check(cancelled);
        try { RuntimeTransition.compare(name, descriptor, expected, actual); }
        catch (IllegalArgumentException mismatch) {
            throw new IllegalArgumentException(METAL_VALIDATION + ": " + mismatch.getMessage(), mismatch);
        }
    }

    private static GradientMode mode(Workload workload, long index) {
        return workload.accumulationSteps() == 1 ? GradientMode.RESET_AND_STEP
                : (index + 1) % workload.accumulationSteps() == 0 ? GradientMode.ACCUMULATE_AND_STEP : GradientMode.ACCUMULATE;
    }
    private static String label(Candidate value) { return value.target().provider().toUpperCase(Locale.ROOT) + " / " + value.target().deviceType().toUpperCase(Locale.ROOT) + " / " + value.name(); }
    private static String parameters(Candidate value) { return new TreeMap<>(value.target().options()).toString(); }
    private static String diagnostic(Throwable failure) { return failure.getClass().getSimpleName() + ": " + Objects.toString(failure.getMessage(), "No details"); }
    private static void check(BooleanSupplier cancelled) { if (cancelled.getAsBoolean() || Thread.currentThread().isInterrupted()) throw new CancellationException("Optimization cancelled"); }

    private static Measurement unmeasured(Candidate candidate) {
        var target = candidate.target();
        return new Measurement(candidate, target.deviceType() + ":" + target.deviceOrdinal(), 0, 0);
    }

    private static Result result(RuntimeConfiguration requested, Settings settings, String fingerprint, Measurement best,
                                 List<Attempt> attempts, boolean cached) {
        var values = new TreeMap<String, String>();
        values.put("optimization.version", "2"); values.put("optimization.fingerprint", fingerprint);
        values.put("optimization.requested.provider", requested.provider()); values.put("optimization.requested.device", requested.deviceType());
        values.putAll(settings.configuration());
        var target = best.candidate().target();
        values.put("optimization.selected.provider", target.provider()); values.put("optimization.selected.device", target.deviceType());
        values.put("optimization.selected.ordinal", Integer.toString(target.deviceOrdinal()));
        values.put("optimization.selected.device-name", best.device()); values.put("optimization.selected.profile", best.candidate().name());
        values.put("optimization.selected.median-ns", Long.toString(best.medianNanos())); values.put("optimization.selected.compile-ns", Long.toString(best.compileNanos()));
        target.options().forEach((key, value) -> values.put("optimization.selected.option." + key, value));
        values.put("optimization.candidate.count", Integer.toString(attempts.size()));
        for (int i = 0; i < attempts.size(); i++) writeAttempt(values, candidatePrefix(i), attempts.get(i));
        var profile = new Profile(requested.provider(), requested.deviceType(),
                settings.refresh() ? new Settings(settings.autotuning(), settings.budgetSeconds(), false) : settings,
                target, best.device(), best.candidate().name(), best.compileNanos(), batchTime(best.medianNanos()), attempts);
        return new Result(profile, values, cached);
    }

    private static String candidatePrefix(int index) { return "optimization.candidate." + index + "."; }

    private static String recordedStatus(Attempt attempt) {
        return switch (attempt.outcome()) {
            case MEASURED -> "Measured";
            case SKIPPED -> "Skipped: " + attempt.details();
            case UNAVAILABLE -> "Unavailable: " + attempt.details();
        };
    }

    private static String failureDiagnostic(Attempt attempt) {
        var elapsed = attempt.elapsedNanos();
        return attempt.target() + ": " + recordedStatus(attempt)
                + (elapsed.isPresent() ? " (elapsed-ns=" + elapsed.getAsLong() + ")" : "");
    }

    private static void writeAttempt(Map<String, String> values, String prefix, Attempt attempt) {
        values.put(prefix + "target", attempt.target());
        values.put(prefix + "status", recordedStatus(attempt));
        attempt.preparationNanos().ifPresent(nanos -> values.put(prefix + "compile-ns", Long.toString(nanos)));
        attempt.medianBatchNanos().ifPresent(nanos -> values.put(prefix + "median-ns", Long.toString(nanos)));
        attempt.elapsedNanos().ifPresent(nanos -> values.put(prefix + "elapsed-ns", Long.toString(nanos)));
        if (!attempt.parameters().isEmpty()) values.put(prefix + "parameters", attempt.parameters());
        if (attempt.outcome() == Outcome.MEASURED && !attempt.details().isEmpty())
            values.put(prefix + "validation", attempt.details());
    }

    private static Attempt readAttempt(Map<String, String> values, String prefix) {
        String target = Objects.requireNonNull(values.get(prefix + "target"));
        String status = values.getOrDefault(prefix + "status", "");
        if ("Measured".equals(status)) {
            return new Attempt(target, Outcome.MEASURED, readNanos(values, prefix + "compile-ns"),
                    readNanos(values, prefix + "median-ns"), readElapsed(values, prefix),
                    Objects.requireNonNull(values.get(prefix + "parameters")), values.getOrDefault(prefix + "validation", ""));
        }
        if (status.startsWith("Skipped: ")) {
            return new Attempt(target, Outcome.SKIPPED, OptionalLong.empty(), OptionalLong.empty(),
                    OptionalLong.empty(), "", status.substring("Skipped: ".length()));
        }
        if (status.startsWith("Unavailable: ")) {
            return new Attempt(target, Outcome.UNAVAILABLE, OptionalLong.empty(), OptionalLong.empty(),
                    readElapsed(values, prefix), "", status.substring("Unavailable: ".length()));
        }
        throw new IllegalArgumentException("Invalid optimization candidate status: " + status);
    }

    private static OptionalLong readElapsed(Map<String, String> values, String prefix) {
        // Early V2 profiles predate elapsed timing.
        String key = prefix + "elapsed-ns";
        return values.containsKey(key) ? readNanos(values, key) : OptionalLong.empty();
    }

    private static OptionalLong readNanos(Map<String, String> values, String key) {
        long nanos = Long.parseLong(values.get(key));
        if (nanos < 0) throw new IllegalArgumentException("Negative optimization timing: " + key);
        return OptionalLong.of(nanos);
    }

    private static OptionalLong batchTime(long nanos) { return nanos == 0 ? OptionalLong.empty() : OptionalLong.of(nanos); }

    /**
     * Decodes a saved profile for inspection without checking its compatibility or opening a device.
     * A missing or malformed candidate makes the profile unreadable; {@link #savedSelection(Map)}
     * can still recover the recorded target independently.
     * @param values persisted optimization provenance
     * @return the recorded measurements and selection if readable, otherwise empty
     */
    public static Optional<Profile> savedProfile(Map<String, String> values) {
        // Every stored candidate has at least a target and a status. Bound allocation by the actual data.
        return readProfile(values, values.size() / 2);
    }

    private static Optional<Profile> readProfile(Map<String, String> values, int candidateLimit) {
        if (!values.containsKey("optimization.selected.provider")) return Optional.empty();
        try {
            var selected = savedSelection(values).orElseThrow();
            long median = Long.parseLong(values.get("optimization.selected.median-ns"));
            long preparation = Long.parseLong(values.get("optimization.selected.compile-ns"));
            int count = Integer.parseInt(values.get("optimization.candidate.count"));
            String name = values.get("optimization.selected.profile"), device = values.get("optimization.selected.device-name");
            if (preparation < 0 || median < 0 || count < 0 || count > candidateLimit || name == null || device == null) return Optional.empty();
            var attempts = new ArrayList<Attempt>(count);
            for (int i = 0; i < count; i++) attempts.add(readAttempt(values, candidatePrefix(i)));
            return Optional.of(new Profile(values.getOrDefault("optimization.requested.provider", selected.provider()),
                    values.getOrDefault("optimization.requested.device", selected.deviceType()), Settings.saved(values),
                    selected, device, name, preparation, batchTime(median), attempts));
        } catch (IllegalArgumentException | NullPointerException invalid) { return Optional.empty(); }
    }

    private static Result reuse(Map<String, String> values, String fingerprint) {
        if (!"2".equals(values.get("optimization.version")) || !fingerprint.equals(values.get("optimization.fingerprint"))) return null;
        var profile = readProfile(values, MAX_REUSABLE_CANDIDATES).orElse(null);
        if (profile == null) return null;
        var configuration = new TreeMap<String, String>();
        values.forEach((key, value) -> { if (key.startsWith("optimization.")) configuration.put(key, value); });
        return new Result(profile, configuration, true);
    }

    private static Result reuseMigrated(Map<String, String> saved, String fingerprint, String currentProgram,
                                        RuntimeConfiguration requested, Settings settings, Workload workload,
                                        List<RuntimeDescriptor> catalog, boolean metalParity) {
        var current = reuse(saved, fingerprint);
        if (current != null) return current;
        if (!"2".equals(saved.get("optimization.version"))
                || !currentProgram.equals(saved.get("optimization.migration.current-program"))) return null;
        String oldProgram = saved.get("optimization.migration.legacy-program");
        if (oldProgram == null) return null;
        // The explicit importer validated the old program before re-encoding it. Check the
        // complete old profile identity, including machine, signatures and selection settings.
        var old = reuse(saved, fingerprint(requested, settings, workload, catalog, metalParity, oldProgram));
        if (old == null) return null;
        var updated = new TreeMap<>(old.configuration());
        updated.remove("optimization.migration.current-program");
        updated.remove("optimization.migration.legacy-program");
        updated.put("optimization.fingerprint", fingerprint);
        return new Result(old.profile(), updated, true);
    }

    private static Result compatible(Result reused, RuntimeConfiguration requested, Settings settings,
                                     List<RuntimeDescriptor> catalog, boolean metalParity) {
        if (reused == null) return null;
        var selected = reused.selected();
        // A persisted native binding must be a current candidate, not an arbitrary path from the cache.
        if (!metalParity && !(selected.provider().equals("xla") && hasNativeBinding(selected.options()))) return reused;
        for (var candidate : candidates(requested, settings, catalog)) {
            if (!candidate.target().equals(selected)) continue;
            if (!metalParity || !isXlaMetal(selected)) return reused;
            if (!candidate.name().equals(reused.profile().name())) continue;
            String target = label(candidate), parameters = parameters(candidate);
            for (var attempt : reused.profile().attempts()) {
                if (target.equals(attempt.target()) && parameters.equals(attempt.parameters())
                        && attempt.outcome() == Outcome.MEASURED && METAL_VALIDATION.equals(attempt.details()))
                    return reused;
            }
        }
        return null;
    }

    /**
     * Restores a Resume target without searching for a replacement or rerunning autotuning.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param requested provider/device/options request to resolve against the installed runtime catalog
     * @param settings explicit measured-selection policy, bounded budget and refresh decision
     * @param workload detached representative model state, host inputs, signatures and accumulation plan; probes use private state only
     * @param saved persisted optimization provenance whose fingerprint must match before reuse
     * @return the reusable exact saved runtime target and provenance, without retuning
     */
    public static Result restore(RuntimeConfiguration requested, Settings settings, Workload workload,
                                 Map<String, String> saved) {
        var catalog = Runtimes.catalog();
        boolean metalParity = requiresMetalParity(requested, settings, catalog);
        String identity = Artifacts.programFingerprint(workload.model().program());
        String fingerprint = fingerprint(requested, settings, workload, catalog, metalParity, identity);
        var restored = compatible(reuseMigrated(saved, fingerprint, identity, requested, settings, workload, catalog, metalParity),
                requested, settings, catalog, metalParity);
        if (restored != null) return restored;
        if (saved.containsKey("optimization.selected.provider") || requested.provider().equals("auto")
                || Set.of("auto", "gpu").contains(requested.deviceType()) || metalParity)
            throw new IllegalArgumentException("Saved profile unavailable for this configuration or machine. "
                    + "Use Change execution settings or Rebenchmark / retune before resuming.");
        // Checkpoints predating measured selection recorded a concrete execution target.
        var legacy = candidates(requested, new Settings(Autotuning.OFF, settings.budgetSeconds(), false), catalog);
        if (legacy.isEmpty()) throw new IllegalArgumentException("Saved compiler/device is not installed; use Change execution settings before resuming");
        return result(requested, settings, fingerprint, unmeasured(new Candidate(requested, "Saved target", false)), List.of(), true);
    }

    /**
     * The effective target recorded in a profile, independent of its cache compatibility.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param values detached normalized string properties to retain as reopen/selection provenance
     * @return the recorded concrete target if present, otherwise empty
     */
    public static Optional<RuntimeConfiguration> savedSelection(Map<String, String> values) {
        if (!values.containsKey("optimization.selected.provider")) return Optional.empty();
        var options = new TreeMap<String, String>();
        values.forEach((key, value) -> { if (key.startsWith("optimization.selected.option.")) options.put(key.substring(29), value); });
        return Optional.of(new RuntimeConfiguration(values.get("optimization.selected.provider"),
                values.get("optimization.selected.device"), Integer.parseInt(values.get("optimization.selected.ordinal")), options));
    }
    private static String fingerprint(RuntimeConfiguration request, Settings settings, Workload workload,
                                      List<RuntimeDescriptor> catalog, boolean metalParity, String identity) {
        String text = "synaptik-profile-v2\n" + identity + "\n" + request.provider() + "/" + request.deviceType() + "/" + request.deviceOrdinal()
                + new TreeMap<>(request.options()) + "\n" + settings.autotuning() + "/" + settings.budgetSeconds() + "\n" + workload.training() + "/" + workload.accumulationSteps() + "\n"
                + workload.sourceIdentity() + "\n" + workload.batches().stream().map(b -> b.inputs().stream().map(HostValue::descriptor).toList()).toList()
                + "\nvalidation=" + workload.validationBatches().stream().map(b -> b.inputs().stream().map(HostValue::descriptor).toList()).toList()
                + "\n" + catalog.stream().map(p -> p.id() + "/" + p.version() + p.targets().stream().map(t -> t.deviceType() + "/" + t.deviceClass()
                        + t.profiles().stream().map(profile -> profile.name() + new TreeMap<>(profile.parameters())).toList()).toList()).toList() + "\n" + hostIdentity()
                + (catalog.stream().anyMatch(p -> p.version().equals("unversioned")) ? "/" + ProcessHandle.current().pid() : "")
                + (metalParity ? "\nmetal-validation=xla-cpu-parity-v1" : "");
        try { return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(text.getBytes(StandardCharsets.UTF_8))); }
        catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }
    private static String hostIdentity() {
        String result = System.getProperty("os.name") + "/" + System.getProperty("os.arch") + "/" + System.getProperty("os.version") + "/" + Runtime.getRuntime().availableProcessors();
        try {
            if (System.getProperty("os.name").toLowerCase(Locale.ROOT).contains("mac")) {
                var process = new ProcessBuilder("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string", "hw.model", "hw.memsize").redirectErrorStream(true).start();
                if (process.waitFor(2, java.util.concurrent.TimeUnit.SECONDS)) result += "/" + new String(process.getInputStream().readNBytes(4096), StandardCharsets.UTF_8);
                else { process.destroyForcibly(); result += "/" + ProcessHandle.current().pid(); }
            } else if (Files.isRegularFile(Path.of("/proc/cpuinfo"))) result += "/" + Files.readString(Path.of("/proc/cpuinfo")).lines().filter(line -> line.startsWith("model name")).findFirst().orElse("");
        } catch (IOException failure) { result += "/" + ProcessHandle.current().pid(); }
        catch (InterruptedException failure) { Thread.currentThread().interrupt(); throw new CancellationException("Optimization cancelled"); }
        return result;
    }
    private static Map<String, String> read(Path file) {
        try {
            if (!Files.isRegularFile(file) || Files.size(file) > 1024 * 1024) return Map.of();
            var properties = new Properties(); try (var input = Files.newInputStream(file)) { properties.load(input); }
            var result = new TreeMap<String, String>(); properties.forEach((key, value) -> result.put(key.toString(), value.toString())); return result;
        } catch (IOException | IllegalArgumentException failure) { return Map.of(); }
    }
    private static void write(Path file, Map<String, String> values) throws IOException {
        Files.createDirectories(file.getParent()); Path temporary = Files.createTempFile(file.getParent(), ".profile-", ".tmp");
        try {
            var properties = new Properties(); properties.putAll(values);
            try (var output = Files.newOutputStream(temporary)) { properties.store(output, "Synaptik measured compiler profile; no native executables"); }
            Files.move(temporary, file, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally { Files.deleteIfExists(temporary); }
    }
}
