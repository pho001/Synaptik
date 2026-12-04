package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.runtime.*;
import io.github.pho001.synaptik.training.GradientMode;
import java.io.*;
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
     * Detached result of the enclosing preparation operation with immutable recorded provenance.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param selected concrete proposed provider/device/options to probe without mutating the original run
     * @param configuration immutable measured-selection fingerprint, chosen target, options, timings and attempted-candidate diagnostics
     * @param cached whether a compatible saved/cache profile was reused instead of freshly selected
     */
    public record Result(RuntimeConfiguration selected, Map<String, String> configuration, boolean cached) {
        /**
         * Validates and snapshots the immutable Result components described by this record.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
         * @param selected concrete proposed provider/device/options to probe without mutating the original run
         * @param configuration immutable measured-selection fingerprint, chosen target, options, timings and attempted-candidate diagnostics
         * @param cached whether a compatible saved/cache profile was reused instead of freshly selected
         */
        public Result { Objects.requireNonNull(selected); configuration = Map.copyOf(configuration); }
        /**
         * Formats detached optimization/transition provenance for display; it performs no benchmark or state mutation.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
         * @return immutable human-readable status/provenance lines without executing a probe
         */
        public List<String> describe() { return RuntimeOptimization.describe(configuration, cached ? "Using saved profile" : "Complete"); }
    }
    private record Candidate(RuntimeConfiguration target, String name, boolean additional) {}
    private record Measurement(Candidate candidate, String device, long compileNanos, long medianNanos) {}

    /**
     * Formats detached optimization/transition provenance for display; it performs no benchmark or state mutation.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runtimeSelection"}
     * @param values detached normalized string properties to retain as reopen/selection provenance
     * @param status human-readable status prefix for formatting saved optimization provenance
     * @return immutable human-readable status/provenance lines without executing a probe
     */
    public static List<String> describe(Map<String, String> values, String status) {
        var lines = new ArrayList<String>();
        lines.add("Optimization status: " + status);
        if (!values.containsKey("optimization.selected.provider")) return List.copyOf(lines);
        lines.add("Selected profile:");
        lines.add("Compiler: " + values.get("optimization.selected.provider").toUpperCase(Locale.ROOT));
        lines.add("Device: " + values.get("optimization.selected.device-name"));
        lines.add("Profile: " + values.get("optimization.selected.profile"));
        var parameters = new TreeMap<String, String>();
        values.forEach((key, value) -> { if (key.startsWith("optimization.selected.option.")) parameters.put(key.substring(29), value); });
        lines.add("Parameters: " + (parameters.isEmpty() ? "Compiler defaults" : parameters));
        long nanos = Long.parseLong(values.getOrDefault("optimization.selected.median-ns", "0"));
        lines.add("Measured batch time: " + (nanos == 0 ? "Not measured (explicit target)" : String.format(Locale.ROOT, "%.3f ms", nanos / 1e6)));
        lines.add("Preparation / warmup: " + String.format(Locale.ROOT, "%.3f s", Long.parseLong(values.getOrDefault("optimization.selected.compile-ns", "0")) / 1e9));
        return List.copyOf(lines);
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
        String fingerprint = fingerprint(requested, settings, workload, catalog);
        Path cache = cacheDirectory == null ? null : cacheDirectory.resolve(fingerprint + ".properties");
        if (!settings.refresh()) {
            var reused = reuseSaved(requested, settings, workload, catalog, saved, fingerprint);
            if (reused == null && cache != null) reused = reuse(read(cache), "2", fingerprint);
            if (reused != null) { progress.accept("Using saved optimization profile"); return reused; }
        }
        var candidates = candidates(requested, settings, catalog);
        if (candidates.isEmpty()) throw new IllegalArgumentException("No installed compiler supports device type " + requested.deviceType() + " for " + requested.provider());
        boolean automatic = requested.provider().equals("auto") || Set.of("auto", "gpu").contains(requested.deviceType());
        // Explicit selections keep their existing compilation path unless tuning/measurement is requested.
        if (!automatic && settings.autotuning() != Autotuning.ON && !settings.refresh()) {
            var selected = candidates.getFirst();
            var result = result(requested, settings, fingerprint,
                    new Measurement(selected, selected.target().deviceType() + ":" + selected.target().deviceOrdinal(), 0, 0), new ArrayList<>());
            return result;
        }
        long started = System.nanoTime();
        long budget = settings.budgetSeconds() * 1_000_000_000L;
        Measurement best = null;
        var attempts = new ArrayList<Map<String, String>>();
        for (var candidate : candidates) {
            check(cancelled);
            if (candidate.additional() && System.nanoTime() - started >= budget) {
                attempts.add(Map.of("target", label(candidate), "status", "Skipped: tuning budget exhausted")); continue;
            }
            progress.accept((candidate.additional() ? "Autotuning " : "Benchmarking ") + label(candidate)
                    + " (" + (attempts.size() + 1) + "/" + candidates.size() + ")");
            try {
                var measured = measure(candidate, workload, cancelled);
                attempts.add(Map.of("target", label(candidate), "status", "Measured", "median-ns", Long.toString(measured.medianNanos()),
                        "compile-ns", Long.toString(measured.compileNanos()), "parameters", new TreeMap<>(candidate.target().options()).toString()));
                if (best == null || measured.medianNanos() < best.medianNanos()) best = measured;
            } catch (CancellationException failure) { throw failure; }
            catch (RuntimeException | LinkageError failure) {
                check(cancelled);
                String message = failure.getClass().getSimpleName() + ": " + Objects.toString(failure.getMessage(), "No details");
                // Run checkpoints bound each UTF-8 configuration string; leave room for prefixes and Unicode.
                attempts.add(Map.of("target", label(candidate), "status", "Unavailable: " + message.substring(0, Math.min(512, message.length()))));
            }
        }
        check(cancelled);
        if (best == null) throw new IllegalArgumentException("No compatible compiler/device completed the benchmark: " + attempts);
        var result = result(requested, settings, fingerprint, best, attempts);
        if (cache != null) {
            try { write(cache, result.configuration()); }
            catch (IOException failure) { progress.accept("Profile selected; cache could not be written: " + failure.getMessage()); }
        }
        progress.accept("Selected " + label(best.candidate()));
        return result;
    }

    private static List<Candidate> candidates(RuntimeConfiguration request, Settings settings, List<RuntimeDescriptor> catalog) {
        var defaults = new ArrayList<Candidate>(); var extra = new ArrayList<Candidate>();
        for (var provider : catalog) {
            if (!request.provider().equals("auto") && !request.provider().equals(provider.id())) continue;
            for (var target : provider.targets()) {
                if (!request.deviceType().equals("auto") && !request.deviceType().equals(target.deviceClass()) && !request.deviceType().equals(target.deviceType())) continue;
                var base = new RuntimeConfiguration(provider.id(), target.deviceType(), request.deviceOrdinal(), request.options());
                var profiles = target.profiles();
                var parameters = new HashMap<>(profiles.getFirst().parameters()); parameters.putAll(request.options());
                defaults.add(new Candidate(new RuntimeConfiguration(base.provider(), base.deviceType(), base.deviceOrdinal(), parameters),
                        parameters.equals(profiles.getFirst().parameters()) ? profiles.getFirst().name() : "Explicit parameters", false));
                if (settings.autotuning() == Autotuning.ON) {
                    for (int i = 1; i < profiles.size(); i++) {
                        var profile = profiles.get(i); parameters = new HashMap<>(request.options()); parameters.putAll(profile.parameters());
                        extra.add(new Candidate(new RuntimeConfiguration(base.provider(), base.deviceType(), base.deviceOrdinal(), parameters), profile.name(), true));
                    }
                }
            }
        }
        if (defaults.isEmpty() && !request.provider().equals("auto") && !Set.of("auto", "cpu", "gpu").contains(request.deviceType()))
            defaults.add(new Candidate(request, "Explicit target", false));
        if (settings.autotuning() == Autotuning.ON && extra.isEmpty())
            throw new IllegalArgumentException("Compiler autotuning is not supported for this target; choose Auto or Off");
        defaults.addAll(extra); return List.copyOf(defaults);
    }

    private static Measurement measure(Candidate candidate, Workload workload, BooleanSupplier cancelled) {
        check(cancelled);
        long compileStart = System.nanoTime();
        try (var runtime = Runtimes.open(candidate.target())) {
            var builder = Execution.on(runtime).load(workload.model());
            if (workload.training()) {
                var program = workload.model().program();
                if (io.github.pho001.synaptik.execution.internal.TrainingSpecialization.required(program.training().orElseThrow().graph(),
                        program.inference(), program.evaluation().map(value -> value.graph()).orElse(null),
                        new io.github.pho001.synaptik.graph.specialization.ShapeBindings(program.dimensions()),
                        workload.batches().size(), workload.validationBatches().size())) builder.polymorphic(Math.max(8, (workload.batches().size() + workload.validationBatches().size()) * 2));
                try (var session = builder.compileTraining()) {
                    for (var batch : workload.validationBatches()) {
                        check(cancelled);
                        var uploaded = new ArrayList<DeviceBuffer>();
                        try {
                            for (var value : batch.inputs()) uploaded.add(runtime.upload(value.descriptor(), value.data()));
                            try (var result = session.evaluate(uploaded)) { for (var value : result.outputs()) value.toHost(); }
                        } finally { for (int i = uploaded.size() - 1; i >= 0; i--) uploaded.get(i).close(); }
                    }
                    long step = workload.accumulationSteps() > 1 ? session.accumulationState().pendingBatches() : 0;
                    for (int warmup = 0; warmup < 2; warmup++) for (var batch : workload.batches()) { check(cancelled); session.run(batch.inputs(), mode(workload, step++)); }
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
                builder.polymorphic(Math.max(8, workload.batches().size() * 2));
                try (var session = builder.compileInference()) {
                    for (int warmup = 0; warmup < 2; warmup++) for (var batch : workload.batches()) { check(cancelled); session.run(batch.inputs()); }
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
        }
    }
    private static GradientMode mode(Workload workload, long index) {
        return workload.accumulationSteps() == 1 ? GradientMode.RESET_AND_STEP
                : (index + 1) % workload.accumulationSteps() == 0 ? GradientMode.ACCUMULATE_AND_STEP : GradientMode.ACCUMULATE;
    }
    private static String label(Candidate value) { return value.target().provider().toUpperCase(Locale.ROOT) + " / " + value.target().deviceType().toUpperCase(Locale.ROOT) + " / " + value.name(); }
    private static void check(BooleanSupplier cancelled) { if (cancelled.getAsBoolean() || Thread.currentThread().isInterrupted()) throw new CancellationException("Optimization cancelled"); }

    private static Result result(RuntimeConfiguration requested, Settings settings, String fingerprint, Measurement best, List<Map<String, String>> attempts) {
        var values = new TreeMap<String, String>();
        values.put("optimization.version", "2"); values.put("optimization.fingerprint", fingerprint);
        values.put("optimization.requested.provider", requested.provider()); values.put("optimization.requested.device", requested.deviceType());
        values.put("optimization.autotuning", settings.autotuning().name().toLowerCase(Locale.ROOT));
        values.put("optimization.budget-seconds", Integer.toString(settings.budgetSeconds()));
        var target = best.candidate().target();
        values.put("optimization.selected.provider", target.provider()); values.put("optimization.selected.device", target.deviceType());
        values.put("optimization.selected.ordinal", Integer.toString(target.deviceOrdinal()));
        values.put("optimization.selected.device-name", best.device()); values.put("optimization.selected.profile", best.candidate().name());
        values.put("optimization.selected.median-ns", Long.toString(best.medianNanos())); values.put("optimization.selected.compile-ns", Long.toString(best.compileNanos()));
        target.options().forEach((key, value) -> values.put("optimization.selected.option." + key, value));
        values.put("optimization.candidate.count", Integer.toString(attempts.size()));
        for (int i = 0; i < attempts.size(); i++) { final int index = i; attempts.get(i).forEach((key, value) -> values.put("optimization.candidate." + index + "." + key, value)); }
        return new Result(target, values, false);
    }
    private static Result reuse(Map<String, String> values, String version, String fingerprint) {
        try {
            if (!version.equals(values.get("optimization.version")) || !fingerprint.equals(values.get("optimization.fingerprint"))) return null;
            var parameters = new TreeMap<String, String>();
            values.forEach((key, value) -> { if (key.startsWith("optimization.selected.option.")) parameters.put(key.substring(29), value); });
            if (Long.parseLong(values.get("optimization.selected.median-ns")) < 0 || Long.parseLong(values.get("optimization.selected.compile-ns")) < 0
                    || Integer.parseInt(values.get("optimization.candidate.count")) < 0 || Integer.parseInt(values.get("optimization.candidate.count")) > 128
                    || values.get("optimization.selected.profile") == null || values.get("optimization.selected.device-name") == null) return null;
            var profile = new TreeMap<String, String>(); values.forEach((key, value) -> { if (key.startsWith("optimization.")) profile.put(key, value); });
            return new Result(new RuntimeConfiguration(values.get("optimization.selected.provider"), values.get("optimization.selected.device"),
                    Integer.parseInt(values.get("optimization.selected.ordinal")), parameters), profile, true);
        } catch (RuntimeException invalid) { return null; }
    }

    private static Result reuseSaved(RuntimeConfiguration requested, Settings settings, Workload workload,
                                     List<RuntimeDescriptor> catalog, Map<String, String> saved, String fingerprint) {
        if (!"1".equals(saved.get("optimization.version"))) return reuse(saved, "2", fingerprint);
        String legacy = fingerprint(requested, settings, workload, catalog, true);
        var previous = reuse(saved, "1", legacy);
        if (previous == null) return null;
        var configuration = new TreeMap<>(previous.configuration());
        configuration.put("optimization.version", "2");
        configuration.put("optimization.fingerprint", fingerprint);
        return new Result(previous.selected(), configuration, true);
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
        String fingerprint = fingerprint(requested, settings, workload, catalog);
        var restored = reuseSaved(requested, settings, workload, catalog, saved, fingerprint);
        if (restored != null) return restored;
        if (saved.containsKey("optimization.selected.provider") || requested.provider().equals("auto")
                || Set.of("auto", "gpu").contains(requested.deviceType()))
            throw new IllegalArgumentException("Saved profile unavailable for this configuration or machine. "
                    + "Use Change execution settings or Rebenchmark / retune before resuming.");
        // Checkpoints predating measured selection recorded a concrete execution target.
        var legacy = candidates(requested, new Settings(Autotuning.OFF, settings.budgetSeconds(), false), catalog);
        if (legacy.isEmpty()) throw new IllegalArgumentException("Saved compiler/device is not installed; use Change execution settings before resuming");
        var target = new Candidate(requested, "Saved target", false);
        var result = result(requested, settings, fingerprint,
                new Measurement(target, target.target().deviceType() + ":" + target.target().deviceOrdinal(), 0, 0), List.of());
        return new Result(result.selected(), result.configuration(), true);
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
    private static String fingerprint(RuntimeConfiguration request, Settings settings, Workload workload, List<RuntimeDescriptor> catalog) {
        return fingerprint(request, settings, workload, catalog, false);
    }

    private static String fingerprint(RuntimeConfiguration request, Settings settings, Workload workload,
                                      List<RuntimeDescriptor> catalog, boolean legacy) {
        var program = workload.model().program();
        String identity = legacy ? Artifacts.legacyProgramFingerprint(program) : Artifacts.programFingerprint(program);
        String text = (legacy ? "synaptik-profile-v1\n" : "synaptik-profile-v2\n") + identity + "\n" + request.provider() + "/" + request.deviceType() + "/" + request.deviceOrdinal()
                + new TreeMap<>(request.options()) + "\n" + settings.autotuning() + "/" + settings.budgetSeconds() + "\n" + workload.training() + "/" + workload.accumulationSteps() + "\n"
                + workload.sourceIdentity() + "\n" + workload.batches().stream().map(b -> b.inputs().stream().map(HostValue::descriptor).toList()).toList()
                + "\nvalidation=" + workload.validationBatches().stream().map(b -> b.inputs().stream().map(HostValue::descriptor).toList()).toList()
                + "\n" + catalog.stream().map(p -> p.id() + "/" + p.version() + p.targets().stream().map(t -> t.deviceType() + "/" + t.deviceClass()
                        + t.profiles().stream().map(profile -> profile.name() + new TreeMap<>(profile.parameters())).toList()).toList()).toList() + "\n" + hostIdentity()
                + (catalog.stream().anyMatch(p -> p.version().equals("unversioned")) ? "/" + ProcessHandle.current().pid() : "");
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
