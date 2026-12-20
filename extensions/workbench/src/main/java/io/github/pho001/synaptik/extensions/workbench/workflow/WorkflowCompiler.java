package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.profiling.RuntimeOptimization;
import io.github.pho001.synaptik.execution.profiling.RuntimeTransition;
import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.runtime.DeviceRuntime;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.trace.TraceContext;
import java.io.IOException;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.OptionalLong;
import java.util.Set;

import static io.github.pho001.synaptik.execution.profiling.RuntimeOptimization.Autotuning;
import static io.github.pho001.synaptik.execution.profiling.RuntimeOptimization.Workload;
import static io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowCatalog.Parameter;

final class WorkflowCompiler {
    private static final String PREFIX = "workbench.compiler.";
    private static final List<Parameter> FIELDS = List.of(
            Parameter.select("compiler", "Compiler", "Default", "Auto", "XLA", "IREE"),
            Parameter.select("device", "Device", "Default", "Auto", "CPU", "GPU", "Metal"),
            Parameter.select("autotune", "Autotune", "Auto", "Off", "On"),
            Parameter.integer("tuningBudget", "Tuning budget (seconds)", 30, 1, 3600).when(p -> p.get("autotune").equals("On")));

    private WorkflowCompiler() {}

    static List<Parameter> append(List<Parameter> base) {
        var parameters = new ArrayList<>(base);
        parameters.addAll(FIELDS);
        return List.copyOf(parameters);
    }

    static boolean isSetting(String id) { return FIELDS.stream().anyMatch(field -> field.id().equals(id)); }

    record Plan(RuntimeConfiguration target, RuntimeOptimization.Profile profile, Map<String, String> provenance,
                boolean inherited, boolean reused) {
        DeviceRuntime open(TraceContext trace) { return inherited ? null : Runtimes.open(target, trace); }

        String runtimeLabel(DeviceRuntime runtime) {
            var device = runtime.device();
            return target.provider().toUpperCase(Locale.ROOT) + " / " + device.platform().toUpperCase(Locale.ROOT)
                    + (device.ordinal() == 0 ? "" : " #" + device.ordinal()) + " / "
                    + (inherited ? "Default" : profile == null ? "Explicit target" : profile.name());
        }

        List<Figure.ValuesTable> reports(DeviceRuntime runtime) {
            var rows = new ArrayList<List<String>>();
            rows.add(List.of("Compiler", target.provider()));
            rows.add(List.of("Device", runtime.device().toString()));
            var benchmarks = profile == null ? null : benchmarkReport(profile.attempts());
            if (!inherited) {
                if (profile != null) rows.add(List.of("Profile", profile.name()));
                String selection = profile == null ? "Restored target without measurements" : reused ? "Reused saved profile"
                        : benchmarks == null ? "Explicit target" : "Lowest measured batch median";
                rows.add(List.of("Selection", selection));
            }
            RuntimeTransition.savedResult(provenance).ifPresent(transition -> rows.add(List.of("Transition", switch (transition.status()) {
                case VERIFIED -> "Verified against previous backend";
                case REFERENCE_UNAVAILABLE -> "Target verified; reference unavailable";
            })));
            var effective = new Figure.ValuesTable("Compiler settings · effective", List.of("Parameter", "Value"), rows);
            return benchmarks == null ? List.of(effective) : List.of(effective, benchmarks);
        }
    }

    static Figure.ValuesTable benchmarkReport(List<RuntimeOptimization.Attempt> attempts) {
        if (attempts.isEmpty()) return null;
        var candidates = new ArrayList<List<String>>(attempts.size());
        for (var attempt : attempts) {
            String status = switch (attempt.outcome()) {
                case MEASURED -> "Measured";
                case SKIPPED -> "Skipped";
                case UNAVAILABLE -> "Unavailable";
            };
            candidates.add(List.of(attempt.target(), milliseconds(attempt.preparationNanos()),
                    milliseconds(attempt.medianBatchNanos()), milliseconds(attempt.elapsedNanos()), status, attempt.details()));
        }
        return new Figure.ValuesTable("Compiler benchmarks", List.of("Compiler / device / profile", "Setup + warmup (ms)",
                "Median / batch (ms)", "Total (ms)", "Status", "Details"), candidates, true);
    }

    private static String milliseconds(OptionalLong nanos) {
        return nanos.isPresent() ? String.format(Locale.ROOT, "%.3f", nanos.getAsLong() / 1e6) : "—";
    }

    static Plan training(Workflow.Block block, WorkflowRun.Context context, ModelArtifact model,
                         BatchSource train, BatchSource validation, int accumulation, Map<String, String> saved) throws IOException {
        var settings = settings(block);
        boolean defaults = defaults(block, settings);
        var previous = RuntimeOptimization.savedSelection(saved).orElse(null);
        if (previous != null) validateSavedTarget(previous);
        if (previous == null && defaults) return new Plan(context.configuration(), null, saved, true, false);

        String identity = train.snapshot().identity();
        if (validation != null) identity += "/validation=" + validation.snapshot().identity();
        var workload = new Workload(model, List.of(firstBatch(train)), true, accumulation, identity,
                validation == null ? List.of() : List.of(firstBatch(validation)));
        if (previous != null && (defaults || matches(block, saved))) {
            return restore(previous, context.configuration(), workload, saved);
        }
        var result = select(block, context, settings, workload, saved);
        var configuration = new LinkedHashMap<>(saved);
        configuration.keySet().removeIf(key -> key.startsWith("optimization.") || key.startsWith(PREFIX));
        configuration.putAll(result.configuration());
        for (var field : FIELDS) configuration.put(PREFIX + field.id(), block.parameters().get(field.id()));
        if (previous != null && !previous.equals(result.selected())) {
            var transition = RuntimeTransition.verify(previous, result.selected(), workload, () -> false, context.progress());
            configuration.keySet().removeIf(key -> key.startsWith("execution.transition."));
            configuration.putAll(transition.configuration());
        }
        return new Plan(result.selected(), result.profile(), Map.copyOf(configuration), false, result.cached());
    }

    private static Plan restore(RuntimeConfiguration previous, RuntimeConfiguration defaults,
                                Workload workload, Map<String, String> saved) {
        var profile = RuntimeOptimization.savedProfile(saved).orElse(null);
        if (profile != null) {
            // The request may have been automatic. The winning profile's options belong to the result.
            var options = profile.requestedProvider().equals(defaults.provider()) && profile.requestedDevice().equals(defaults.deviceType())
                    ? defaults.options() : Map.<String, String>of();
            try {
                var request = new RuntimeConfiguration(profile.requestedProvider(), profile.requestedDevice(),
                        defaults.deviceOrdinal(), options);
                var result = RuntimeOptimization.restore(request, profile.settings(), workload, saved);
                return new Plan(result.selected(), result.profile(), saved, false, true);
            } catch (IllegalArgumentException incompatible) {
                // Keep the validated device, but discard measurements for a different workload or machine.
            }
        }
        var targetOnly = new LinkedHashMap<>(saved);
        targetOnly.keySet().removeIf(key -> key.startsWith("optimization.")
                && !key.startsWith("optimization.selected.option.")
                && !Set.of("optimization.selected.provider", "optimization.selected.device", "optimization.selected.ordinal").contains(key));
        return new Plan(previous, null, Map.copyOf(targetOnly), false, false);
    }

    static Plan inference(Workflow.Block block, WorkflowRun.Context context, ModelArtifact model,
                          List<HostValue> values) throws IOException {
        var settings = settings(block);
        if (defaults(block, settings)) return new Plan(context.configuration(), null, Map.of(), true, false);
        var workload = new Workload(model, List.of(new TrainingBatch(values, 1)), false, 1, "workbench-inference");
        var result = select(block, context, settings, workload, Map.of());
        return new Plan(result.selected(), result.profile(), result.configuration(), false, result.cached());
    }

    private static RuntimeOptimization.Result select(Workflow.Block block, WorkflowRun.Context context,
                                                     RuntimeOptimization.Settings settings, Workload workload,
                                                     Map<String, String> saved) throws IOException {
        return RuntimeOptimization.select(requestedTarget(block, context.configuration()), settings, workload, saved,
                null, () -> false, context.progress());
    }

    private static RuntimeConfiguration requestedTarget(Workflow.Block block, RuntimeConfiguration defaults) {
        var compiler = block.parameters().get("compiler");
        var device = block.parameters().get("device");
        var provider = compiler.equals("Default") ? defaults.provider() : compiler.toLowerCase(Locale.ROOT);
        var deviceType = device.equals("Default") ? defaults.deviceType() : device.toLowerCase(Locale.ROOT);
        return provider.equals(defaults.provider()) && deviceType.equals(defaults.deviceType()) ? defaults
                : new RuntimeConfiguration(provider, deviceType, defaults.deviceOrdinal(), Map.of());
    }

    private static RuntimeOptimization.Settings settings(Workflow.Block block) {
        return new RuntimeOptimization.Settings(
                Autotuning.valueOf(block.parameters().get("autotune").toUpperCase(Locale.ROOT)),
                WorkflowBasic.integer(block, "tuningBudget"), false);
    }

    private static boolean defaults(Workflow.Block block, RuntimeOptimization.Settings settings) {
        return block.parameters().get("compiler").equals("Default") && block.parameters().get("device").equals("Default")
                && settings.autotuning() != Autotuning.ON;
    }

    private static boolean matches(Workflow.Block block, Map<String, String> saved) {
        return FIELDS.stream().allMatch(field -> block.parameters().get(field.id()).equals(saved.get(PREFIX + field.id())));
    }

    private static TrainingBatch firstBatch(BatchSource source) throws IOException {
        var batch = source.peek();
        if (batch == null) throw new IllegalArgumentException("Compiler selection needs one complete batch.");
        return batch;
    }

    private static void validateSavedTarget(RuntimeConfiguration target) {
        // Checkpoint metadata cannot authorize loading a native plugin from an arbitrary path.
        if (!Set.of("xla", "iree").contains(target.provider()) || !Set.of("cpu", "metal").contains(target.deviceType()))
            throw new IllegalArgumentException("The saved compiler profile requires an unsupported provider or device.");
        boolean installed = Runtimes.catalog().stream().filter(provider -> provider.id().equals(target.provider()))
                .flatMap(provider -> provider.targets().stream()).filter(device -> device.deviceType().equals(target.deviceType()))
                .flatMap(device -> device.profiles().stream())
                .anyMatch(profile -> profile.parameters().entrySet().containsAll(target.options().entrySet()));
        if (!installed) throw new IllegalArgumentException("The saved compiler target or its parameters are not configured in Workbench.");
    }
}
