package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.RuntimeOptimization;
import io.github.pho001.synaptik.execution.RuntimeTransition;
import io.github.pho001.synaptik.execution.run.BatchSource;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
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
import java.util.Set;

import static io.github.pho001.synaptik.execution.RuntimeOptimization.Autotuning;
import static io.github.pho001.synaptik.execution.RuntimeOptimization.Workload;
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

    record Plan(RuntimeConfiguration target, Map<String, String> provenance, boolean inherited, boolean reused) {
        DeviceRuntime open(TraceContext trace) { return inherited ? null : Runtimes.open(target, trace); }

        String runtimeLabel(DeviceRuntime runtime) {
            var device = runtime.device();
            return target.provider().toUpperCase(Locale.ROOT) + " / " + device.platform().toUpperCase(Locale.ROOT)
                    + (device.ordinal() == 0 ? "" : " #" + device.ordinal()) + " / "
                    + (inherited ? "Default" : provenance.getOrDefault("optimization.selected.profile", "Explicit target"));
        }

        List<Figure.ValuesTable> reports(DeviceRuntime runtime) {
            var rows = new ArrayList<List<String>>();
            rows.add(List.of("Compiler", target.provider()));
            rows.add(List.of("Device", runtime.device().toString()));
            var benchmarks = benchmarkReport(provenance);
            if (!inherited) {
                var profile = provenance.get("optimization.selected.profile");
                if (profile != null) rows.add(List.of("Profile", profile));
                rows.add(List.of("Selection", reused ? "Reused saved profile"
                        : benchmarks == null ? "Explicit target" : "Lowest measured batch median"));
                var transition = provenance.get("execution.transition.status");
                if (transition != null) rows.add(List.of("Transition", transition));
            }
            var effective = new Figure.ValuesTable("Compiler settings · effective", List.of("Parameter", "Value"), rows);
            return benchmarks == null ? List.of(effective) : List.of(effective, benchmarks);
        }
    }

    static Figure.ValuesTable benchmarkReport(Map<String, String> provenance) {
        var candidates = new ArrayList<List<String>>();
        for (int i = 0; ; i++) {
            String prefix = "optimization.candidate." + i + ".";
            var target = provenance.get(prefix + "target");
            if (target == null) break;
            var status = provenance.getOrDefault(prefix + "status", "—");
            var details = provenance.getOrDefault(prefix + "validation", "");
            int colon = status.indexOf(": ");
            if (colon >= 0) {
                details = status.substring(colon + 2);
                status = status.substring(0, colon);
            }
            candidates.add(List.of(target, milliseconds(provenance.get(prefix + "compile-ns")),
                    milliseconds(provenance.get(prefix + "median-ns")), milliseconds(provenance.get(prefix + "elapsed-ns")),
                    status, details));
        }
        return candidates.isEmpty() ? null : new Figure.ValuesTable("Compiler benchmarks",
                List.of("Compiler / device / profile", "Setup + warmup (ms)", "Median / batch (ms)",
                        "Total (ms)", "Status", "Details"), candidates, true);
    }

    private static String milliseconds(String nanos) {
        if (nanos != null) {
            try {
                long value = Long.parseLong(nanos);
                if (value >= 0) return String.format(Locale.ROOT, "%.3f", value / 1e6);
            } catch (NumberFormatException ignored) {
                // Saved checkpoints may contain unknown or malformed benchmark metadata.
            }
        }
        return "—";
    }

    static Plan training(Workflow.Block block, WorkflowRun.Context context, ModelArtifact model,
                         BatchSource train, BatchSource validation, int accumulation, Map<String, String> saved) throws IOException {
        var settings = settings(block);
        boolean defaults = defaults(block, settings);
        var previous = RuntimeOptimization.savedSelection(saved).orElse(null);
        if (previous != null) validateSavedTarget(previous);
        if (previous != null && (defaults || matches(block, saved))) return new Plan(previous, saved, false, true);
        if (defaults) return new Plan(context.configuration(), saved, true, false);

        String identity = train.snapshot().identity();
        if (validation != null) identity += "/validation=" + validation.snapshot().identity();
        var workload = new Workload(model, List.of(firstBatch(train)), true, accumulation, identity,
                validation == null ? List.of() : List.of(firstBatch(validation)));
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
        return new Plan(result.selected(), Map.copyOf(configuration), false, result.cached());
    }

    static Plan inference(Workflow.Block block, WorkflowRun.Context context, ModelArtifact model,
                          List<HostValue> values) throws IOException {
        var settings = settings(block);
        if (defaults(block, settings)) return new Plan(context.configuration(), Map.of(), true, false);
        var workload = new Workload(model, List.of(new TrainingBatch(values, 1)), false, 1, "workbench-inference");
        var result = select(block, context, settings, workload, Map.of());
        return new Plan(result.selected(), result.configuration(), false, result.cached());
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

    static List<RuntimeConfiguration> preparationTargets(Workflow.Block block, RuntimeConfiguration configuration) {
        var settings = settings(block);
        if (defaults(block, settings)) return List.of();
        return RuntimeOptimization.preparationTargets(requestedTarget(block, configuration), settings);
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
        if (target.options().containsKey("library")) {
            boolean installed = Runtimes.catalog().stream().filter(provider -> provider.id().equals(target.provider()))
                    .flatMap(provider -> provider.targets().stream()).filter(device -> device.deviceType().equals(target.deviceType()))
                    .flatMap(device -> device.profiles().stream())
                    .anyMatch(profile -> profile.parameters().entrySet().containsAll(target.options().entrySet()));
            if (!installed) throw new IllegalArgumentException("The checkpoint's native compiler plugin is not configured in Workbench.");
        }
    }
}
