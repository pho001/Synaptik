package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ArtifactPaths;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.execution.run.ReduceLROnPlateau;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.execution.profiling.RuntimeOptimization;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.HashSet;
import java.util.Map;
import java.util.Set;

record CliOptions(String command, Path model, Path data, Path validationData, Path run, Path output, long epochs,
                  boolean startPaused, boolean headless, Path checkpoint, Path saveModel,
                  Path saveInference, long seed, boolean shuffle, ValidationMonitor monitor, ReduceLROnPlateau plateau,
                  int accumulationSteps, Path pipeline, Path validationPipeline,
                  ViewOptions view, boolean validationPreview, RuntimeConfiguration runtimeOptions, boolean runtimeExplicit,
                  RuntimeOptimization.Settings optimization, Map<String, String> optimizationProfile, boolean optimizationExplicit) {
    CliOptions { optimizationProfile = Map.copyOf(optimizationProfile); }
    static final String METAL_WARNING = "EXPERIMENTAL Metal: operation/dtype support depends on the runtime; no CPU fallback.";
    static final String HELP = "Synaptik\n"
            + "  splash [brain|g1|g1-dense]  Animated Neurotik logo preview (Space pause, Tab switch, Esc exit)\n"
            + "         [brain-unicode|g1-unicode]  Default Unicode logos\n"
            + "         [g1-unicode-sharp]  Sharper steampunk design preview\n"
            + "         [brain-unicode-detail|g1-unicode-detail]  Native artwork with continuous Unicode relief\n"
            + "         [induction-engraving-unicode|induction-copper-unicode]  Travelling conductor impulses\n"
            + "         [brain-unicode-chip]  Engraved brain with a turquoise chip preview\n"
            + "         [brain-unicode-hardware]  Engraved brain with moving screws and rivets preview\n"
            + "         [synapse-rotor-unicode|synapse-memory-unicode|synapse-bank-unicode]  Synapse motion previews\n"
            + "  train --model FILE (--data BATCHES | --pipeline FILE) --epochs N [--seed N] [--shuffle]\n"
            + "  resume --run FILE [--epochs TOTAL] [--data BATCHES | --pipeline FILE]\n"
            + "  predict --model FILE --data INPUT_BATCHES --output OUTPUT_BATCHES [--headless]\n"
            + "  inspect (--model FILE | --run FILE) [--headless] [--filter TEXT] [--dtype TYPE] [--role ROLE]\n"
            + "          [--state NAME [--index i,j | --offset N] [--limit 1..256]] [--region PATH [--node N]]\n"
            + "  preview (--data BATCHES | --pipeline FILE) [--model FILE | --run FILE] [--validation] [--limit 1..256] [--headless]\n"
            + "  check (--model FILE | --run FILE) (--data BATCHES | --pipeline FILE) [--validation-data FILE | --validation-pipeline FILE] [--headless]\n"
            + "Train/resume/predict: [--runtime auto|xla|iree] [--backend auto|cpu|gpu|metal] [--device N]\n"
            + "Train/predict default to auto/auto/0; resume restores its saved target by default. Metal is a legacy explicit GPU target.\n"
            + "[--autotune auto|on|off] [--tuning-budget SECONDS] [--retune]; Auto reuses valid profiles, On searches compiler settings.\n"
            + "--runtime selects the compiler; installed provider ids come from Runtimes.catalog(). Discovery does not open native devices.\n"
            + METAL_WARNING + "\n"
            + "XLA Metal only: [--allocator platform|bfc]; BFC only: [--memory-fraction NUMBER] [--preallocate]\n"
            + "Fraction is finite (0,1], default 1; preallocation defaults false. IREE accepts no allocator options.\n"
            + "Train/resume: [--validation-data LABELED_BATCHES | --validation-pipeline FILE] [--start-paused] [--headless] [--checkpoint FILE]\n"
            + "              [--save-model FILE] [--save-inference FILE]\n"
            + "Train only: [--monitor METRIC] [--monitor-mode min|max] [--min-delta NUMBER]\n"
            + "            [--patience N] [--best-checkpoint FILE] (requires validation)\n"
            + "            [--plateau METRIC] [--plateau-mode min|max] [--plateau-factor NUMBER]\n"
            + "            [--plateau-patience N] [--plateau-min-delta NUMBER] [--plateau-min-rate NUMBER]\n"
            + "            [--accumulation-steps N] (positive; SUM gradients, captured capability required for N>1)\n"
            + "Plateau requires validation and an artifact captured with runtime learning rate support.\n"
            + "The artifact's compiled schedule is frozen; configure warmup/cosine through the fluent API.\n"
            + "Native models, checkpoints and exports use .synmodel. Resume requires a saved run in the file; train starts fresh from its weights.\n"
            + "Resume restores saved data/pipeline configuration, runtime, outputs, accumulation and monitor/plateau state.\n"
            + "Resume keeps its saved execution profile; explicit runtime/tuning overrides or --retune permit changes.\n"
            + "A changed backend is checked on a private training state before continuing; missing profiles never silently switch targets.\n"
            + "Checkpoints without a Studio recipe need source paths; explicit source/runtime/output flags replace saved launch defaults.\n"
            + "Pipeline configuration owns seed/shuffle; --seed/--shuffle cannot accompany --pipeline.\n"
            + "No arguments opens Studio. Inspect/preview/check use Studio unless --headless.\n"
            + "Interactive startup shows a random Unicode Neurotik splash for 3.2 seconds; any key skips it.\n"
            + "Forms: F2 browse, Space cycles runtime/backend/allocator or toggles booleans. Training: Enter confirms start; p/r/s/w/m/i/t/q.\n";

    static CliOptions parse(String... args) {
        if (args.length == 0) throw new IllegalArgumentException("Missing command");
        String command = args[0];
        Set<String> allowed = switch (command) {
            case "train" -> Set.of("model", "data", "pipeline", "validation-data", "validation-pipeline", "epochs", "seed", "shuffle", "start-paused", "headless", "checkpoint", "save-model", "save-inference",
                    "monitor", "monitor-mode", "min-delta", "patience", "best-checkpoint",
                    "plateau", "plateau-mode", "plateau-factor", "plateau-patience", "plateau-min-delta", "plateau-min-rate", "accumulation-steps");
            case "resume" -> Set.of("epochs", "run", "data", "pipeline", "validation-data", "validation-pipeline", "start-paused", "headless", "checkpoint", "save-model", "save-inference");
            case "predict" -> Set.of("model", "data", "output", "headless");
            case "inspect" -> {
                var names = new HashSet<>(ViewOptions.FLAGS);
                names.addAll(Set.of("model", "run", "headless"));
                yield names;
            }
            case "preview" -> Set.of("model", "run", "data", "pipeline", "validation", "seed", "shuffle", "limit", "headless");
            case "check" -> Set.of("model", "run", "data", "pipeline", "validation-data", "validation-pipeline",
                    "epochs", "seed", "shuffle", "headless");
            default -> throw new IllegalArgumentException("Unknown command: " + command);
        };
        if (Set.of("train", "resume", "predict").contains(command)) {
            allowed = new HashSet<>(allowed);
            allowed.addAll(Set.of("runtime", "backend", "device", "allocator", "memory-fraction", "preallocate", "autotune", "tuning-budget", "retune"));
        }
        Set<String> switches = Set.of("shuffle", "start-paused", "headless", "validation", "preallocate", "retune");
        Map<String, String> values = new HashMap<>();
        Set<String> flags = new HashSet<>();
        for (int i = 1; i < args.length; i++) {
            String arg = args[i];
            if (!arg.startsWith("--") || !allowed.contains(arg.substring(2))) {
                throw new IllegalArgumentException("Unknown option: " + arg);
            }
            String name = arg.substring(2);
            if (values.containsKey(name) || flags.contains(name)) throw new IllegalArgumentException("Duplicate option: " + arg);
            if (switches.contains(name)) flags.add(name);
            else {
                if (++i == args.length || args[i].startsWith("--")) throw new IllegalArgumentException("Missing value: " + arg);
                values.put(name, args[i]);
            }
        }
        if (command.equals("train") || command.equals("predict")) require(values, "model");
        else if (command.equals("resume")) require(values, "run");
        else exclusive(values, "model", "run", !command.equals("preview"));
        boolean training = command.equals("train") || command.equals("resume") || command.equals("check");
        if (training || command.equals("preview")) exclusive(values, "data", "pipeline",
                !(values.containsKey("run") && (command.equals("resume") || command.equals("check"))));
        if (training && values.containsKey("validation-data") && values.containsKey("validation-pipeline"))
            throw new IllegalArgumentException("--validation-data and --validation-pipeline are mutually exclusive");
        if (values.containsKey("pipeline") && (values.containsKey("seed") || flags.contains("shuffle")))
            throw new IllegalArgumentException("--pipeline owns seed/shuffle; configure them in the Properties file");
        if (values.containsKey("run") && (values.containsKey("seed") || flags.contains("shuffle") || !command.equals("resume") && values.containsKey("epochs")))
            throw new IllegalArgumentException("Resume restores saved sampler configuration");
        if (flags.contains("validation") && !values.containsKey("model") && !values.containsKey("run"))
            throw new IllegalArgumentException("--validation requires --model or --run");
        if (command.equals("predict")) { require(values, "data"); require(values, "output"); }
        long epochs = command.equals("train") ? number(require(values, "epochs"), "epochs")
                : values.containsKey("epochs") ? number(require(values, "epochs"), "epochs") : command.equals("resume") ? 0 : 1;
        if (epochs <= 0 && !(command.equals("resume") && !values.containsKey("epochs"))) throw new IllegalArgumentException("epochs must be positive");
        long accumulation = values.containsKey("accumulation-steps")
                ? number(require(values, "accumulation-steps"), "accumulation-steps") : 1;
        if (accumulation <= 0 || accumulation > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("accumulation-steps must be a positive 32-bit integer");
        }
        long seed = values.containsKey("seed") ? number(values.get("seed"), "seed") : 0;
        if (flags.contains("headless") && flags.contains("start-paused")) {
            throw new IllegalArgumentException("--start-paused requires interactive controls");
        }
        ValidationMonitor monitor = null;
        if (values.containsKey("monitor")) {
            requireValidation(values);
            String metric = require(values, "monitor");
            monitor = switch (values.getOrDefault("monitor-mode", "min")) {
                case "min" -> ValidationMonitor.minimize(metric);
                case "max" -> ValidationMonitor.maximize(metric);
                default -> throw new IllegalArgumentException("monitor-mode must be min or max");
            };
            if (values.containsKey("min-delta")) {
                try { monitor = monitor.minDelta(Double.parseDouble(require(values, "min-delta"))); }
                catch (NumberFormatException failure) { throw new IllegalArgumentException("Invalid min-delta", failure); }
            }
            if (values.containsKey("patience")) monitor = monitor.patience(number(require(values, "patience"), "patience"));
            if (values.containsKey("best-checkpoint")) monitor = monitor.saveBest(path(values, "best-checkpoint"));
        } else {
            for (String dependent : Set.of("monitor-mode", "min-delta", "patience", "best-checkpoint")) {
                if (values.containsKey(dependent)) throw new IllegalArgumentException("--" + dependent + " requires --monitor");
            }
        }
        ReduceLROnPlateau plateau = null;
        if (values.containsKey("plateau")) {
            requireValidation(values);
            String metric = require(values, "plateau");
            plateau = switch (values.getOrDefault("plateau-mode", "min")) {
                case "min" -> ReduceLROnPlateau.minimize(metric);
                case "max" -> ReduceLROnPlateau.maximize(metric);
                default -> throw new IllegalArgumentException("plateau-mode must be min or max");
            };
            if (values.containsKey("plateau-factor")) plateau = plateau.factor(decimal(values, "plateau-factor"));
            if (values.containsKey("plateau-patience")) plateau = plateau.patience(number(require(values, "plateau-patience"), "plateau-patience"));
            if (values.containsKey("plateau-min-delta")) plateau = plateau.minDelta(decimal(values, "plateau-min-delta"));
            if (values.containsKey("plateau-min-rate")) plateau = plateau.minRate(decimal(values, "plateau-min-rate"));
        } else {
            for (String dependent : Set.of("plateau-mode", "plateau-factor", "plateau-patience", "plateau-min-delta", "plateau-min-rate")) {
                if (values.containsKey(dependent)) throw new IllegalArgumentException("--" + dependent + " requires --plateau");
            }
        }
        boolean xlaOptions = values.containsKey("allocator") || values.containsKey("memory-fraction") || flags.contains("preallocate");
        String provider = values.containsKey("runtime") ? require(values, "runtime") : xlaOptions ? "xla" : "auto";
        String deviceType = values.getOrDefault("backend", "auto");
        RuntimeConfiguration target = switch (deviceType) {
            case "auto", "cpu", "gpu", "metal" -> new RuntimeConfiguration(provider, deviceType, 0, Map.of());
            default -> throw new IllegalArgumentException("--backend must be auto, cpu or gpu (legacy: metal)");
        };
        for (String name : Set.of("allocator", "memory-fraction")) {
            if (values.containsKey(name)) target = target.option(name, require(values, name));
        }
        if (flags.contains("preallocate")) target = target.option("preallocate", "true");
        if (!target.provider().equals("xla") && !target.options().isEmpty())
            throw new IllegalArgumentException("--allocator, --memory-fraction and --preallocate are XLA-only options");
        if (values.containsKey("device")) {
            long ordinal = number(require(values, "device"), "device");
            if (ordinal < 0 || ordinal > Integer.MAX_VALUE)
                throw new IllegalArgumentException("--device must be a nonnegative 32-bit ordinal");
            target = target.device((int) ordinal);
        }
        target = validateRuntime(target);
        CliOptions result = new CliOptions(command, path(values, "model"), path(values, "data"), path(values, "validation-data"), path(values, "run"),
                path(values, "output"), epochs, flags.contains("start-paused"), flags.contains("headless"),
                path(values, "checkpoint"), path(values, "save-model"), path(values, "save-inference"), seed, flags.contains("shuffle"), monitor, plateau,
                (int) accumulation, path(values, "pipeline"), path(values, "validation-pipeline"),
                ViewOptions.parse(values), flags.contains("validation"), target,
                values.containsKey("runtime") || values.containsKey("backend") || values.containsKey("device") || xlaOptions,
                new RuntimeOptimization.Settings(autotuning(values.getOrDefault("autotune", "auto")),
                        tuningBudget(values.getOrDefault("tuning-budget", "30")), flags.contains("retune")),
                Map.of(), values.containsKey("autotune") || values.containsKey("tuning-budget") || flags.contains("retune"));
        result.validateOutputs(Set.of(), monitor);
        return result;
    }

    /** Carries an already admitted target through cold artifact navigation without accepting ignored CLI flags. */
    CliOptions withRuntimeOptions(RuntimeConfiguration target) {
        return new CliOptions(command, model, data, validationData, run, output, epochs, startPaused, headless,
                checkpoint, saveModel, saveInference, seed, shuffle, monitor, plateau, accumulationSteps,
                pipeline, validationPipeline, view, validationPreview, target, true, optimization, optimizationProfile, optimizationExplicit);
    }

    private static RuntimeOptimization.Autotuning autotuning(String value) {
        try { return RuntimeOptimization.Autotuning.valueOf(value.toUpperCase(java.util.Locale.ROOT)); }
        catch (IllegalArgumentException failure) { throw new IllegalArgumentException("--autotune must be auto, on or off", failure); }
    }
    private static int tuningBudget(String value) {
        long seconds = number(value, "tuning-budget");
        if (seconds < 1 || seconds > 3600) throw new IllegalArgumentException("--tuning-budget must be 1..3600 seconds");
        return (int) seconds;
    }
    CliOptions withOptimization(RuntimeOptimization.Settings settings, Map<String, String> profile, boolean explicit) {
        return new CliOptions(command, model, data, validationData, run, output, epochs, startPaused, headless,
                checkpoint, saveModel, saveInference, seed, shuffle, monitor, plateau, accumulationSteps,
                pipeline, validationPipeline, view, validationPreview, runtimeOptions, runtimeExplicit, settings, profile, explicit);
    }

    /** Cold admission shared by CLI selections and saved launch recipes; native providers remain authoritative. */
    static RuntimeConfiguration validateRuntime(RuntimeConfiguration target) {
        var options = target.options();
        if (target.provider().equals("xla") && target.deviceType().equals("gpu")) {
            validateRuntime(new RuntimeConfiguration("xla", "metal", target.deviceOrdinal(), options));
            return target;
        }
        if (Set.of("auto", "gpu").contains(target.deviceType()) || target.provider().equals("auto")) {
            if (!options.isEmpty()) throw new IllegalArgumentException("Automatic target selection accepts no provider-specific options");
            return target;
        }
        if (target.provider().equals("iree") && !Set.of("optimization-level").containsAll(options.keySet()))
            throw new IllegalArgumentException("Unknown IREE runtime option");
        if (!target.provider().equals("xla")) return target;
        if (!Set.of("cpu-device-count", "allocator", "memory-fraction", "preallocate", "library", "sha256", "optimization-level")
                .containsAll(options.keySet())) throw new IllegalArgumentException("Unknown XLA runtime option");
        boolean cpu = target.deviceType().equals("cpu"), metal = target.deviceType().equals("metal");
        if (!cpu && !metal && !target.deviceType().equals("plugin"))
            throw new IllegalArgumentException("Unknown XLA device type: " + target.deviceType());
        for (String key : options.keySet()) {
            boolean valid = switch (key) {
                case "cpu-device-count", "optimization-level" -> cpu;
                case "allocator", "memory-fraction", "preallocate" -> metal;
                case "library", "sha256" -> metal || target.deviceType().equals("plugin");
                default -> false;
            };
            if (!valid) throw new IllegalArgumentException("XLA option " + key + " is not valid for " + target.deviceType());
        }
        if (cpu) {
            long count = number(options.getOrDefault("cpu-device-count", "1"), "cpu-device-count");
            if (count <= 0 || count > Integer.MAX_VALUE || target.deviceOrdinal() >= count)
                throw new IllegalArgumentException("Invalid XLA CPU device count or ordinal");
        }
        if (metal) {
            if (target.deviceOrdinal() != 0) throw new IllegalArgumentException("Metal supports only device ordinal 0");
            if (options.containsKey("library") || options.containsKey("sha256")) {
                if (!options.keySet().equals(Set.of("library", "sha256")))
                    throw new IllegalArgumentException("The Metal plugin requires library and sha256 without Graft allocator options");
                return target;
            }
            String allocator = options.getOrDefault("allocator", "platform");
            if (!Set.of("platform", "bfc").contains(allocator))
                throw new IllegalArgumentException("--allocator must be platform or bfc");
            if ((options.containsKey("memory-fraction") || options.containsKey("preallocate")) && !allocator.equals("bfc"))
                throw new IllegalArgumentException("--memory-fraction and --preallocate require --backend metal --allocator bfc");
            if (options.containsKey("memory-fraction")) {
                double fraction = decimal(options, "memory-fraction");
                if (!Double.isFinite(fraction) || fraction <= 0 || fraction > 1 || (float) fraction <= 0)
                    throw new IllegalArgumentException("memory-fraction must be finite and in (0,1]");
            }
            if (options.containsKey("preallocate") && !Set.of("true", "false").contains(options.get("preallocate")))
                throw new IllegalArgumentException("preallocate must be true or false");
        }
        return target;
    }
    Path modelOrRun() { return model == null ? run : model; }
    CliOptions withArtifact(Path modelFile, Path runFile) {
        return new CliOptions(command, modelFile, data, validationData, runFile, output, epochs, startPaused, headless,
                checkpoint, saveModel, saveInference, seed, shuffle, monitor, plateau, accumulationSteps,
                pipeline, validationPipeline, view, validationPreview, runtimeOptions, runtimeExplicit, optimization, optimizationProfile, optimizationExplicit);
    }
    CliOptions withSources(Path training, Path trainingPipeline, Path validation, Path evaluationPipeline) {
        return new CliOptions(command, model, training, validation, run, output, epochs, startPaused, headless,
                checkpoint, saveModel, saveInference, seed, shuffle, monitor, plateau, accumulationSteps,
                trainingPipeline, evaluationPipeline, view, validationPreview, runtimeOptions, runtimeExplicit, optimization, optimizationProfile, optimizationExplicit);
    }
    CliOptions withCheckpoint(Path destination) {
        return new CliOptions(command, model, data, validationData, run, output, epochs, startPaused, headless,
                destination, saveModel, saveInference, seed, shuffle, monitor, plateau, accumulationSteps,
                pipeline, validationPipeline, view, validationPreview, runtimeOptions, runtimeExplicit, optimization, optimizationProfile, optimizationExplicit);
    }

    /** Shared admission for ordinary inputs, resolved pipeline manifests and restored monitor policy. */
    void validateOutputs(Set<Path> sources, ValidationMonitor policy) {
        var inputs = new java.util.ArrayList<Path>(sources);
        for (Path path : new Path[] {model, data, validationData, pipeline, validationPipeline}) {
            if (path != null) inputs.add(path);
        }
        var outputs = new java.util.ArrayList<Path>();
        try {
            for (Path destination : new Path[] {output, checkpoint, saveModel, saveInference}) {
                if (destination == null) continue;
                for (Path source : inputs) {
                    if (ArtifactPaths.sameTarget(destination, source)) {
                        throw new IllegalArgumentException("Output would overwrite input: " + source);
                    }
                }
                if (run != null && ArtifactPaths.sameTarget(destination, run)) {
                    throw new IllegalArgumentException("Output would overwrite run input: " + run);
                }
                for (Path previous : outputs) {
                    if (ArtifactPaths.sameTarget(destination, previous)) {
                        throw new IllegalArgumentException("Output paths must differ from one another");
                    }
                }
                outputs.add(destination);
            }
            if (policy == null || policy.bestCheckpoint().isEmpty()) return;
            Path best = policy.bestCheckpoint().orElseThrow();
            // Resuming from a saved best run is legitimate; only this output may alias --run.
            for (Path path : inputs) {
                if (ArtifactPaths.sameTarget(best, path)) {
                    throw new IllegalArgumentException("Best checkpoint would overwrite input: " + path);
                }
            }
            for (Path destination : outputs) {
                if (ArtifactPaths.sameTarget(best, destination)) {
                    throw new IllegalArgumentException("Best checkpoint must differ from all other outputs");
                }
            }
        } catch (java.io.IOException failure) {
            throw new IllegalArgumentException("Cannot verify input/output path identity", failure);
        }
    }

    void validateArtifactDestinations(ValidationMonitor policy) {
        StudioArtifact.MODEL_FILE.requireName(checkpoint);
        StudioArtifact.MODEL_FILE.requireName(saveModel);
        StudioArtifact.MODEL_FILE.requireName(saveInference);
        if (policy != null) policy.bestCheckpoint().ifPresent(StudioArtifact.MODEL_FILE::requireName);
    }

    private static void exclusive(Map<String, String> values, String first, String second, boolean required) {
        if (values.containsKey(first) && values.containsKey(second)
                || required && !values.containsKey(first) && !values.containsKey(second))
            throw new IllegalArgumentException((required ? "Specify exactly one of --" : "Choose at most one of --")
                    + first + " and --" + second);
    }

    private static void requireValidation(Map<String, String> values) {
        if (!values.containsKey("validation-data") && !values.containsKey("validation-pipeline")) {
            throw new IllegalArgumentException("Monitoring/plateau requires --validation-data or --validation-pipeline");
        }
    }

    private static String require(Map<String, String> values, String key) {
        String value = values.get(key);
        if (value == null || value.isBlank()) throw new IllegalArgumentException("Required: --" + key);
        return value;
    }
    private static Path path(Map<String, String> values, String key) {
        return values.containsKey(key) ? Path.of(require(values, key)) : null;
    }
    private static long number(String value, String name) {
        try { return Long.parseLong(value); }
        catch (NumberFormatException failure) { throw new IllegalArgumentException("Invalid " + name + ": " + value, failure); }
    }
    private static double decimal(Map<String, String> values, String name) {
        try { return Double.parseDouble(require(values, name)); }
        catch (NumberFormatException failure) { throw new IllegalArgumentException("Invalid " + name, failure); }
    }
}
