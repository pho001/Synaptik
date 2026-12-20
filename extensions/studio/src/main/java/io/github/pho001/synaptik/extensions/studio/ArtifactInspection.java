package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.ArtifactPaths;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.lang.reflect.RecordComponent;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalInt;
import java.util.OptionalLong;

/** Detached logical metadata only: browsing never compiles or evaluates the stored program. */
final class ArtifactInspection {
    record Opened(CliOptions options, ArtifactInspection document) {}
    record Saved(Path path, List<String> omittedPhases, Opened current) {}

    /** Opens the native document once; its verified contents decide whether Resume is available. */
    static Opened open(Path path) throws IOException {
        path = StudioArtifact.modelPath(path);
        return inspected(path, loaded(Artifacts.open(path), path));
    }

    static Opened inspectPublication(Path path, ModelArtifact model, String version) throws IOException {
        return inspected(path, loaded(new Artifacts.Opened(model, version), path));
    }

    static Opened publishRevisionAs(Path destination, ModelArtifact revision, Path source, String sourceVersion,
                                    String destinationVersion) throws IOException {
        destination = destination.toAbsolutePath().normalize();
        boolean current = sameDocument(source, destination);
        revision = prepareRevision(revision, source, sourceVersion, destination, current);
        var token = SnapshotFiles.saveModel(destination, revision, current ? sourceVersion : destinationVersion);
        return inspectPublication(destination, revision, token);
    }

    private static boolean sameDocument(Path source, Path destination) throws IOException {
        return source != null && Files.isDirectory(destination.getParent())
                && ArtifactPaths.samePublicationPath(source, destination);
    }

    static ModelArtifact prepareRevision(ModelArtifact revision, Path source, String version,
                                         Path destination, boolean current) throws IOException {
        if (revision.runSection().isEmpty()) return revision;
        var run = loaded(new Artifacts.Opened(revision, version), source).run();
        return prepareRun(revision, run, source, destination, current);
    }

    private static ModelArtifact prepareRun(ModelArtifact revision, RunCheckpoint run, Path source,
                                            Path destination, boolean current) throws IOException {
        var best = run.options().monitor().flatMap(ValidationMonitor::bestCheckpoint).orElse(null);
        boolean guarded = run.bestDestinationVersion().isPresent()
                || run.pendingBestSave().flatMap(RunCheckpoint.PendingBestSave::expectedVersion).isPresent();
        if (best != null && (!current || guarded)) {
            Files.createDirectories(destination.getParent());
            if (ArtifactPaths.followsPublication(best, destination))
                throw new IOException("A copy of this run cannot replace its monitored checkpoint: " + best);
        }
        var rebased = RunFiles.rebase(run, source, destination);
        // Persist an implicit receipt before an edit changes the copied document's own version.
        if (rebased == run && !guarded && revision.runSection().isPresent()) return revision;
        return revision.withRunSection(RunFiles.encode(rebased).runSection().orElseThrow());
    }

    private static Opened inspected(Path path, ArtifactInspection document) {
        String flag = document.run() == null ? "--model" : "--run";
        return new Opened(CliOptions.parse("inspect", flag, path.toString()), document);
    }

    private static ArtifactInspection loaded(Artifacts.Opened opened, Path path) throws IOException {
        return loaded(opened, path, RunFiles.decode(opened, path).orElse(null));
    }

    static ArtifactInspection loaded(Artifacts.Opened opened, Path path, RunCheckpoint run) {
        return new ArtifactInspection(opened.artifact(), run, path.toString(), opened.version());
    }

    static void requireOnnxPath(Path path) {
        if (StudioArtifact.named(path) != StudioArtifact.ONNX_MODEL)
            throw new IllegalArgumentException("Choose an .onnx filename: " + path);
    }

    /** Publishes the selected phases while keeping training data separate from model outputs. */
    Path saveAs(CliOptions options, char kind, Path destination) throws IOException {
        return saveAs(options, kind, destination, null, Onnx.ExportOptions.DEFAULT).path();
    }

    Saved saveAs(CliOptions options, char kind, Path destination, String expectedVersion, Onnx.ExportOptions onnx)
            throws IOException {
        if (kind != 'w' && kind != 'm' && kind != 'i' && kind != 'o') throw new IllegalArgumentException("Unknown export kind");
        if (kind == 'w' && run() == null) throw new IllegalArgumentException("This file has no saved training run");
        for (Path source : new Path[] {options.data(), options.pipeline(),
                options.validationData(), options.validationPipeline()}) {
            protect(destination, source);
        }
        if (run() != null) {
            for (boolean validation : new boolean[] {false, true}) {
                var source = TrainingConfiguration.savedSource(run(), options.modelOrRun(), validation);
                protect(destination, source.data());
                protect(destination, source.pipeline());
                if (source.pipeline() != null && Files.exists(destination, java.nio.file.LinkOption.NOFOLLOW_LINKS)) {
                    for (Path input : source.files()) protect(destination, input);
                }
            }
        }
        destination = destination.toAbsolutePath().normalize();
        if (kind == 'o') {
            requireOnnxPath(destination);
            if (Files.exists(destination, java.nio.file.LinkOption.NOFOLLOW_LINKS)) SnapshotFiles.requireReplaceable(destination);
            Files.createDirectories(destination.getParent());
            var result = expectedVersion == null
                    ? Onnx.writeNew(destination, model(), Onnx.WeightStorage.AUTO, onnx)
                    : Onnx.write(destination, model(), Onnx.WeightStorage.AUTO, onnx);
            return new Saved(destination, result.omittedPhases(), null);
        }
        StudioArtifact.MODEL_FILE.requireName(destination);
        boolean current = sameDocument(options.modelOrRun(), destination);
        var artifact = switch (kind) {
            case 'w' -> prepareRun(model(), run(), options.modelOrRun(), destination, current);
            case 'i' -> model().inferenceOnly();
            default -> model().withoutRunSection();
        };
        if (version != null && current) expectedVersion = version;
        var token = SnapshotFiles.saveModel(destination, artifact, expectedVersion);
        return new Saved(destination, kind == 'i' ? omittedByNativeProjection() : List.of(),
                current ? inspectPublication(destination, artifact, token) : null);
    }

    private List<String> omittedByNativeProjection() {
        var program = model().program();
        var omitted = new ArrayList<String>();
        if (program.training().isPresent()) omitted.add("frozen optimizer training");
        if (program.evaluation().isPresent()) omitted.add("evaluation");
        program.statefulTraining().ifPresent(training -> {
            for (var algorithm : training.algorithms()) {
                var label = "algorithm '" + algorithm.name() + "'";
                if (algorithm.initialization().isPresent()) omitted.add(label + " initialization");
                if (algorithm.update().isPresent()) omitted.add(label + " update");
                if (algorithm.initialization().isEmpty() && algorithm.update().isEmpty()) omitted.add(label);
            }
        });
        return List.copyOf(omitted);
    }

    private static void protect(Path destination, Path input) throws IOException {
        if (input != null && ArtifactPaths.sameTarget(destination, input))
            throw new IllegalArgumentException("Save-as would overwrite input: " + input);
    }

    record Region(String path, Graph graph) {
        Region {
            Objects.requireNonNull(path, "path");
            Objects.requireNonNull(graph, "graph");
        }
    }

    private record Context(Region region, Map<ValueId, String> labels, GraphRegion boundary) {}

    private static final ClassValue<RecordComponent[]> COMPONENTS = new ClassValue<>() {
        @Override protected RecordComponent[] computeValue(Class<?> type) {
            return type.getRecordComponents();
        }
    };

    private final ModelArtifact model;
    private final RunCheckpoint run;
    private final String title;
    private final String version;
    private final Map<String, StatefulGraph> programs;
    private final List<Region> roots;

    private ArtifactInspection(ModelArtifact model, RunCheckpoint run, String title, String version) {
        this.model = Objects.requireNonNull(model, "model");
        this.run = run;
        this.title = Objects.requireNonNull(title, "title");
        this.version = version;
        var stored = new java.util.LinkedHashMap<String, StatefulGraph>();
        model.program().tensorInference().ifPresent(value -> stored.put("inference", value));
        model.program().training().ifPresent(value -> stored.put("training", value.graph()));
        model.program().statefulTraining().ifPresent(training -> {
            for (int i = 0; i < training.algorithms().size(); i++) {
                var algorithm = training.algorithms().get(i);
                String scope = "training/algorithm-" + i;
                algorithm.initialization().filter(StatefulTraining.Step.class::isInstance)
                        .map(StatefulTraining.Step.class::cast).ifPresent(step -> stored.put(scope + "/initialization", step.graph()));
                algorithm.update().filter(StatefulTraining.Step.class::isInstance)
                        .map(StatefulTraining.Step.class::cast).ifPresent(step -> stored.put(scope + "/update", step.graph()));
            }
        });
        model.program().evaluation().ifPresent(value -> stored.put("evaluation", value.graph()));
        roots = stored.entrySet().stream()
                .map(entry -> new Region(entry.getKey(), entry.getValue().graph().graph())).toList();
        model.program().training().flatMap(value -> value.accumulationClear())
                .ifPresent(value -> stored.put("training/accumulation-clear", value));
        programs = Map.copyOf(stored);
    }

    static ArtifactInspection load(Path model, Path run) throws IOException {
        if ((model == null) == (run == null))
            throw new IllegalArgumentException("Choose exactly one .synmodel document");
        Path path = StudioArtifact.modelPath(model == null ? run : model);
        var document = loaded(Artifacts.open(path), path);
        if (run != null && document.run() == null) throw TrainingConfiguration.noRun(run);
        return document;
    }

    static ArtifactInspection from(ModelArtifact model, RunCheckpoint run, String title) {
        return new ArtifactInspection(model, run, title, null);
    }

    ModelArtifact model() { return model; }
    RunCheckpoint run() { return run; }
    String title() { return title; }
    String version() { return version; }

    List<String> summary() {
        var lines = new ArrayList<String>();
        lines.add((run == null ? "Model artifact: " : "Run checkpoint: ") + title);
        lines.add(StudioArtifact.hierarchy(model).isPresent()
                ? "Stored structure: declared NN hierarchy metadata and logical IR graphs."
                : "Stored structure: logical IR graphs; NN hierarchy metadata is unavailable (not stored).");
        lines.add("Inspection is cold metadata only; no XLA compilation or numerical evaluation.");
        lines.add("State entries: " + model.state().schema().entries().size());
        for (StateRole role : StateRole.values()) {
            long count = model.state().schema().entries().stream().filter(entry -> entry.role() == role).count();
            lines.add("State " + role + ": " + count);
        }
        model.storedValues().entrySet().stream().sorted(Map.Entry.comparingByKey())
                .forEach(entry -> lines.add("Stored host value " + entry.getKey() + ": " + valueType(entry.getValue().type())));
        attributes(lines, "shape bindings", Map.class, model.program().dimensions());
        for (var root : roots) {
            Graph graph = root.graph();
            lines.add(root.path() + ": " + graph.inputs().size() + " inputs, " + graph.nodes().size()
                    + " local nodes, " + graph.outputs().size() + " outputs");
        }
        model.program().structuredInference().ifPresent(graph -> lines.add("Structured inference: "
                + graph.root().inputs().size() + " inputs, " + graph.root().steps().size()
                + " root operations, " + graph.root().outputs().size() + " outputs"));
        if (model.program().training().isEmpty() && model.program().statefulTraining().isEmpty())
            lines.add("Training program: absent (inference-only artifact)");
        model.program().statefulTraining().ifPresent(training -> {
            lines.add("Training program: captured stateful algorithms (not an editable definition)");
            for (int i = 0; i < training.algorithms().size(); i++) {
                var algorithm = training.algorithms().get(i);
                lines.add("Training algorithm " + i + ": " + algorithm.name());
                algorithm.initialization().ifPresent(phase -> describeValuePhase(lines, "Initialization", phase));
                algorithm.update().ifPresent(step -> {
                    lines.add("  Update inputs: " + String.join(", ", step.inputs()));
                    lines.add("  Update outputs: " + String.join(", ", step.outputs()));
                    describeValuePhase(lines, "Update", step);
                });
            }
            lines.add("Use the Java statefulTraining API to initialize or advance these algorithms.");
        });
        model.program().training().ifPresent(training -> {
            attributes(lines, "optimizer", training.optimizer().getClass(), training.optimizer());
            attributes(lines, "parameters", List.class, training.parameters());
            attributes(lines, "parameter groups", List.class, training.parameterGroups());
            attributes(lines, "loss scaling", Optional.class, training.lossScaling());
            attributes(lines, "training metrics", List.class, training.metrics());
            attributes(lines, "learning rate policy", Optional.class, training.learningRate());
            lines.add("Accumulation clear IR: " + (training.accumulationClear().isPresent()
                    ? "training/accumulation-clear" : "absent"));
        });
        if (model.program().evaluation().isEmpty()) lines.add("Evaluation program: absent");
        model.program().evaluation().ifPresent(value -> attributes(lines, "evaluation metrics", List.class, value.metrics()));
        if (run != null) {
            attributes(lines, "run options", run.options().getClass(), run.options());
            attributes(lines, "progress", run.progress().getClass(), run.progress());
            attributes(lines, "metrics", run.metrics().getClass(), run.metrics());
            source(lines, "training source", run.source());
            if (run.configuration().isEmpty()) lines.add("Saved launch configuration: unavailable (choose source paths when resuming)");
            else {
                lines.add("Saved launch configuration:");
                run.configuration().entrySet().stream().sorted(Map.Entry.comparingByKey())
                        .forEach(entry -> lines.add(entry.getKey() + " = " + entry.getValue()));
            }
            if (run.validationSource().isPresent()) source(lines, "validation source", run.validationSource().orElseThrow());
            else lines.add("validation source: absent");
            lines.add("Source records are identities and sampler cursors, not stored training/validation data content.");
        }
        return List.copyOf(lines);
    }

    List<StateEntry> states(String filter, DataType dtype, StateRole role) {
        String needle = filter == null ? "" : filter.toLowerCase(Locale.ROOT);
        return model.state().schema().entries().stream()
                .filter(entry -> entry.name().toLowerCase(Locale.ROOT).contains(needle))
                .filter(entry -> dtype == null || entry.descriptor().dataType() == dtype)
                .filter(entry -> role == null || entry.role() == role).toList();
    }

    List<Region> roots() { return roots; }

    /** Inference public ports come from explicit bindings/publications, never from NN labels. */
    List<String> signature() {
        var program = model.program();
        if (program.structuredInference().isPresent()) {
            var root = program.structuredInference().orElseThrow().root();
            var lines = new ArrayList<String>();
            lines.add("INFERENCE INPUTS");
            for (int i = 0; i < root.inputs().size(); i++)
                lines.add(program.inputNames().get(i) + ": " + valueType(root.inputs().get(i).type()));
            if (root.inputs().isEmpty()) lines.add("No public inputs.");
            lines.add("");
            lines.add("INFERENCE OUTPUTS");
            for (int i = 0; i < root.outputs().size(); i++)
                lines.add(program.outputNames().get(i) + ": " + valueType(root.outputs().get(i).type()));
            lines.add("");
            lines.add("Bound state: " + program.schema().entries().size() + " entries (shown in State)");
            return List.copyOf(lines);
        }
        var stored = program.inference();
        var graph = stored.graph().graph();
        var inputNames = program.inputNames();
        var outputNames = program.outputNames();
        var lines = new ArrayList<String>();
        lines.add("INFERENCE INPUTS");
        int publicIndex = 0;
        for (var descriptor : publicInputs(stored)) lines.add(inputNames.get(publicIndex++) + ": " + descriptor);
        if (publicIndex == 0) lines.add("No public inputs.");
        lines.add("");
        lines.add("INFERENCE OUTPUTS");
        for (int i = 0; i < stored.forwardOutputCount(); i++)
            lines.add(outputNames.get(i) + ": " + graph.value(stored.graph().forwardOutputs().get(i)).descriptor());
        if (stored.forwardOutputCount() == 0) lines.add("No public outputs.");
        lines.add("");
        lines.add("Bound state: " + stored.bindings().size() + " entries (shown in State)");
        lines.add("State updates and gradient publications are separate from the public inference outputs.");
        return List.copyOf(lines);
    }

    static void describeValuePhase(List<String> lines, String label, StatefulTraining.Phase phase) {
        if (!(phase instanceof StatefulTraining.ValueStep step)) return;
        var root = step.graph().root();
        lines.add(label + " structured graph: " + root.steps().size() + " root operations");
        for (var input : root.inputs())
            lines.add("  Input " + input.name() + ": " + valueType(input.type()));
        var defaults = new java.util.TreeMap<Integer, StructuredGraph.Port>();
        for (var operation : root.steps()) {
            if (operation instanceof StructuredGraph.Builtin builtin && builtin.kind() == StructuredGraph.Kind.DEFAULT_INPUT)
                defaults.put(builtin.axis(), builtin.outputs().getFirst());
            else if (operation instanceof StructuredGraph.StoredInput input && input.position() >= 0)
                defaults.put(input.position(), input.output());
        }
        defaults.values().forEach(port -> lines.add("  Overridable input " + port.name() + ": " + valueType(port.type())));
        for (int i = 0; i < step.publicOutputCount(); i++) {
            var output = root.outputs().get(i);
            lines.add("  Output " + output.name() + ": " + valueType(output.type()));
        }
        step.updates().forEach((name, index) -> lines.add("  State update " + name + " ← " + root.outputs().get(index).name()));
    }

    static String valueType(ValueType type) {
        return switch (type) {
            case ValueType.Tensor tensor -> tensor.descriptor().toString();
            case ValueType.Sequence sequence -> "Sequence<" + valueType(sequence.element()) + ">";
            case ValueType.OptionalValue optional -> "Optional<" + valueType(optional.element()) + ">";
            case ValueType.Associative map -> "Map<" + map.key() + ", " + valueType(map.element()) + ">";
            case ValueType.Sparse sparse -> "Sparse<" + sparse.descriptor() + ">";
            case ValueType.SparseSpecial sparse -> "Sparse<" + valueType(sparse.tensor()) + ">";
            case ValueType.Text text -> "STRING " + text.shape();
            case ValueType.Complex complex -> complex.precision() + " " + complex.shape();
        };
    }

    static List<TensorDescriptor> publicInputs(StatefulGraph stored) {
        var graph = stored.graph().graph();
        var bound = new java.util.BitSet(graph.inputs().size());
        for (var binding : stored.bindings()) bound.set(binding.inputIndex());
        var inputs = new ArrayList<TensorDescriptor>();
        for (int i = 0; i < graph.inputs().size(); i++)
            if (!bound.get(i)) inputs.add(graph.value(graph.inputs().get(i)).descriptor());
        return List.copyOf(inputs);
    }

    /** Typed bindings are proven only at a stored program root, never from labels or descriptors. */
    record DiagramPorts(Map<ValueId, String> roles, Map<ValueId, String> stateInputs) {
        DiagramPorts {
            roles = Map.copyOf(roles);
            stateInputs = Map.copyOf(stateInputs);
        }
    }

    DiagramPorts diagramPorts(Region region) {
        Context context = context(region);
        var states = new HashMap<ValueId, String>();
        StatefulGraph stored = programs.get(region.path());
        if (stored != null && stored.graph().graph() == region.graph()) {
            for (int i = 0; i < stored.bindings().size(); i++) {
                ValueId input = region.graph().inputs().get(stored.bindings().get(i).inputIndex());
                states.put(input, stored.schema().entries().get(i).name());
            }
        }
        var roles = new HashMap<>(context.labels());
        if (context.boundary() != null) {
            for (int i = 0; i < context.boundary().results().size(); i++)
                label(roles, context.boundary().results().get(i), "semantic result " + i);
            for (int i = 0; i < context.boundary().residuals().size(); i++)
                label(roles, context.boundary().residuals().get(i), "saved residual " + i);
        }
        return new DiagramPorts(roles, states);
    }

    /** Immediate children only; shared graph objects retain separate lexical paths. */
    List<Region> children(Region parent) {
        Context context = context(parent);
        var result = new ArrayList<Region>();
        if (parent.path().equals("training") && programs.containsKey("training/accumulation-clear")) {
            result.add(new Region("training/accumulation-clear", programs.get("training/accumulation-clear").graph().graph()));
        }
        for (GraphNode node : context.region().graph().nodes()) {
            String prefix = parent.path() + "/node/" + node.id().value() + "/";
            switch (node.operation()) {
                case GraphOperation.Primitive _, GraphOperation.Alias _ -> { }
                case GraphOperation.If operation -> {
                    result.add(new Region(prefix + "true", operation.whenTrue().graph()));
                    result.add(new Region(prefix + "false", operation.whenFalse().graph()));
                }
                case GraphOperation.While operation -> {
                    result.add(new Region(prefix + "condition", operation.condition().graph()));
                    result.add(new Region(prefix + "body", operation.body().graph()));
                }
                case GraphOperation.RuntimeIf operation -> {
                    result.add(new Region(prefix + "true", operation.whenTrue().graph()));
                    result.add(new Region(prefix + "false", operation.whenFalse().graph()));
                }
                case GraphOperation.RuntimeLoop operation -> result.add(new Region(prefix + "body", operation.body().graph()));
                case GraphOperation.Scan operation -> result.add(new Region(prefix + "body", operation.body().graph()));
            }
        }
        return List.copyOf(result);
    }

    List<String> regionDetails(Region region) {
        Context context = context(region);
        Graph graph = region.graph();
        var lines = new ArrayList<String>();
        lines.add("IR region: " + region.path());
        lines.add(graph.values().size() + " local values, " + graph.nodes().size() + " local nodes");
        ports(lines, "input", graph.inputs(), context);
        ports(lines, "output", graph.outputs(), context);
        if (context.boundary() != null) {
            ports(lines, "semantic result", context.boundary().results(), context);
            ports(lines, "saved residual", context.boundary().residuals(), context);
        }
        for (GraphNode node : graph.nodes()) {
            lines.add("node " + node.id().value() + " " + operationName(node.operation()) + " "
                    + ids(node.inputs()) + " -> " + ids(node.outputs()));
        }
        if (graph.nodes().isEmpty()) lines.add("No local operations (ports/aliases only).");
        return List.copyOf(lines);
    }

    List<String> nodeDetails(Region region, int nodeIndex) {
        Context context = context(region);
        if (nodeIndex < 0 || nodeIndex >= region.graph().nodes().size()) {
            throw new IllegalArgumentException("node index outside region " + region.path() + ": " + nodeIndex);
        }
        GraphNode node = region.graph().nodes().get(nodeIndex);
        var lines = new ArrayList<String>();
        lines.add(region.path() + "/node/" + nodeIndex + ": " + operationName(node.operation()));
        ports(lines, "operand", node.inputs(), context);
        ports(lines, "result", node.outputs(), context);
        switch (node.operation()) {
            case GraphOperation.Alias ignored -> { }
            case GraphOperation.Primitive primitive -> attributes(lines, "attributes",
                    primitive.operation().getClass(), primitive.operation());
            case GraphOperation.If operation -> {
                regionLink(lines, region, nodeIndex, "true", operation.whenTrue());
                regionLink(lines, region, nodeIndex, "false", operation.whenFalse());
            }
            case GraphOperation.While operation -> {
                attributes(lines, "carryCount", int.class, operation.carryCount());
                regionLink(lines, region, nodeIndex, "condition", operation.condition());
                regionLink(lines, region, nodeIndex, "body", operation.body());
            }
            case GraphOperation.RuntimeIf operation -> {
                regionLink(lines, region, nodeIndex, "true", operation.whenTrue());
                regionLink(lines, region, nodeIndex, "false", operation.whenFalse());
            }
            case GraphOperation.RuntimeLoop operation -> {
                attributes(lines, "carryCount", int.class, operation.carryCount());
                attributes(lines, "hasLimit", boolean.class, operation.hasLimit());
                attributes(lines, "usesCondition", boolean.class, operation.usesCondition());
                regionLink(lines, region, nodeIndex, "body", operation.body());
            }
            case GraphOperation.Scan operation -> {
                attributes(lines, "carryCount", int.class, operation.carryCount());
                attributes(lines, "sequenceCount", int.class, operation.sequenceCount());
                attributes(lines, "invariantCount", int.class, operation.invariantCount());
                attributes(lines, "emissionCount", int.class, operation.emissionCount());
                attributes(lines, "reverse", boolean.class, operation.reverse());
                attributes(lines, "lengthAware", boolean.class, operation.lengthAware());
                attributes(lines, "rowCarryCount", int.class, operation.rowCarryCount());
                attributes(lines, "sequenceRowAxes", List.class, operation.sequenceRowAxes());
                attributes(lines, "activity", Optional.class, operation.activity());
                regionLink(lines, region, nodeIndex, "body", operation.body());
            }
        }
        return List.copyOf(lines);
    }

    private Context context(Region requested) {
        String path = requested.path();
        int nested = path.indexOf("/node/");
        String root = nested < 0 ? path : path.substring(0, nested);
        StatefulGraph stored = programs.get(root);
        if (stored == null) throw new IllegalArgumentException("unknown IR region: " + path);
        Graph graph = stored.graph().graph();
        var labels = new HashMap<ValueId, String>();
        for (int i = 0; i < stored.bindings().size(); i++) {
            var binding = stored.bindings().get(i);
            String name = stored.schema().entries().get(i).name();
            label(labels, graph.inputs().get(binding.inputIndex()), "state input " + name);
            if (binding.updateIndex().isPresent()) {
                label(labels, stored.graph().forwardOutputs().get(binding.updateIndex().getAsInt()), "state update " + name);
            }
        }
        for (int i = 0; i < stored.graph().forwardOutputs().size(); i++) {
            label(labels, stored.graph().forwardOutputs().get(i), (i < stored.forwardOutputCount()
                    ? "public output " : "state publication ") + i);
        }
        for (var gradient : stored.graph().gradients()) {
            label(labels, gradient.value(), "gradient request " + gradient.requestIndex() + " target " + gradient.targetIndex());
            if (gradient.primal().isPresent()) label(labels, gradient.primal().orElseThrow(), "gradient primal");
        }
        GraphRegion boundary = null;
        int offset = root.length();
        while (offset < path.length()) {
            if (!path.startsWith("/node/", offset)) throw new IllegalArgumentException("invalid IR region: " + path);
            int roleStart = path.indexOf('/', offset + 6);
            if (roleStart < 0) throw new IllegalArgumentException("invalid IR region: " + path);
            int index;
            try { index = Integer.parseInt(path.substring(offset + 6, roleStart)); }
            catch (NumberFormatException failure) { throw new IllegalArgumentException("invalid IR region: " + path, failure); }
            if (index < 0 || index >= graph.nodes().size()) throw new IllegalArgumentException("invalid IR region: " + path);
            GraphNode node = graph.nodes().get(index);
            int end = path.indexOf('/', roleStart + 1);
            if (end < 0) end = path.length();
            String role = path.substring(roleStart + 1, end);
            boundary = child(node.operation(), role);
            var childLabels = new HashMap<ValueId, String>();
            int operandOffset = node.operation() instanceof GraphOperation.If
                    || node.operation() instanceof GraphOperation.RuntimeIf ? 1 : 0;
            int firstFormal = 0;
            if (node.operation() instanceof GraphOperation.RuntimeLoop) {
                label(childLabels, boundary.graph().inputs().getFirst(), "iteration index");
                label(childLabels, boundary.graph().inputs().get(1), "current condition");
                firstFormal = 2;
            }
            for (int i = firstFormal; i < boundary.graph().inputs().size(); i++) {
                String origin = labels.get(node.inputs().get(i + operandOffset));
                if (origin != null) label(childLabels, boundary.graph().inputs().get(i), "bound from " + origin);
            }
            labels = childLabels;
            graph = boundary.graph();
            offset = end;
        }
        if (requested.graph() != graph) throw new IllegalArgumentException("region graph does not belong to path " + path);
        return new Context(requested, labels, boundary);
    }

    private static GraphRegion child(GraphOperation operation, String role) {
        return switch (operation) {
            case GraphOperation.If value when role.equals("true") -> value.whenTrue();
            case GraphOperation.If value when role.equals("false") -> value.whenFalse();
            case GraphOperation.While value when role.equals("condition") -> value.condition();
            case GraphOperation.While value when role.equals("body") -> value.body();
            case GraphOperation.RuntimeIf value when role.equals("true") -> value.whenTrue();
            case GraphOperation.RuntimeIf value when role.equals("false") -> value.whenFalse();
            case GraphOperation.RuntimeLoop value when role.equals("body") -> value.body();
            case GraphOperation.Scan value when role.equals("body") -> value.body();
            default -> throw new IllegalArgumentException("operation has no region named " + role);
        };
    }

    private static void label(Map<ValueId, String> labels, ValueId value, String text) {
        labels.merge(value, text, (left, right) -> left + "; " + right);
    }

    private static void ports(List<String> lines, String role, List<ValueId> values, Context context) {
        for (int i = 0; i < values.size(); i++) {
            ValueId value = values.get(i);
            String label = context.labels().get(value);
            lines.add(role + "[" + i + "] %" + value.value() + " " + context.region().graph().value(value).descriptor()
                    + (label == null ? "" : " [" + label + "]"));
        }
        if (values.isEmpty()) lines.add(role + "s: none");
    }

    private static String operationName(GraphOperation operation) {
        return operation instanceof GraphOperation.Primitive primitive
                ? primitive.operation().getClass().getSimpleName() : operation.getClass().getSimpleName();
    }

    private static String ids(List<ValueId> values) {
        return values.stream().map(value -> "%" + value.value()).collect(java.util.stream.Collectors.joining(", ", "(", ")"));
    }

    private static void regionLink(List<String> lines, Region parent, int index, String role, GraphRegion region) {
        lines.add("region " + role + ": " + parent.path() + "/node/" + index + "/" + role
                + " (" + region.graph().nodes().size() + " local nodes, " + region.results().size()
                + " semantic results, " + region.residuals().size() + " saved residuals)");
    }

    private static void source(List<String> lines, String name, BatchSourceState state) {
        lines.add(name + ".kind (String): " + state.kind());
        lines.add(name + ".identity (String): " + state.identity());
        lines.add(name + ".epoch (long): " + state.epoch());
        lines.add(name + ".position (long): " + state.position());
        lines.add(name + ".payload: " + state.payload().length + " bytes of opaque provider-versioned sampler state");
    }

    /** Walks only detached attribute records, never graph bodies or tensor values. */
    private static void attributes(List<String> lines, String name, Class<?> declared, Object value) {
        if (value instanceof Optional<?> optional) {
            if (optional.isPresent()) attributes(lines, name, optional.orElseThrow().getClass(), optional.orElseThrow());
            else lines.add(name + ": absent");
        } else if (value instanceof OptionalInt optional) {
            lines.add(name + " (OptionalInt): " + (optional.isPresent() ? optional.getAsInt() : "absent"));
        } else if (value instanceof OptionalLong optional) {
            lines.add(name + " (OptionalLong): " + (optional.isPresent() ? optional.getAsLong() : "absent"));
        } else if (value instanceof OptionalDouble optional) {
            lines.add(name + " (OptionalDouble): " + (optional.isPresent() ? optional.getAsDouble() : "absent"));
        } else if (value instanceof List<?> list) {
            lines.add(name + " (List): " + list.size() + " entries");
            for (int i = 0; i < list.size(); i++) attributes(lines, name + "[" + i + "]", list.get(i).getClass(), list.get(i));
        } else if (value instanceof Map<?, ?> map) {
            lines.add(name + " (Map): " + map.size() + " entries");
            map.forEach((key, item) -> attributes(lines, name + "[" + key + "]", item.getClass(), item));
        } else if (value instanceof ScalarValue scalar) {
            String number = switch (scalar.dataType()) {
                case INT64 -> Long.toString(scalar.int64Value());
                case INT32 -> Integer.toString(scalar.int32Value());
                case BOOL -> Boolean.toString(scalar.booleanValue());
                case FLOAT64 -> Double.toString(scalar.float64Value());
                case FLOAT32 -> Float.toString(scalar.float32Value());
                case BFLOAT16, FLOAT16, FLOAT8_E4M3, FLOAT8_E5M2 -> "raw scalar";
            };
            lines.add(name + " (" + scalar.dataType() + "): " + number + " " + scalar);
        } else if (value instanceof Shape || value instanceof Dimension || value instanceof String
                || value instanceof Number || value instanceof Boolean || value instanceof Enum<?>) {
            lines.add(name + " (" + declared.getSimpleName() + "): " + value);
        } else if (value != null && value.getClass().isRecord()
                && !(value instanceof Graph) && !(value instanceof GraphRegion) && !(value instanceof StatefulGraph)) {
            lines.add(name + " (" + value.getClass().getSimpleName() + ")");
            for (RecordComponent component : COMPONENTS.get(value.getClass())) {
                try {
                    attributes(lines, name + "." + component.getName(), component.getType(), component.getAccessor().invoke(value));
                } catch (ReflectiveOperationException failure) {
                    throw new IllegalStateException("cannot inspect stored attribute " + name + "." + component.getName(), failure);
                }
            }
        } else {
            throw new IllegalArgumentException("unsupported detached attribute: " + name + " (" + declared.getName() + ")");
        }
    }
}
