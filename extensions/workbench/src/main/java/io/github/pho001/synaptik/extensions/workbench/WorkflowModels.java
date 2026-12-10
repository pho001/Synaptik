package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.InferenceSession;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Figure;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.FileOutput;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Network;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.WorkflowValue.Model;
import io.github.pho001.synaptik.extensions.workbench.WorkflowValue.TensorValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.trace.TraceContext;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.stream.IntStream;

final class WorkflowModels {
    private WorkflowModels() {}

    static final String BOUND_INPUT = "boundInputDimensions";
    static final String ONNX_BATCH_SHAPE = "onnxBatchShape";
    static final String REPAIR_ONNX_BATCH = "Keep batch dynamic";
    private static final String ONNX_BATCH_WARNING = "Warning · ONNX annotations constrain the batch";
    private static final String ONNX_BATCH_REPAIRED = "ONNX batch annotations repaired";
    private static final String INPUT_BINDING = "workbench.inputBinding";
    private static final DynamicDimension BATCH = new DynamicDimension("batch");

    record Template(TensorDescriptor input, List<String> layers, int seed) implements WorkflowValue {
        @Override public Workflow.Type type() { return Workflow.Type.MODEL; }
    }

    static final List<String> LAYERS = List.of("Dense 8", "ReLU", "Tanh", "GELU", "Conv2D 8 3 3",
            "MaxPool2D 2 2", "GlobalAveragePool2D", "Flatten", "Attention 2", "LayerNorm 8", "Softmax");

    static Node load(Workflow.Block block, Context context, Node[] inputs) throws IOException {
        var path = WorkflowFiles.source(block, context);
        if (isOnnx(path)) {
            boolean repair = repairsOnnxBatch(block);
            var imported = Onnx.readWithBatchDiagnostics(path, repair);
            var model = new Model(imported.model());
            var figures = new ArrayList<Figure>(describe(model, context));
            var batch = onnxBatchReport(imported, repair);
            if (batch != null) figures.addFirst(batch);
            return new Node(model, null, figures, null);
        }
        var model = read(path);
        return new Node(model, null, describe(model, context), null);
    }

    static boolean isOnnx(Path path) {
        return path.getFileName().toString().toLowerCase(Locale.ROOT).endsWith(".onnx");
    }

    static boolean repairsOnnxBatch(Workflow.Block block) {
        return REPAIR_ONNX_BATCH.equals(block.parameters().get(ONNX_BATCH_SHAPE));
    }

    static ValuesTable onnxBatchReport(Onnx.ImportResult imported, boolean repaired) {
        if (imported.batchShapeConflicts().isEmpty()) return null;
        var rows = imported.batchShapeConflicts().stream().map(conflict -> List.of(conflict.value(),
                Integer.toString(conflict.axis()), Long.toString(conflict.declared()), conflict.symbol())).toList();
        return new ValuesTable(repaired ? ONNX_BATCH_REPAIRED : ONNX_BATCH_WARNING,
                List.of("Tensor", "Axis", "Declared size", "Inferred batch"), rows);
    }

    static boolean isOnnxBatchReport(ValuesTable table) {
        return table.title().equals(ONNX_BATCH_WARNING) || table.title().equals(ONNX_BATCH_REPAIRED);
    }

    static Model read(Path path) throws IOException {
        return read(path, false);
    }

    static Model read(Path path, boolean repair) throws IOException {
        var name = path.getFileName().toString().toLowerCase(Locale.ROOT);
        if (name.endsWith(".synrun")) {
            var checkpoint = RunCheckpoints.load(path);
            return new Model(checkpoint.model(), null, null, checkpoint);
        }
        if (!isOnnx(path)) return new Model(Artifacts.load(path));
        return new Model(repair ? Onnx.readWithBatchDiagnostics(path, true).model() : Onnx.read(path));
    }

    static ModelRevision trainingRevision(ModelRevision revision, List<TensorDescriptor> training) {
        var root = revision.definition();
        if (!"Gusty".equals(root.attributes().get("architecture"))
                || training.size() != root.layer().inputs().size() + 1) return revision;
        var layer = root.layer();
        var forecast = root.children().stream().filter(child -> child.layer().name().equals("head/forecast")
                && child.layer().kind().equals("reshape")).findFirst().orElse(null);
        if (forecast == null) return revision;
        var projected = forecast.layer().inputs().getFirst().shape();
        var reshaped = forecast.layer().outputs().getFirst().shape();
        if (projected.rank() != 2 || reshaped.rank() != 3 || reshaped.dimension(1).staticSize().orElse(-1) != 1
                || !projected.dimension(0).equals(reshaped.dimension(0))
                || !projected.dimension(1).equals(reshaped.dimension(2))) return revision;
        var inputs = IntStream.range(0, layer.inputs().size()).mapToObj(index -> {
            var input = layer.inputs().get(index);
            var actual = training.get(index);
            var axes = input.shape().dimensions().toArray(Dimension[]::new);
            axes[0] = BATCH;
            try {
                WorkflowRun.validateTensor(1, input.withShape(Shape.ofDimensions(axes)), actual, Map.of());
            } catch (WorkflowRun.InputMismatch error) {
                throw new WorkflowRun.InputMismatch(1, "Model input " + (index + 1) + " · " + error.getMessage());
            }
            axes[0] = actual.shape().dimension(0);
            return input.withShape(Shape.ofDimensions(axes));
        }).toList();
        if (inputs.equals(layer.inputs())) return revision;
        var layers = root.children().stream().map(child -> {
            if (child != forecast) return child;
            var info = child.layer();
            return new ModelStructure(new LayerInfo(info.name(), "expandDims", info.inputs(), info.outputs(), List.of()),
                    List.of(), Map.of("input/0", child.attributes().get("input/0"), "axis", "1"));
        }).toList();
        var boundary = new LayerInfo(layer.name(), layer.kind(), inputs, layer.outputs(), layer.stateNames());
        return revision.withDefinition(new ModelStructure(boundary, layers, root.attributes()));
    }

    static Node save(Workflow.Block block, Context context, Node[] inputs) {
        var model = model(inputs[0]).model();
        boolean onnx = block.parameters().get("format").equals("ONNX inference");
        var file = onnx ? new FileOutput("Save ONNX…", "model.onnx", path -> Onnx.write(path, model.inferenceOnly()))
                : new FileOutput("Save Synaptik model…", "model.synmodel", path -> Artifacts.save(path, model));
        return new Node(null, null, List.of(file), null);
    }

    static Node build(Workflow.Block block, Context context, Node[] inputs) {
        var shape = block.parameters().get("shape").strip();
        if (shape.startsWith("[") && shape.endsWith("]")) shape = shape.substring(1, shape.length() - 1).strip();
        var axes = shape.split("[ ,]+");
        boolean deferred = axes.length >= 2 && Arrays.stream(axes).anyMatch(axis -> !axis.equals(BATCH.symbol()) && axisName(axis));
        Dimension[] dimensions;
        if (inputs[0] != null && !deferred) {
            var extents = tensor(inputs[0]).descriptor().shape();
            dimensions = extents.dimensions().toArray(Dimension[]::new);
            if (dimensions.length > 0) dimensions[0] = BATCH;
        } else {
            dimensions = new Dimension[axes.length];
            for (int i = 0; i < axes.length; i++) dimensions[i] = inputAxis(axes[i], i);
        }
        if (dimensions.length < 2) throw new IllegalArgumentException("Enter a batch dimension and at least one feature dimension.");
        for (int i = 1; i < dimensions.length; i++) {
            if (dimensions[i].equals(BATCH) || dimensions[i].staticSize().orElse(1) == 0)
                throw new IllegalArgumentException("Use batch only on the first axis and positive sizes on other axes.");
        }
        var recipe = block.parameters().get("layers").split("\\|");
        if (recipe.length > 64) throw new IllegalArgumentException("Use at most 64 layers.");
        var template = new Template(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(dimensions)),
                List.of(recipe), WorkflowBasic.integer(block, "seed"));
        if (Arrays.stream(dimensions).anyMatch(axis -> axis.isDynamic() && !axis.equals(BATCH))) {
            return new Node(template, null, List.of(new ValuesTable("Model template", List.of("Parameter", "Value"),
                    List.of(List.of("Input", template.input().shape().toString()),
                            List.of("Resolve symbols", "First training batch")))), null);
        }
        var model = materialize(context, template, template.input(), "");
        return new Node(model, null, describe(model, context), null);
    }

    private static Dimension inputAxis(String axis, int index) {
        if (axis.matches("\\+?[0-9]+")) {
            long extent = Long.parseLong(axis);
            return index == 0 && extent == 0 ? BATCH : new StaticDimension(extent);
        }
        if (axisName(axis)) return new DynamicDimension(axis);
        throw new IllegalArgumentException("Enter positive sizes or symbols, e.g. batch features.");
    }

    private static boolean axisName(String name) { return name.matches("[\\p{L}_][\\p{L}\\p{N}_.-]*"); }

    static Model bind(Context context, Template template, TensorDescriptor actual, String locked) {
        var input = template.input();
        var axes = input.shape().dimensions().toArray(Dimension[]::new);
        var fixed = new HashMap<Dimension, Long>();
        if (!locked.isBlank()) {
            for (String item : locked.split(", ")) {
                var pair = item.split("=", 2);
                if (pair.length != 2 || !pair[1].matches("[0-9]+"))
                    throw new IllegalArgumentException("Reset the invalid training input binding.");
                var symbol = new DynamicDimension(pair[0]);
                if (!symbol.equals(BATCH) && input.shape().dimensions().contains(symbol))
                    fixed.put(symbol, Long.parseLong(pair[1]));
            }
        }
        for (int i = 0; i < axes.length; i++) {
            var binding = fixed.get(axes[i]);
            if (binding != null) axes[i] = new StaticDimension(binding);
        }
        var expected = input.withShape(Shape.ofDimensions(axes));
        WorkflowRun.validateTensor(1, expected, actual, Map.of());
        ShapeBindings bindings;
        try {
            bindings = ShapeBindings.infer(List.of(input), List.of(actual), new ShapeBindings(fixed));
        } catch (IllegalArgumentException error) {
            throw new WorkflowRun.InputMismatch(1, expected, actual);
        }
        var resolved = new LinkedHashMap<String, Long>();
        for (int i = 0; i < axes.length; i++) {
            var symbol = input.shape().dimension(i);
            if (symbol instanceof DynamicDimension name && !symbol.equals(BATCH)) {
                long extent = bindings.dimensions().get(symbol);
                axes[i] = new StaticDimension(extent);
                resolved.put(name.symbol(), extent);
            }
        }
        var label = resolved.entrySet().stream().map(entry -> entry.getKey() + "=" + entry.getValue())
                .collect(java.util.stream.Collectors.joining(", "));
        context.progress().accept("Bound model input · " + label);
        return materialize(context, template, input.withShape(Shape.ofDimensions(axes)), label);
    }

    private static Model materialize(Context context, Template template, TensorDescriptor input, String binding) {
        var builder = io.github.pho001.synaptik.nn.model.Model.builder().seed(template.seed()).input(input);
        for (var layer : template.layers()) applyLayer(builder, layer);
        var definition = builder.build();
        try (var session = context.execution().inference(definition).compilePolymorphic()) {
            var artifact = named(session.artifact());
            if (!binding.isBlank()) artifact = withInputBinding(artifact, binding);
            return new Model(artifact, definition, definition.structure());
        }
    }

    static String inputBinding(ModelArtifact artifact) {
        return artifact.program().metadata().map(metadata -> metadata.properties().getOrDefault(INPUT_BINDING, "")).orElse("");
    }

    static ModelArtifact withInputBinding(ModelArtifact artifact, String binding) {
        var old = artifact.program().metadata().orElseGet(() -> new ModelMetadata("", "", "", "", 0, "", Map.of(), "", Map.of()));
        var properties = new LinkedHashMap<>(old.properties());
        if (binding.isBlank()) properties.remove(INPUT_BINDING); else properties.put(INPUT_BINDING, binding);
        var metadata = new ModelMetadata(old.graphName(), old.producerName(), old.producerVersion(), old.sourceDomain(),
                old.sourceVersion(), old.document(), properties, old.graphDocument(), old.graphProperties());
        return new ModelArtifact(artifact.program().withMetadata(metadata), artifact.state(), artifact.storedValues());
    }

    private static void applyLayer(ModelBuilder builder, String entry) {
        var parts = entry.strip().split("\\s+");
        int expected = switch (parts[0]) {
            case "Dense", "Attention", "LayerNorm" -> 1;
            case "Conv2D" -> 3;
            case "MaxPool2D" -> 2;
            default -> 0;
        };
        if (parts.length - 1 != expected) throw new IllegalArgumentException(parts[0] + " needs " + expected + " positive integers.");
        var a = Arrays.stream(parts).skip(1).mapToInt(Integer::parseInt).toArray();
        if (Arrays.stream(a).anyMatch(value -> value < 1 || value > 4096))
            throw new IllegalArgumentException("Each layer size must be from 1 to 4096.");
        switch (parts[0]) {
            case "Dense" -> builder.linear(a[0]);
            case "ReLU" -> builder.relu();
            case "Tanh" -> builder.tanh();
            case "GELU" -> builder.gelu();
            case "Conv2D" -> builder.conv2d(a[0], a[1], a[2]);
            case "MaxPool2D" -> builder.maxPool2d(a[0], a[1]);
            case "GlobalAveragePool2D" -> builder.globalAveragePool2d();
            case "Flatten" -> builder.flatten(1, -1);
            case "Attention" -> builder.selfAttention(a[0]);
            case "LayerNorm" -> builder.layerNorm(a[0]);
            case "Softmax" -> builder.softmax(-1);
            default -> throw new IllegalArgumentException("Unknown layer " + parts[0] + ".");
        }
    }

    static Node diagram(Workflow.Block block, Context context, Node[] inputs) {
        return new Node(null, null, describe(model(inputs[0]), context), null);
    }

    private static List<Figure> describe(Model model, Context context) {
        var program = model.model().program();
        var figures = new ArrayList<Figure>();
        var structure = model.structure() == null ? program.structure().orElse(null) : model.structure();
        if (structure != null && program.tensorInference().isPresent() && structure.layer().kind().equals("Sequential")
                && !structure.children().isEmpty() && structure.children().getFirst().layer().kind().equals("Gusty")) {
            var revision = ModelRevision.open(model.model());
            if (revision.importDiagnostic().isEmpty()) structure = revision.definition();
        }
        if (structure != null) figures.add(new Network(structure));
        var inputNames = program.inputNames();
        var outputNames = program.outputNames();
        try (var session = context.execution().load(model.model()).polymorphic().compileInference()) {
            var rows = new ArrayList<List<String>>();
            for (int i = 0; i < inputNames.size(); i++) rows.add(List.of("Input", inputNames.get(i), session.inputTypes().get(i).toString()));
            for (int i = 0; i < outputNames.size(); i++) rows.add(List.of("Output", outputNames.get(i), session.outputTypes().get(i).toString()));
            figures.add(new ValuesTable("Model signature", List.of("Direction", "Name", "Type and shape"), rows));
        }
        if (structure == null && program.tensorInference().isPresent()) {
            var stored = program.inference();
            var graph = stored.graph().graph();
            if (graph.nodes().size() <= 120 && graph.inputs().size() <= 120) {
                figures.addFirst(new Network(importedStructure(model.model())));
            } else {
                var operations = graph.nodes().stream().limit(120)
                        .map(node -> List.of(node.operation().getClass().getSimpleName(), node.inputs().toString(), node.outputs().toString())).toList();
                figures.add(new ValuesTable("Inference graph operations · first 120", List.of("Operation", "Inputs", "Outputs"), operations));
            }
        }
        if (model.checkpoint() != null && !model.checkpoint().metrics().lossHistory().isEmpty())
            figures.add(WorkflowLearning.lossHistory(model.checkpoint(), 0));
        var trainingSettings = WorkflowLearning.savedSettings(model);
        if (trainingSettings != null) figures.add(trainingSettings);
        return figures;
    }

    private static ModelStructure importedStructure(ModelArtifact artifact) {
        var stored = artifact.program().inference();
        var graph = stored.graph().graph();
        var references = new HashMap<ValueId, String>();
        var inputs = new ArrayList<TensorDescriptor>();
        var children = new ArrayList<ModelStructure>();
        var state = new java.util.BitSet();
        stored.bindings().forEach(binding -> state.set(binding.inputIndex()));
        for (int i = 0; i < graph.inputs().size(); i++) {
            var value = graph.inputs().get(i);
            var descriptor = graph.value(value).descriptor();
            if (state.get(i)) {
                var name = "state " + (i + 1);
                children.add(new ModelStructure(new LayerInfo(name, "Bound parameter", List.of(), List.of(descriptor), List.of()),
                        List.of(), Map.of()));
                references.put(value, "out:0:" + name);
            } else {
                references.put(value, "in:" + inputs.size());
                inputs.add(descriptor);
            }
        }
        int index = 0;
        for (var node : graph.nodes()) {
            var name = node.operation().getClass().getSimpleName() + " " + ++index;
            var attributes = new HashMap<String, String>();
            for (int i = 0; i < node.inputs().size(); i++) attributes.put("input/" + i, references.get(node.inputs().get(i)));
            for (int i = 0; i < node.outputs().size(); i++) references.put(node.outputs().get(i), "out:" + i + ":" + name);
            var info = new LayerInfo(name, "Graph operation",
                    node.inputs().stream().map(value -> graph.value(value).descriptor()).toList(),
                    node.outputs().stream().map(value -> graph.value(value).descriptor()).toList(), List.of());
            children.add(new ModelStructure(info, List.of(), attributes));
        }
        var values = stored.graph().forwardOutputs().subList(0, stored.forwardOutputCount());
        var attributes = new HashMap<String, String>();
        for (int i = 0; i < values.size(); i++) attributes.put("output/" + i, references.get(values.get(i)));
        var outputs = values.stream().map(value -> graph.value(value).descriptor()).toList();
        return new ModelStructure(new LayerInfo("Inference graph", "Wired", inputs, outputs, List.of()), children, attributes);
    }

    static Node infer(Workflow.Block block, Context context, Node[] inputs) throws IOException {
        var artifact = model(inputs[0]).model();
        var program = artifact.program();
        var names = program.inputNames();
        if (names.size() > 3) throw new IllegalArgumentException("Inference supports up to three tensor inputs.");
        var values = new HostValue[names.size()];
        var descriptors = program.tensorInference().map(WorkflowModels::dataDescriptors).orElseGet(List::of);
        var encoding = WorkflowEncoding.saved(artifact);
        for (int i = 1; i < inputs.length; i++) {
            if (inputs[i] == null) continue;
            int index = index(names, block.parameters().get("input" + i), i - 1);
            if (values[index] != null) throw new IllegalArgumentException("Connect each named input once.");
            var supplied = (TensorValue) inputs[i].value();
            if (encoding == null && !supplied.words().isEmpty())
                throw new IllegalArgumentException("This model has no saved word dictionary. Train it again before predicting text.");
            values[index] = encoding == null ? supplied.tensor() : encoding.align(supplied.tensor(), supplied.words());
            if (!descriptors.isEmpty()) WorkflowRun.validateTensor(i, descriptors.get(index), values[index].descriptor(), program.dimensions());
        }
        if (Arrays.asList(values).contains(null))
            throw new IllegalArgumentException("Connect all model inputs: " + String.join(", ", names));
        int maxSamples = WorkflowBasic.integer(block, "maxSamples");
        if (maxSamples > 0) {
            try (var signature = context.execution().load(artifact).polymorphic().compileInference()) {
                limitBatch(signature, values, maxSamples);
            }
        }
        var batch = List.of(values);
        var compiler = WorkflowCompiler.inference(block, context, artifact, batch);
        long started = System.nanoTime();
        try (var selected = compiler.open(TraceContext.disabled());
             var session = (selected == null ? context.execution() : Execution.on(selected)).load(artifact).polymorphic().compileInference()) {
            long predictionStarted = System.nanoTime();
            var results = session.run(batch);
            long finished = System.nanoTime();
            var outputNames = program.outputNames();
            var outlets = new HashMap<String, WorkflowValue>();
            if (values.length > 0) outlets.put("usedInputs", new TensorValue(values[0], encoding == null ? List.of() : encoding.words()));
            var figures = new ArrayList<Figure>();
            var rows = IntStream.range(0, results.size()).mapToObj(i -> List.of(outputNames.get(i), results.get(i).descriptor().toString())).toList();
            figures.add(new ValuesTable("Inference outputs", List.of("Name", "Type and shape"), rows));
            for (int i = 1; i <= 3; i++) {
                String name = block.parameters().get("output" + i);
                if (name.isBlank() && i > results.size()) continue;
                int index = index(outputNames, name, i - 1);
                var result = WorkflowData.tensor(results.get(index), outputNames.get(index));
                outlets.put(i == 1 ? "prediction" : "prediction" + i, result.value());
                figures.addAll(result.figures());
            }
            var runtime = selected == null ? context.execution().runtime() : selected;
            figures.add(new ValuesTable("Inference timing", List.of("Metric", "Value"), List.of(
                    List.of("Measured on", compiler.runtimeLabel(runtime)),
                    List.of("Prediction call (ms)", WorkflowLearning.milliseconds(finished - predictionStarted)),
                    List.of("Setup + prediction (ms)", WorkflowLearning.milliseconds(finished - started)))));
            var training = WorkflowLearning.trainingTiming(artifact);
            if (training != null) figures.add(training);
            figures.addAll(compiler.reports(runtime));
            return new Node(outlets.get("prediction"), null, figures, null, outlets);
        }
    }

    static List<TensorDescriptor> dataDescriptors(StatefulGraph stored) {
        var logical = stored.graph().graph();
        var state = new java.util.BitSet();
        stored.bindings().forEach(binding -> state.set(binding.inputIndex()));
        var descriptors = new ArrayList<TensorDescriptor>();
        for (int i = 0; i < logical.inputs().size(); i++) {
            if (!state.get(i)) descriptors.add(logical.value(logical.inputs().get(i)).descriptor());
        }
        return descriptors;
    }

    private static void limitBatch(InferenceSession session, HostValue[] values, int limit) {
        if (values.length == 0) return;
        var shape = values[0].descriptor().shape();
        if (shape.rank() == 0) return;
        long available = shape.dimension(0).staticSize().orElseThrow();
        if (limit >= available) return;
        var expected = session.inputDescriptors();
        var leading = expected.getFirst().shape();
        if (!leading.isRanked() || leading.rank() == 0 || leading.dimension(0).staticSize().isPresent()
                || session.program().dimensions().containsKey(leading.dimension(0)))
            throw new IllegalArgumentException("The model needs a variable leading batch dimension to limit the number of samples.");

        var batch = leading.dimension(0);
        for (int i = 0; i < values.length; i++) {
            var axes = expected.get(i).shape();
            if (!axes.isRanked() || axes.rank() == 0 || !axes.dimension(0).equals(batch)) continue;
            var input = values[i];
            var dimensions = input.descriptor().shape().dimensions().toArray(Dimension[]::new);
            if (dimensions.length == 0 || dimensions[0].staticSize().orElseThrow() != available)
                throw new IllegalArgumentException("Inputs sharing the batch dimension must have the same number of samples.");
            dimensions[0] = new StaticDimension(limit);
            var data = input.data();
            values[i] = HostValue.copyOf(input.descriptor().withShape(Shape.ofDimensions(dimensions)),
                    data.asSlice(0, data.byteSize() / available * limit));
        }
    }

    private static int index(List<String> names, String name, int fallback) {
        int position = name.isBlank() ? fallback : names.indexOf(name.strip());
        if (position < 0 || position >= names.size()) throw new IllegalArgumentException("Unknown model port " + (name.isBlank() ? fallback + 1 : name) + ".");
        return position;
    }

    static ModelArtifact named(ModelArtifact artifact) {
        return new ModelArtifact(artifact.program().withPortNames(List.of("features"), List.of("prediction")),
                artifact.state(), artifact.storedValues());
    }

    static RunCheckpoint checkpoint(WorkflowValue value) {
        if (value instanceof WorkflowValue.Checkpoint checkpoint) return checkpoint.run();
        return value instanceof Model model ? model.checkpoint() : null;
    }

    static Model model(Node node) {
        if (node.value() instanceof Template) throw new IllegalArgumentException("Connect this template to Train to bind its input dimensions.");
        return (Model) node.value();
    }
    static HostValue tensor(Node node) { return ((TensorValue) node.value()).tensor(); }
}
