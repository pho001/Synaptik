package io.github.pho001.synaptik.extensions.workbench.workflow;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.extensions.workbench.model.ModelFile;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.AuthoredNetwork;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.FileOutput;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Network;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.ValuesTable;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Context;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowRun.Node;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.Model;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowValue.TensorValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.trace.TraceContext;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.stream.IntStream;

final class WorkflowModels {
    private WorkflowModels() {}

    static final String BOUND_INPUT = "boundInputDimensions";
    static final String ONNX_BATCH_SHAPE = "onnxBatchShape";
    static final String REPAIR_ONNX_BATCH = "Keep batch dynamic";
    private static final String ONNX_BATCH_WARNING = "Warning · ONNX annotations constrain the batch";
    private static final String ONNX_BATCH_REPAIRED = "ONNX batch annotations repaired";
    private static final DynamicDimension BATCH = new DynamicDimension("batch");

    record Template(TensorDescriptor input, List<String> layers, int seed) implements WorkflowValue {
        @Override public Workflow.Type type() { return Workflow.Type.MODEL; }
    }

    static final List<String> LAYERS = List.of("Dense 8", "ReLU", "Tanh", "GELU", "Conv2D 8 3 3",
            "MaxPool2D 2 2", "GlobalAveragePool2D", "Flatten", "Attention 2", "LayerNorm 8", "Softmax");

    static Node load(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var path = context.source(block);
        if (ModelFile.isOnnx(path)) {
            boolean repair = repairsOnnxBatch(block);
            var imported = Onnx.readWithBatchDiagnostics(path, repair);
            var model = new Model(imported.model());
            var figures = new ArrayList<Figure>(describe(model));
            var batch = onnxBatchReport(imported, repair);
            if (batch != null) figures.addFirst(batch);
            return new Node(model, null, figures, null);
        }
        var model = read(path);
        return new Node(model, null, describe(model), null);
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
        var file = ModelFile.read(path, repair);
        return new Model(file.model(), null, null, file.checkpoint(), file.origin());
    }

    static Node save(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var model = model(inputs.get(0));
        boolean onnx = block.parameters().get("format").equals("ONNX inference");
        var file = onnx ? new FileOutput("Save ONNX…", "model.onnx", path -> Onnx.write(path, model.model().inferenceOnly()))
                : new FileOutput("Save Synaptik model…", "model.synmodel", path -> {
                    var origin = model.origin();
                    var artifact = ModelFile.forSaveAs(model.model(), model.checkpoint(), origin, path);
                    if (origin == null) Artifacts.save(path, artifact);
                    else ModelFile.publish(origin.path(), origin.version(), path, artifact);
                });
        return new Node(null, null, List.of(file), null);
    }

    static Node build(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        var shape = block.parameters().get("shape").strip();
        if (shape.startsWith("[") && shape.endsWith("]")) shape = shape.substring(1, shape.length() - 1).strip();
        var axes = shape.split("[ ,]+");
        boolean deferred = axes.length >= 2 && Arrays.stream(axes).anyMatch(axis -> !axis.equals(BATCH.symbol()) && axisName(axis));
        Dimension[] dimensions;
        if (inputs.get(0) != null && !deferred) {
            var extents = tensor(inputs.get(0)).descriptor().shape();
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
        var model = materialize(template, template.input(), "");
        return new Node(model, null, describe(model), null);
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
        return materialize(template, input.withShape(Shape.ofDimensions(axes)), label);
    }

    private static Model materialize(Template template, TensorDescriptor input, String binding) {
        var builder = io.github.pho001.synaptik.nn.model.Model.builder().seed(template.seed()).input(input);
        for (var layer : template.layers()) applyLayer(builder, layer);
        var definition = builder.build();
        var artifact = named(ModelPreparation.inference(definition, definition.initialState()));
        if (!binding.isBlank()) artifact = ModelFile.withInputBinding(artifact, binding);
        return new Model(artifact, definition, definition.structure());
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

    static Node diagram(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) {
        return new Node(null, null, describe(model(inputs.get(0))), null);
    }

    private static List<Figure> describe(Model model) {
        var program = model.model().program();
        var figures = new ArrayList<Figure>();
        var source = program.source();
        var structure = model.structure();
        if (source.isPresent()) figures.add(new AuthoredNetwork(source.orElseThrow()));
        else if (structure != null) figures.add(new Network(structure));
        var inputNames = program.inputNames();
        var outputNames = program.outputNames();
        var inputTypes = program.inputTypes();
        var outputTypes = program.outputTypes();
        var overrides = program.overrideInputTypes();
        var rows = new ArrayList<List<String>>(inputTypes.size() + overrides.size() + outputTypes.size());
        for (int i = 0; i < inputNames.size(); i++) rows.add(List.of("Input", inputNames.get(i), inputTypes.get(i).toString()));
        overrides.forEach((name, type) -> rows.add(List.of("Optional input", name, type.toString())));
        for (int i = 0; i < outputNames.size(); i++) rows.add(List.of("Output", outputNames.get(i), outputTypes.get(i).toString()));
        figures.add(new ValuesTable("Model signature", List.of("Direction", "Name", "Type and shape"), rows));
        if (source.isEmpty() && structure == null && program.tensorInference().isPresent()) {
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

    static Node infer(Workflow.Block block, Context context, WorkflowRun.Inputs inputs) throws IOException {
        var artifact = model(inputs.get(0)).model();
        var program = artifact.program();
        var names = program.inputNames();
        if (names.size() > 3) throw new IllegalArgumentException("Inference supports up to three tensor inputs.");
        var values = new HostValue[names.size()];
        var connectedPorts = new int[names.size()];
        var encoding = WorkflowEncoding.saved(artifact);
        for (int i = 1; i < inputs.size(); i++) {
            if (inputs.get(i) == null) continue;
            int index = index(names, block.parameters().get("input" + i), i - 1);
            if (values[index] != null) throw new IllegalArgumentException("Connect each named input once.");
            var supplied = (TensorValue) inputs.get(i);
            if (encoding == null && !supplied.words().isEmpty())
                throw new IllegalArgumentException("This model has no saved word dictionary. Train it again before predicting text.");
            values[index] = encoding == null ? supplied.tensor() : encoding.align(supplied.tensor(), supplied.words());
            connectedPorts[index] = i;
        }
        var batch = Arrays.asList(values);
        validateInference(program, batch, connectedPorts);
        int maxSamples = WorkflowBasic.integer(block, "maxSamples");
        if (maxSamples > 0 && limitBatch(program.inputTypes(), program.dimensions(), values, maxSamples))
            validateInference(program, batch, connectedPorts);
        var compiler = WorkflowCompiler.inference(block, context, artifact, batch);
        long started = System.nanoTime();
        try (var selected = compiler.open(TraceContext.disabled());
             var session = (selected == null ? context.execution() : Execution.on(selected)).load(artifact).compileInference()) {
            long predictionStarted = System.nanoTime();
            var results = session.run(batch);
            long finished = System.nanoTime();
            var outputNames = program.outputNames();
            var outlets = new HashMap<String, WorkflowValue>();
            var previews = new HashMap<String, List<Figure>>();
            if (values.length > 0) outlets.put("usedInputs", new TensorValue(values[0], encoding == null ? List.of() : encoding.words()));
            var figures = new ArrayList<Figure>();
            var rows = IntStream.range(0, results.size()).mapToObj(i -> List.of(outputNames.get(i), results.get(i).descriptor().toString())).toList();
            figures.add(new ValuesTable("Inference outputs", List.of("Name", "Type and shape"), rows));
            for (int i = 1; i <= 3; i++) {
                String name = block.parameters().get("output" + i);
                if (name.isBlank() && i > results.size()) continue;
                int index = index(outputNames, name, i - 1);
                var result = WorkflowData.tensor(results.get(index), outputNames.get(index));
                String port = i == 1 ? "prediction" : "prediction" + i;
                outlets.put(port, result.value());
                previews.put(port, result.figures());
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
            return Node.withPreviews("prediction", outlets, figures, previews);
        }
    }

    private static void validateInference(ModelProgram program, List<HostValue> values, int[] connectedPorts) {
        try {
            Execution.validateInputs(program, Execution.Phase.INFERENCE,
                    values.stream().filter(Objects::nonNull).map(HostValue::descriptor).toList());
        } catch (Execution.InputMismatch error) {
            if (error.reason() == Execution.InputIssue.ARITY)
                throw new IllegalArgumentException("Connect all model inputs: " + String.join(", ", program.inputNames()), error);
            var index = error.inputIndex();
            if (index.isPresent() && connectedPorts[index.getAsInt()] != 0)
                throw new WorkflowRun.InputMismatch(connectedPorts[index.getAsInt()], error.getMessage());
            throw error;
        }
    }

    private static boolean limitBatch(List<ValueType> expected, Map<Dimension, Long> fixed, HostValue[] values, int limit) {
        if (values.length == 0) return false;
        var shape = values[0].descriptor().shape();
        if (shape.rank() == 0) return false;
        long available = shape.dimension(0).staticSize().orElseThrow();
        if (limit >= available) return false;
        var leading = ((ValueType.Tensor) expected.getFirst()).descriptor().shape();
        if (!leading.isRanked() || leading.rank() == 0 || leading.dimension(0).staticSize().isPresent()
                || fixed.containsKey(leading.dimension(0)))
            throw new IllegalArgumentException("The model needs a variable leading batch dimension to limit the number of samples.");

        var batch = leading.dimension(0);
        for (int i = 0; i < values.length; i++) {
            var axes = ((ValueType.Tensor) expected.get(i)).descriptor().shape();
            if (!axes.isRanked() || axes.rank() == 0 || !axes.dimension(0).equals(batch)) continue;
            var input = values[i];
            var dimensions = input.descriptor().shape().dimensions().toArray(Dimension[]::new);
            dimensions[0] = new StaticDimension(limit);
            var data = input.data();
            values[i] = HostValue.copyOf(input.descriptor().withShape(Shape.ofDimensions(dimensions)),
                    data.asSlice(0, data.byteSize() / available * limit));
        }
        return true;
    }

    private static int index(List<String> names, String name, int fallback) {
        int position = name.isBlank() ? fallback : names.indexOf(name.strip());
        if (position < 0 || position >= names.size()) throw new IllegalArgumentException("Unknown model port " + (name.isBlank() ? fallback + 1 : name) + ".");
        return position;
    }

    private static ModelArtifact named(ModelArtifact artifact) {
        return new ModelArtifact(artifact.program().withPortNames(List.of("features"), List.of("prediction")),
                artifact.state(), artifact.storedValues(), artifact.runSection());
    }

    static RunCheckpoint checkpoint(WorkflowValue value) {
        if (value instanceof WorkflowValue.Checkpoint checkpoint) return checkpoint.run();
        return value instanceof Model model ? model.checkpoint() : null;
    }

    static Model model(WorkflowValue value) {
        if (value instanceof Template) throw new IllegalArgumentException("Connect this template to Train to bind its input dimensions.");
        return (Model) value;
    }
    static HostValue tensor(WorkflowValue value) { return ((TensorValue) value).tensor(); }
}
