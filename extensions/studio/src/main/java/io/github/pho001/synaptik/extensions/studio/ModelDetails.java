package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.IntFunction;
import static io.github.pho001.synaptik.extensions.studio.InspectorContent.*;

/** Netron-style sections built from stored metadata, never from tensor readback or inferred bindings. */
final class ModelDetails {
    private ModelDetails() {}

    static InspectorContent signature(ArtifactInspection document) {
        var program = document.model().program();
        if (program.structuredInference().isPresent()) {
            var root = program.structuredInference().orElseThrow().root();
            var inputs = new ArrayList<Item>();
            var outputs = new ArrayList<Item>();
            for (int i = 0; i < root.inputs().size(); i++)
                inputs.add(new Field(program.inputNames().get(i), ArtifactInspection.valueType(root.inputs().get(i).type())));
            for (int i = 0; i < root.outputs().size(); i++)
                outputs.add(new Field(program.outputNames().get(i), ArtifactInspection.valueType(root.outputs().get(i).type())));
            if (inputs.isEmpty()) inputs.add(new Note("No public inputs."));
            return new Builder().section("Inference inputs", inputs).section("Inference outputs", outputs)
                    .section("Bound state", List.of(new Field("Tensors", Integer.toString(program.schema().entries().size())))).build();
        }
        var stored = program.inference();
        var graph = stored.graph().graph();
        var inputNames = program.inputNames();
        var outputNames = program.outputNames();
        var inputs = new ArrayList<Item>();
        for (var descriptor : ArtifactInspection.publicInputs(stored))
            inputs.add(new Tensor(inputNames.get(inputs.size()), tensor(descriptor), ""));
        var outputs = new ArrayList<Item>();
        for (int i = 0; i < stored.forwardOutputCount(); i++)
            outputs.add(new Tensor(outputNames.get(i), tensor(graph.value(stored.graph().forwardOutputs().get(i)).descriptor()), ""));
        if (inputs.isEmpty()) inputs.add(new Note("No public inputs."));
        if (outputs.isEmpty()) outputs.add(new Note("No public outputs."));
        return new Builder().section("Inference inputs", inputs).section("Inference outputs", outputs)
                .section("Bound state", List.of(new Field("Tensors", Integer.toString(stored.bindings().size())),
                        new Note("Bound state, state updates and gradients are separate from public inference ports. See Parameters for saved tensors."))).build();
    }

    static InspectorContent summary(ArtifactInspection document) {
        var model = document.model();
        var builder = new Builder().section("Artifact", List.of(new Field("File", document.title()),
                new Field("Kind", StudioArtifact.of(document).label()),
                new Field("Training", model.program().statefulTraining().isPresent() ? "Captured stateful algorithms"
                        : model.program().training().isPresent() ? "Available" : "Inference only"),
                new Field("NN hierarchy", StudioArtifact.hierarchy(model).isPresent() ? "Stored" : "Unavailable")));
        builder.section("Programs", List.of(new Table(List.of("Graph", "Inputs", "Operations", "Outputs"), document.roots().stream()
                .map(region -> List.of(region.path(), Integer.toString(region.graph().inputs().size()),
                        Integer.toString(region.graph().nodes().size()), Integer.toString(region.graph().outputs().size()))).toList())));
        model.program().statefulTraining().ifPresent(training -> {
            var algorithms = new ArrayList<List<String>>();
            for (int i = 0; i < training.algorithms().size(); i++) {
                var algorithm = training.algorithms().get(i);
                algorithms.add(List.of(Integer.toString(i), algorithm.name(), algorithm.initialization().isPresent() ? "Yes" : "No",
                        algorithm.update().isPresent() ? "Yes" : "No"));
            }
            builder.section("Captured training", List.of(new Table(List.of("Index", "Algorithm", "Initialization", "Update"), algorithms),
                    new Note("Run these graphs through the Java statefulTraining API. This is not an editable training definition.")));
            for (int i = 0; i < training.algorithms().size(); i++) {
                var algorithm = training.algorithms().get(i);
                var details = new ArrayList<String>();
                algorithm.initialization().ifPresent(phase -> ArtifactInspection.describeValuePhase(details, "Initialization", phase));
                algorithm.update().ifPresent(phase -> ArtifactInspection.describeValuePhase(details, "Update", phase));
                if (!details.isEmpty()) builder.section("Structured training / algorithm " + i,
                        details.stream().<Item>map(Note::new).toList());
            }
        });
        model.program().structuredInference().ifPresent(graph -> builder.section("Structured inference",
                List.of(new Field("Root operations", Integer.toString(graph.root().steps().size())),
                        new Note("Use the Java runValues API for sequence and optional ports."))));
        var states = model.state().schema().entries();
        builder.section("State", List.of(new Field("Tensors", Integer.toString(states.size())),
                new Field("Logical size", bytes(states.stream().mapToLong(StateEntry::byteSize).sum())),
                new Table(List.of("Role", "Tensors", "Size"), java.util.Arrays.stream(StateRole.values()).map(role -> {
                    var entries = states.stream().filter(entry -> entry.role() == role).toList();
                    return List.of(role.name().toLowerCase(Locale.ROOT), Integer.toString(entries.size()), bytes(entries.stream().mapToLong(StateEntry::byteSize).sum()));
                }).toList())));
        if (!model.storedValues().isEmpty()) builder.section("Stored host values", List.of(new Table(List.of("Name", "Type"),
                model.storedValues().entrySet().stream().sorted(Map.Entry.comparingByKey())
                        .map(entry -> List.of(entry.getKey(), ArtifactInspection.valueType(entry.getValue().type()))).toList())));
        model.program().training().ifPresent(training -> {
            var optimizer = new ArrayList<Item>();
            optimizer.add(new Field("Type", training.optimizer().getClass().getSimpleName()));
            attributes(optimizer, "", training.optimizer());
            builder.section("Optimizer", optimizer);
            var policies = new ArrayList<Item>();
            attributes(policies, "Learning rate", training.learningRate());
            attributes(policies, "Loss scaling", training.lossScaling());
            attributes(policies, "Metrics", training.metrics());
            attributes(policies, "Parameter groups", training.parameterGroups());
            builder.section("Training policies", policies);
        });
        if (!model.program().dimensions().isEmpty()) builder.section("Shape bindings", attributes(model.program().dimensions().entrySet().stream()
                .collect(java.util.stream.Collectors.toMap(entry -> entry.getKey().toString(), entry -> entry.getValue().toString()))));
        if (document.run() != null) {
            var run = document.run();
            var progress = new ArrayList<Item>(); attributes(progress, "", run.progress());
            builder.section("Saved progress", progress);
            var options = new ArrayList<Item>(); attributes(options, "", run.options());
            builder.section("Saved run options", options);
            builder.section("Saved launch configuration", run.configuration().isEmpty()
                    ? List.of(new Note("Unavailable. Choose source paths when resuming.")) : attributes(run.configuration()));
            builder.section("Training source cursor", recordFields(run.source()));
            run.validationSource().ifPresent(source -> builder.section("Validation source cursor", recordFields(source)));
        }
        return builder.build();
    }

    private static List<Item> recordFields(Object record) {
        var items = new ArrayList<Item>(); attributes(items, "", record); return items;
    }

    static InspectorContent block(ModelStructure block, List<StateEntry> states) {
        var layer = block.layer();
        var properties = new ArrayList<Item>(List.of(new Field("Type", layer.kind()), new Field("Name", layer.name())));
        RecurrentInfo.of(block).ifPresent(info -> properties.addAll(info.fields()));
        if (LayerDiagrams.supports(block)) properties.add(new Field("Internal operations", "g to open"));
        if (!block.children().isEmpty()) properties.add(new Field("Children", Integer.toString(block.children().size())));
        var builder = new Builder().section("Node properties", properties)
                .section("Attributes", attributes(block.attributes()))
                .section("Inputs (" + layer.inputs().size() + ")", descriptors(layer.inputs(),
                        i -> inputName(block, i, indexed("input", i, layer.inputs().size()))))
                .section("Outputs (" + layer.outputs().size() + ")", descriptors(layer.outputs(),
                        i -> outputName(block, i, indexed("output", i, layer.outputs().size()))));
        var direct = new java.util.HashSet<>(layer.stateNames());
        addState(builder, states.stream().filter(entry -> direct.contains(entry.name())).toList(), "Weights", "State");
        var descendants = states.stream().filter(entry -> !direct.contains(entry.name())).toList();
        if (!descendants.isEmpty()) {
            long parameters = descendants.stream().filter(entry -> entry.role() == StateRole.PARAMETER).count();
            builder.section("Child state", List.of(new Field("Tensors", Integer.toString(descendants.size())),
                    new Field("Weight tensors", Long.toString(parameters)), new Field("Size", bytes(descendants.stream().mapToLong(StateEntry::byteSize).sum())),
                    new Note("Select a child layer to inspect its weights.")));
        }
        return builder.build();
    }

    static InspectorContent state(StateEntry entry) {
        return new Builder().section("Tensor properties", List.of(new Field("Name", entry.name()),
                        new Field("Role", entry.role().name().toLowerCase(Locale.ROOT)), new Field("Type", tensor(entry.descriptor())),
                        new Field("Elements", Long.toString(entry.descriptor().shape().elementCount())), new Field("Size", bytes(entry.byteSize()))))
                .section("Values", List.of(new Note("Enter opens bounded tensor values."))).build();
    }

    static InspectorContent operation(ArtifactInspection document, ArtifactInspection.Region region, int index) {
        var node = region.graph().nodes().get(index);
        String type = node.operation() instanceof GraphOperation.Primitive primitive
                ? primitive.operation().getClass().getSimpleName() : node.operation().getClass().getSimpleName();
        var properties = new ArrayList<Item>(List.of(new Field("Type", type),
                new Field("Node", Integer.toString(node.id().value())), new Field("Region", region.path())));
        RecurrentInfo.of(region, index).ifPresent(info -> properties.addAll(info.fields()));
        if (LayerDiagrams.supports(region, index)) properties.add(new Field("Internal operations", "g to open"));
        var builder = new Builder().section("Node properties", properties);
        var attributes = new ArrayList<Item>();
        attributes(attributes, "", node.operation() instanceof GraphOperation.Primitive primitive ? primitive.operation() : node.operation());
        var children = new ArrayList<Item>();
        String prefix = region.path() + "/node/" + node.id().value() + "/";
        for (var child : document.children(region)) if (child.path().startsWith(prefix))
            children.add(new Field(child.path().substring(prefix.length()), child.path()));
        var bindings = document.diagramPorts(region);
        builder.section("Attributes", attributes).section("Subgraphs", children)
                .section("Inputs (" + node.inputs().size() + ")", ports(region, node.inputs(), bindings, false))
                .section("Outputs (" + node.outputs().size() + ")", ports(region, node.outputs(), bindings, true));
        return builder.build();
    }

    static InspectorContent region(ArtifactInspection document, ArtifactInspection.Region region) {
        var graph = region.graph();
        var bindings = document.diagramPorts(region);
        return new Builder().section("Graph properties", List.of(new Field("Name", region.path()),
                        new Field("Operations", Integer.toString(graph.nodes().size())), new Field("Values", Integer.toString(graph.values().size()))))
                .section("Inputs (" + graph.inputs().size() + ")", ports(region, graph.inputs(), bindings, false))
                .section("Outputs (" + graph.outputs().size() + ")", ports(region, graph.outputs(), bindings, true)).build();
    }

    static InspectorContent target(ArtifactInspection document, MermaidDiagram.Target target) {
        return switch (target) {
            case MermaidDiagram.Block value -> {
                var tree = new NnStructureTree(value.structure());
                yield block(value.structure(), tree.selectedStates(document.model().state().schema()));
            }
            case MermaidDiagram.Operation value -> operation(document, value.region(), value.nodeIndex());
            case MermaidDiagram.Computation value -> {
                var fields = new ArrayList<Item>(List.of(new Field("Type", value.kind()), new Field("Name", value.name()),
                        new Field("Equation", value.equation()), new Field("Shape", value.shape())));
                if (value.detail().filter(LayerDiagrams::supports).isPresent()) fields.add(new Field("Internal operations", "g to open"));
                var builder = new Builder().section("Logical operation", fields);
                value.detail().ifPresent(detail -> builder.section("Attributes", attributes(detail.attributes())));
                if (document != null) value.detail().ifPresent(detail -> addState(builder,
                        detail.layer().stateNames().stream().map(document.model().state().schema()::entry).toList(), "Weights", "State"));
                yield builder.section("Layer context", List.of(new Note(value.context()))).build();
            }
            case MermaidDiagram.State value -> state(document.model().state().schema().entry(value.name()));
            case MermaidDiagram.Port value -> {
                var properties = new ArrayList<Item>(List.of(new Field("Value", "%" + value.value().value()),
                        new Field("Type", tensor(value.region().graph().value(value.value()).descriptor())),
                        new Field("Role", value.role()), new Field("Region", value.region().path())));
                value.stateName().ifPresent(name -> properties.add(new Field("State", name)));
                yield new Builder().section("Tensor properties", properties).section("Values", List.of(new Note(
                        value.stateName().isPresent() ? "Press s to open bounded tensor values." : "Transient activation; values are not stored."))).build();
            }
            case MermaidDiagram.Boundary value -> new Builder().section("Boundary", List.of(new Field("Name", value.name())))
                    .section("Ports (" + value.descriptors().size() + ")", descriptors(value.descriptors(), "port")).build();
        };
    }

    static InspectorContent connections(InspectorContent content, MermaidDiagram diagram, int selected) {
        var links = new ArrayList<Item>();
        for (var edge : diagram.edges()) {
            if (edge.from() != selected && edge.to() != selected) continue;
            boolean outgoing = edge.from() == selected;
            int other = outgoing ? edge.to() : edge.from();
            links.add(new Tensor((outgoing ? "→ N" : "← N") + other + ": " + connectionName(diagram.nodes().get(other).target()),
                    edge.dotted() ? "Reference / containment" : edge.label(), MermaidCard.edgeLabel(diagram, edge)));
        }
        var sections = new ArrayList<>(content.sections());
        if (!links.isEmpty()) sections.add(new Section("Connections (" + links.size() + ")", links));
        return new InspectorContent(sections);
    }

    private static String connectionName(MermaidDiagram.Target target) {
        return switch (target) {
            case MermaidDiagram.Block value -> value.structure().layer().kind() + " · " + value.structure().layer().name();
            case MermaidDiagram.State value -> value.name();
            case MermaidDiagram.Port value -> "%" + value.value().value() + " · " + value.stateName().orElse(value.role());
            case MermaidDiagram.Boundary value -> value.name();
            case MermaidDiagram.Operation value -> {
                var op = value.region().graph().nodes().get(value.nodeIndex()).operation();
                yield op instanceof GraphOperation.Primitive primitive ? primitive.operation().getClass().getSimpleName() : op.getClass().getSimpleName();
            }
            case MermaidDiagram.Computation value -> value.kind() + " · " + value.name();
        };
    }

    static String inputLabel(String kind, int port) {
        if (kind.equals("Subtract")) return port == 0 ? "Left" : "Right";
        if (kind.equals("Divide")) return port == 0 ? "Numerator" : "Denominator";
        if (kind.startsWith("gather")) return port == 0 ? "Data" : "Indices";
        if (kind.equals("RNNScan") || kind.equals("GRUScan") || kind.equals("LSTMScan")) {
            if (port == 0) return "Sequence";
            if (port == 1) return "Lengths";
        }
        if (kind.equals("RNNCell") || kind.equals("GRUCell") || kind.equals("LSTMCell"))
            return switch (port) { case 0 -> "Activation"; case 1 -> "Hidden state"; default -> "Cell state"; };
        return "Input " + port;
    }

    static String inputName(ModelStructure block, int port, String fallback) {
        return block.attributes().containsKey("outputRole") || block.attributes().containsKey("blockBoundary")
                ? AuthoredPorts.inputRole(block, port) : fallback;
    }

    static String outputName(ModelStructure block, int port, String fallback) {
        if (block.anchor().isEmpty() && block.attributes().containsKey("blockBoundary") && port < block.children().size())
            return block.children().get(port).attributes().getOrDefault("outputRole", fallback);
        return port == 0 ? block.attributes().getOrDefault("outputRole", fallback) : fallback;
    }

    private static String indexed(String name, int port, int count) {
        return count > 1 ? name + "[" + port + "]" : name;
    }

    private static List<Item> descriptors(List<TensorDescriptor> values, String name) {
        return descriptors(values, i -> indexed(name, i, values.size()));
    }

    private static List<Item> descriptors(List<TensorDescriptor> values, IntFunction<String> name) {
        var items = new ArrayList<Item>();
        for (int i = 0; i < values.size(); i++) items.add(new Tensor(name.apply(i), tensor(values.get(i)), ""));
        if (items.isEmpty()) items.add(new Note("None"));
        return items;
    }

    private static List<Item> ports(ArtifactInspection.Region region, List<ValueId> values, ArtifactInspection.DiagramPorts bindings, boolean output) {
        var items = new ArrayList<Item>();
        for (int i = 0; i < values.size(); i++) {
            var value = values.get(i);
            String name = bindings.stateInputs().getOrDefault(value, (output ? "output" : "input") + "[" + i + "]");
            items.add(new Tensor(name, tensor(region.graph().value(value).descriptor()), "%" + value.value()
                    + (bindings.roles().containsKey(value) ? " · " + bindings.roles().get(value) : "")));
        }
        if (items.isEmpty()) items.add(new Note("None"));
        return items;
    }

    private static void addState(Builder builder, List<StateEntry> states, String parameters, String other) {
        for (boolean weights : List.of(true, false)) {
            var items = new ArrayList<Item>();
            for (var state : states) if ((state.role() == StateRole.PARAMETER) == weights)
                items.add(new Tensor(state.name(), tensor(state.descriptor()), bytes(state.byteSize())
                        + (weights ? "" : " · " + state.role().name().toLowerCase(Locale.ROOT))));
            builder.section((weights ? parameters : other) + " (" + items.size() + ")", items);
        }
    }

    static String tensor(TensorDescriptor descriptor) {
        return descriptor.dataType().name().toLowerCase(Locale.ROOT)
                + descriptor.shape().toString().substring("Shape".length()).replace(", ", ",");
    }

    static String bytes(long size) {
        if (size < 1024) return size + " B";
        String[] units = {"KiB", "MiB", "GiB", "TiB"};
        double value = size;
        int unit = -1;
        do { value /= 1024; unit++; } while (value >= 1024 && unit < units.length - 1);
        return String.format(Locale.ROOT, "%.1f %s", value, units[unit]);
    }

    /** Only detached attribute records are traversed; graph bodies are presented as separate subgraphs. */
    private static void attributes(List<Item> items, String name, Object value) {
        if (value instanceof Graph || value instanceof GraphRegion) return;
        if (value instanceof java.util.Optional<?> optional) {
            if (optional.isPresent()) attributes(items, name, optional.orElseThrow());
            else items.add(new Field(name, "absent"));
        } else if (value instanceof java.util.OptionalInt optional) {
            items.add(new Field(name, optional.isPresent() ? Integer.toString(optional.getAsInt()) : "absent"));
        } else if (value instanceof java.util.OptionalLong optional) {
            items.add(new Field(name, optional.isPresent() ? Long.toString(optional.getAsLong()) : "absent"));
        } else if (value instanceof java.util.OptionalDouble optional) {
            items.add(new Field(name, optional.isPresent() ? Double.toString(optional.getAsDouble()) : "absent"));
        } else if (value instanceof TensorDescriptor descriptor) items.add(new Field(name, tensor(descriptor)));
        else if (value instanceof ScalarValue scalar) {
            String number = switch (scalar.dataType()) {
                case INT64 -> Long.toString(scalar.int64Value()); case INT32 -> Integer.toString(scalar.int32Value());
                case BOOL -> Boolean.toString(scalar.booleanValue()); case FLOAT64 -> Double.toString(scalar.float64Value());
                case FLOAT32 -> Float.toString(scalar.float32Value()); default -> scalar.toString();
            };
            items.add(new Field(name, number));
        } else if (value instanceof Shape shape) items.add(new Field(name, shape.toString().substring("Shape".length())));
        else if (value instanceof Dimension || value instanceof List<?> || value instanceof Map<?, ?>
                || value instanceof String || value instanceof Number || value instanceof Boolean || value instanceof Enum<?>)
            items.add(new Field(name, value.toString()));
        else if (value != null && value.getClass().isRecord()) {
            for (var component : value.getClass().getRecordComponents()) try {
                String key = name.isEmpty() ? component.getName() : name + "." + component.getName();
                attributes(items, key, component.getAccessor().invoke(value));
            } catch (ReflectiveOperationException failure) {
                throw new IllegalStateException("Cannot inspect stored attribute " + component.getName(), failure);
            }
        } else if (value != null) items.add(new Field(name, value.toString()));
    }

    /** Expand serialized record fields without splitting nested lists, records or quoted strings. */
    static List<Item> attributes(Map<String, String> values) {
        var fields = new LinkedHashMap<String, String>();
        String configuration = values.get("configuration");
        if (configuration != null) {
            var parsed = recordFields(configuration);
            if (parsed == null) fields.put("configuration", configuration);
            else fields.putAll(parsed);
        }
        values.entrySet().stream().filter(entry -> !entry.getKey().equals("configuration"))
                .sorted(Map.Entry.comparingByKey()).forEach(entry -> fields.put(entry.getKey(), entry.getValue()));
        var result = new ArrayList<Item>();
        fields.forEach((name, value) -> result.add(new Field(name, value)));
        return result;
    }

    private static Map<String, String> recordFields(String text) {
        int start = text.indexOf('[');
        if (start <= 0 || !text.endsWith("]") || !text.substring(0, start).matches("[\\w.$]+")) return null;
        String body = text.substring(start + 1, text.length() - 1);
        var fields = new LinkedHashMap<String, String>();
        if (body.isEmpty()) return fields;
        int depth = 0, begin = 0;
        char quote = 0;
        boolean escaped = false;
        for (int i = 0; i <= body.length(); i++) {
            char character = i == body.length() ? ',' : body.charAt(i);
            if (escaped) { escaped = false; continue; }
            if (quote != 0) {
                if (character == '\\') escaped = true;
                else if (character == quote) quote = 0;
                continue;
            }
            if (character == '"' || character == '\'') quote = character;
            else if (character == '[' || character == '(' || character == '{') depth++;
            else if (character == ']' || character == ')' || character == '}') depth--;
            else if (character == ',' && depth == 0) {
                String part = body.substring(begin, i).trim();
                int equal = part.indexOf('=');
                if (equal < 1 || !part.substring(0, equal).matches("\\w+")) return null;
                fields.put(part.substring(0, equal), part.substring(equal + 1).trim());
                begin = i + 1;
            }
            if (depth < 0) return null;
        }
        return depth == 0 && quote == 0 ? fields : null;
    }
}
