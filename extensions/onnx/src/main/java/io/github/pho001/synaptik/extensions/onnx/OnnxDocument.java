package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.Message;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.PriorityQueue;
import java.util.Set;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/** An ONNX source graph with validated edits to explicit numeric parameters. */
public final class OnnxDocument {
    private static final int PARAMETER_ELEMENTS = 256;
    private static final int PREVIEW_ELEMENTS = 64;
    private static final String DISCONNECTED = "__workbench_disconnected_";
    private static final Set<String> INSERTABLE_UNARY = Set.of("Identity", "Relu", "Sigmoid", "Tanh", "Softplus", "Exp", "Log");
    private static final TensorDescriptor UNKNOWN = new TensorDescriptor(DataType.FLOAT32, Shape.unranked());

    /** @param key stable parameter identifier
     * @param label display name
     * @param value comma-separated numeric values
     */
    public record Parameter(String key, String label, String value) {}

    /** @param caption extent of the displayed data
     * @param values formatted tensor values
     */
    public record InitializerPreview(String caption, String values) {}

    private record Attribute(int index) {}
    private record Operand(int port, TensorProto tensor) {}
    private record Field(Parameter parameter, Attribute attribute, Operand operand) {}

    private final Path source;
    private final ModelProto wire;
    private final boolean repairBatch;
    private final ModelArtifact model;
    private final Map<String, TensorProto> initializers;
    private final Set<String> ownedInitializers;

    private OnnxDocument(Path source, ModelProto wire, boolean repairBatch, ModelArtifact model,
                         Set<String> ownedInitializers) {
        this.source = source;
        this.wire = wire;
        this.repairBatch = repairBatch;
        this.model = model;
        this.ownedInitializers = Set.copyOf(ownedInitializers);
        initializers = new HashMap<>();
        wire.getGraph().getInitializerList().forEach(tensor -> initializers.put(tensor.getName(), tensor));
    }

    /** @param path ONNX source
     * @param repairBatch use operator-inferred batch sizes for conflicting annotations
     * @return the validated source document
     * @throws IOException if the file or model is invalid
     */
    public static OnnxDocument open(Path path, boolean repairBatch) throws IOException {
        if (!Files.isRegularFile(path)) throw new IOException("Choose a regular ONNX file: " + path);
        var source = path.toRealPath();
        try (var external = new OnnxExternalData(source.getParent())) {
            return validate(source, Onnx.parse(source, external), repairBatch, external, Set.of());
        }
    }

    /** @param path native model file used to name the editor document
     * @param artifact its admitted runnable program and saved weights
     * @return the editable ONNX source, if it was packaged with the artifact
     * @throws IOException if the packaged graph or weights differ from the runnable model
     */
    public static Optional<OnnxDocument> openEmbedded(Path path, ModelArtifact artifact) throws IOException {
        var wire = EmbeddedOnnx.read(artifact);
        if (wire.isEmpty()) return Optional.empty();
        var source = wire.orElseThrow();
        if (external(source)) throw new IOException("Embedded ONNX weights must be self-contained.");
        var document = validate(path.toAbsolutePath().normalize(), source, false, null, Set.of());
        EmbeddedOnnx.verify(artifact, document.model());
        return Optional.of(document);
    }

    private static OnnxDocument validate(Path source, ModelProto wire, boolean repairBatch, OnnxExternalData external,
                                         Set<String> ownedInitializers) throws IOException {
        var conflicts = new LinkedHashSet<Onnx.BatchShapeConflict>();
        var model = Onnx.importModel(wire, external, repairBatch ? new OnnxImport.BatchRepair(true, conflicts) : null);
        if (!conflicts.isEmpty()) {
            var normalized = wire.toBuilder();
            var graph = normalized.getGraphBuilder();
            var axes = new HashMap<String, Map<Integer, String>>();
            for (var conflict : conflicts)
                axes.computeIfAbsent(conflict.value(), unused -> new HashMap<>()).put(conflict.axis(), conflict.symbol());
            for (var values : List.of(graph.getValueInfoBuilderList(), graph.getOutputBuilderList())) {
                for (var value : values) {
                    var updated = axes.get(value.getName());
                    if (updated != null) {
                        var shape = value.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder();
                        updated.forEach((axis, symbol) -> shape.getDimBuilder(axis).setDimParam(symbol));
                    }
                }
            }
            wire = normalized.build();
        }
        return new OnnxDocument(source, wire, repairBatch, model, ownedInitializers);
    }

    /** @return the validated Synaptik inference model for the current source */
    public ModelArtifact model() {
        if (model == null) throw new IllegalStateException("Validate the ONNX draft before using it as a model.");
        return model;
    }

    /** @return whether the graph needs validation before it can be saved */
    public boolean isDraft() { return model == null; }

    /** @param other comparison document
     * @return whether both documents have the same ONNX source graph, values, and metadata
     */
    public boolean sameSource(OnnxDocument other) { return wire.equals(other.wire); }

    /** @return a validated model with the current source edits
     * @throws IOException if a port is disconnected or the graph cannot be imported
     */
    public OnnxDocument validateDraft() throws IOException {
        if (!isDraft()) return this;
        var graph = wire.getGraph();
        var values = definedValues(graph);
        var label = diagram(false);
        for (var operation : label.children()) {
            var index = operation.attributes().get("onnxNode");
            if (index == null) continue;
            var node = graph.getNode(Integer.parseInt(index));
            for (int port = 0; port < node.getInputCount(); port++) {
                String input = node.getInput(port);
                if (!input.isEmpty() && !values.contains(input))
                    throw new IOException(operation.layer().name() + " · input " + (port + 1) + " is disconnected.");
            }
        }
        for (var output : graph.getOutputList())
            if (!values.contains(output.getName())) throw new IOException("Output " + output.getName() + " is disconnected.");
        return validateUpdate(wire, ownedInitializers);
    }

    /** @return whether the graph has a standard ONNX LSTM whose data input can be inspected */
    public boolean hasLstm() { return wire.getGraph().getNodeList().stream().anyMatch(OnnxDocument::lstm); }

    /**
     * @param node zero-based source node index
     * @return numeric operator attributes and small, explicit constant operands supported for editing
     */
    public List<Parameter> parameters(int node) {
        return fields(wire.getGraph().getNode(node)).stream().map(Field::parameter).toList();
    }

    /** @param name source initializer name
     * @return all values for a small tensor or a bounded preview for a large tensor
     * @throws IOException if the initializer cannot be read
     */
    public InitializerPreview initializerPreview(String name) throws IOException {
        try (var external = new OnnxExternalData(source.getParent())) {
            var tensor = initializers.get(name);
            if (tensor != null) return densePreview(tensor, external);
            for (var sparse : wire.getGraph().getSparseInitializerList()) {
                if (!sparse.getValues().getName().equals(name)) continue;
                var layout = OnnxSparse.read(sparse);
                int count = Math.min(layout.count(), 16);
                if (count == 0) return new InitializerPreview("No stored entries", "");
                var values = layout.format().preview(sparse.getValues(), prefix(count), external);
                int width = layout.coordinates() ? layout.dimensions().length : 1;
                var indices = OnnxTensor.INT64.preview(sparse.getIndices(), prefix(count * width), external);
                var entries = new ArrayList<String>(count);
                for (int i = 0; i < count; i++) {
                    String index = String.join(", ", indices.subList(i * width, (i + 1) * width));
                    entries.add("[" + index + "]  " + values.get(i));
                }
                String caption = count == layout.count() ? "Stored entries · zero-based indices"
                        : "First " + count + " of " + layout.count() + " stored entries";
                return new InitializerPreview(caption, String.join("\n", entries));
            }
        }
        throw new IOException("No ONNX initializer named " + name);
    }

    private static InitializerPreview densePreview(TensorProto tensor, OnnxExternalData external) throws IOException {
        long total = Shape.of(tensor.getDimsList().stream().mapToLong(Long::longValue).toArray()).elementCount();
        if (total == 0) return new InitializerPreview("Empty tensor", "");
        var format = OnnxTensor.of(tensor.getDataType());
        if (tensor.getDimsCount() == 0) return new InitializerPreview("Scalar value", format.preview(tensor, prefix(1), external).getFirst());
        int[] indices;
        int columns;
        String caption = "All values";
        if (tensor.getDimsCount() == 2) {
            int height = Math.toIntExact(tensor.getDims(0));
            int width = Math.toIntExact(tensor.getDims(1));
            int rows = total > PREVIEW_ELEMENTS ? Math.min(height, 8) : height;
            columns = total > PREVIEW_ELEMENTS ? Math.min(width, 4) : width;
            indices = new int[rows * columns];
            for (int i = 0; i < indices.length; i++) indices[i] = i / columns * width + i % columns;
            if (total > PREVIEW_ELEMENTS)
                caption = "Rows 1–" + rows + " / " + height + " · columns 1–" + columns + " / " + width;
        } else {
            int count = (int) Math.min(total, PREVIEW_ELEMENTS);
            indices = prefix(count);
            columns = 8;
            if (total > PREVIEW_ELEMENTS) caption = "First " + count + " of " + total + " values";
            if (tensor.getDimsCount() > 2) caption += " · storage order";
        }
        var values = format.preview(tensor, indices, external);
        var rows = new ArrayList<String>();
        for (int start = 0; start < values.size(); start += columns)
            rows.add("[" + String.join(", ", values.subList(start, Math.min(start + columns, values.size()))) + "]");
        return new InitializerPreview(caption, String.join("\n", rows));
    }

    private static int[] prefix(int count) { return IntStream.range(0, count).toArray(); }

    /**
     * Applies the supplied edits atomically and reimports the resulting model for validation.
     * @param node zero-based source node index
     * @param values changed parameters, keyed by {@link Parameter#key()}
     * @return a validated document incorporating the edits
     * @throws IOException if validation fails
     */
    public OnnxDocument edit(int node, Map<String, String> values) throws IOException {
        var edited = wire.toBuilder();
        var graph = edited.getGraphBuilder();
        var changed = graph.getNodeBuilder(node);
        var supported = fields(wire.getGraph().getNode(node)).stream()
                .collect(Collectors.toMap(field -> field.parameter().key(), field -> field));
        var owned = new HashSet<>(ownedInitializers);
        var names = new HashSet<String>(initializers.keySet());
        graph.getInputList().forEach(input -> names.add(input.getName()));
        graph.getNodeList().forEach(item -> names.addAll(item.getOutputList()));
        try {
            for (var entry : values.entrySet()) {
                var field = supported.get(entry.getKey());
                if (field == null) throw new IllegalArgumentException("Unknown ONNX parameter " + entry.getKey());
                if (field.parameter().value().equals(entry.getValue().strip())) continue;
                if (field.attribute() != null) changeAttribute(changed.getAttributeBuilder(field.attribute().index()), entry.getValue());
                else {
                    var operand = field.operand();
                    var old = operand.tensor();
                    var updated = numericTensor(old, entry.getValue());
                    if (owned.contains(old.getName())) {
                        for (int i = 0; i < graph.getInitializerCount(); i++)
                            if (graph.getInitializer(i).getName().equals(old.getName())) graph.setInitializer(i, updated);
                    } else {
                        String name = old.getName() + "_edit";
                        for (int suffix = 2; !names.add(name); suffix++) name = old.getName() + "_edit" + suffix;
                        graph.addInitializer(updated.toBuilder().setName(name));
                        changed.setInput(operand.port(), name);
                        owned.add(name);
                    }
                }
            }
            var updated = edited.build();
            if (updated.equals(wire)) return this;
            return isDraft() ? draft(updated, owned) : validateUpdate(updated, owned);
        } catch (IllegalArgumentException | ArithmeticException error) {
            throw new IOException("Invalid ONNX parameter: " + error.getMessage(), error);
        }
    }

    /**
     * @param operator standard ONNX operator name
     * @return whether the editor can insert the operator without parameters or additional inputs
     */
    public static boolean canInsertUnary(String operator) { return INSERTABLE_UNARY.contains(operator); }

    /**
     * Inserts a shape-preserving unary operator on the first input of a source node and validates the whole graph.
     * @param node zero-based destination index, which becomes the index of the inserted operation
     * @param operator supported unary ONNX operator
     * @return a validated document incorporating the insertion
     * @throws IOException if the input cannot be rewired or the resulting model is invalid
     */
    public OnnxDocument insertUnaryBefore(int node, String operator) throws IOException {
        return insertUnaryBefore(node, 0, operator);
    }

    /**
     * Inserts a shape-preserving unary operator on one connected input of a source node.
     * @param node zero-based destination index, which becomes the index of the inserted operation
     * @param port input index in the source ONNX node, including optional and constant inputs
     * @param operator supported unary ONNX operator
     * @return the validated document incorporating the insertion
     * @throws IOException if the input cannot be rewired or the resulting model is invalid
     */
    public OnnxDocument insertUnaryBefore(int node, int port, String operator) throws IOException {
        var groups = groups(diagram(false));
        String scope = groups.stream().filter(group -> group.nodes().contains(node))
                .min(java.util.Comparator.comparingInt(group -> group.nodes().size())).map(OnnxGroups.Group::name).orElse(null);
        return insertUnaryBefore(node, port, operator, scope, groups);
    }

    /**
     * @param node destination node index
     * @param port destination input index
     * @param operator supported unary ONNX operator
     * @param scope editor group containing the wire, or null for a top-level wire
     * @return the validated document with the operation inserted in that scope
     * @throws IOException if the input cannot be rewired
     */
    public OnnxDocument insertUnaryBefore(int node, int port, String operator, String scope) throws IOException {
        return insertUnaryBefore(node, port, operator, scope, groups(diagram(false)));
    }

    private OnnxDocument insertUnaryBefore(int node, int port, String operator, String scope,
                                           List<OnnxGroups.Group> groups) throws IOException {
        if (!canInsertUnary(operator)) throw new IOException("This operator needs a definition in the Model editor.");
        var edited = wire.toBuilder();
        var graph = edited.getGraphBuilder();
        if (node < 0 || node >= graph.getNodeCount()) throw new IOException("Select an ONNX operation.");
        var target = graph.getNodeBuilder(node);
        if (port < 0 || port >= target.getInputCount())
            throw new IOException("Select an operation with a connected data input.");
        String input = target.getInput(port);
        if (input.isEmpty() || initializers.containsKey(input) || graph.getSparseInitializerList().stream()
                .anyMatch(tensor -> tensor.getValues().getName().equals(input)))
            throw new IOException("Select an operation with a connected data input.");
        var used = new HashSet<String>(initializers.keySet());
        for (var item : graph.getNodeList()) {
            used.add(item.getName());
            used.addAll(item.getInputList());
            used.addAll(item.getOutputList());
        }
        for (var item : graph.getSparseInitializerList()) used.add(item.getValues().getName());
        for (var values : List.of(graph.getInputList(), graph.getOutputList(), graph.getValueInfoList()))
            for (var value : values) used.add(value.getName());
        String name = "inserted_" + operator;
        for (int suffix = 2; used.contains(name) || used.contains(name + "_output"); suffix++)
            name = "inserted_" + operator + "_" + suffix;
        String output = name + "_output";
        java.util.stream.Stream.concat(graph.getInputList().stream(), graph.getValueInfoList().stream())
                .filter(value -> value.getName().equals(input)).findFirst()
                .ifPresent(value -> graph.addValueInfo(value.toBuilder().setName(output)));
        target.setInput(port, output);
        graph.addNode(node, NodeProto.newBuilder().setName(name).setOpType(operator).addInput(input).addOutput(output).build());
        int scopeIndex = groupIndex(groups, scope);
        if (scope != null && scopeIndex < 0) throw new IOException("The group no longer exists.");
        var memberNodes = scopeIndex < 0 ? Set.<Integer>of() : groups.get(scopeIndex).nodes();
        if (!groups.isEmpty() || OnnxGroups.read(wire, null) != null) {
            var shifted = new ArrayList<OnnxGroups.Group>();
            for (int i = 0; i < groups.size(); i++) {
                var group = groups.get(i);
                var indices = group.nodes().stream().map(index -> index < node ? index : index + 1)
                        .collect(Collectors.toSet());
                if (scopeIndex >= 0 && group.nodes().containsAll(memberNodes)
                        && (group.nodes().size() > memberNodes.size() || i >= scopeIndex)) indices.add(node);
                shifted.add(new OnnxGroups.Group(group.name(), indices));
            }
            OnnxGroups.write(edited, shifted);
        }
        var result = isDraft() ? draft(edited.build(), ownedInitializers) : validateUpdate(edited.build(), ownedInitializers);
        if (!result.groupsAreValid()) throw new IOException("This wire would create a path through the outside of a group.");
        return result;
    }

    private OnnxDocument validateUpdate(ModelProto updated, Set<String> owned) throws IOException {
        if (updated.getSerializedSize() > Onnx.MAX_BYTES) throw new IOException("ONNX file exceeds the 16 MiB limit");
        try (var external = new OnnxExternalData(source.getParent())) {
            return validate(source, updated, repairBatch, external, owned);
        }
    }

    /** @param operator supported unary ONNX operator
     * @param scope group name, or null for the top-level graph
     * @return the draft containing one new, disconnected operation
     * @throws IOException if the operator or scope cannot be edited
     */
    public OnnxDocument addUnary(String operator, String scope) throws IOException {
        if (!canInsertUnary(operator)) throw new IOException("This operator needs a definition in the Model editor.");
        var editor = wire.toBuilder();
        var graph = editor.getGraphBuilder();
        int index = graph.getNodeCount();
        String output = uniqueValue(graph.build(), "added_" + operator);
        graph.addNode(NodeProto.newBuilder().setName(output).setOpType(operator)
                .addInput(uniqueValue(graph.build(), DISCONNECTED + index)).addOutput(output));
        var original = groups(diagram(false));
        int group = groupIndex(original, scope);
        if (scope != null && group < 0) throw new IOException("The group no longer exists.");
        var groups = new ArrayList<OnnxGroups.Group>();
        for (int i = 0; i < original.size(); i++) {
            var item = original.get(i);
            var nodes = new HashSet<>(item.nodes());
            if (group >= 0 && (i == group || nodes.size() > original.get(group).nodes().size())
                    && nodes.containsAll(original.get(group).nodes())) nodes.add(index);
            groups.add(new OnnxGroups.Group(item.name(), nodes));
        }
        OnnxGroups.write(editor, groups);
        return draft(editor.build(), ownedInitializers);
    }

    /** @param node source ONNX node index
     * @param port raw input index, including omitted and constant inputs
     * @param sourceValue graph value name, or null to disconnect the input
     * @return the graph draft with the changed connection
     * @throws IOException if the edit is invalid or would introduce a cycle
     */
    public OnnxDocument wireInput(int node, int port, String sourceValue) throws IOException {
        var editor = wire.toBuilder();
        var graph = editor.getGraphBuilder();
        var original = wire.getGraph();
        if (node < 0 || node >= graph.getNodeCount()) throw new IOException("Choose an existing ONNX operation.");
        var target = graph.getNodeBuilder(node);
        if (port < 0 || port >= target.getInputCount()) throw new IOException("Choose an existing ONNX input.");
        String old = target.getInput(port);
        var values = definedValues(original);
        if ((sourceValue == null && (old.isEmpty() || !values.contains(old))) || old.equals(sourceValue)) return this;
        if (sourceValue != null && !values.contains(sourceValue)) throw new IOException("Choose an existing ONNX output.");
        String input = sourceValue == null ? uniqueValue(original, DISCONNECTED + node + "_" + port) : sourceValue;
        if (sourceValue == null) {
            for (var entry : List.of(original.getInputList(), original.getValueInfoList(), original.getOutputList())) {
                var previous = entry.stream().filter(value -> value.getName().equals(old)).findFirst();
                if (previous.isPresent()) {
                    graph.addValueInfo(previous.orElseThrow().toBuilder().setName(input));
                    break;
                }
            }
        }
        if (old.startsWith(DISCONNECTED) && !values.contains(old)) {
            for (int i = graph.getValueInfoCount() - 1; i >= 0; i--)
                if (graph.getValueInfo(i).getName().equals(old)) graph.removeValueInfo(i);
        }
        target.setInput(port, input);
        return orderDraft(editor, groups(diagram(false)));
    }

    /** @param node source ONNX node index to remove
     * @return the graph draft, with the operation's consumers left disconnected
     * @throws IOException if the operation cannot be removed
     */
    public OnnxDocument deleteOperation(int node) throws IOException {
        if (node < 0 || node >= wire.getGraph().getNodeCount()) throw new IOException("Choose an existing ONNX operation.");
        var editor = wire.toBuilder();
        editor.getGraphBuilder().removeNode(node);
        var groups = groups(diagram(false)).stream().map(group -> new OnnxGroups.Group(group.name(), group.nodes().stream()
                .filter(index -> index != node).map(index -> index > node ? index - 1 : index).collect(Collectors.toSet())))
                .filter(group -> !group.nodes().isEmpty()).toList();
        OnnxGroups.write(editor, groups);
        return draft(editor.build(), ownedInitializers);
    }

    /** @param index public output index
     * @param sourceValue replacement tensor value, or null to leave the output disconnected
     * @return the draft with the public output's name and declared descriptor preserved
     * @throws IOException if the output cannot be edited or the replacement is unavailable
     */
    public OnnxDocument wireOutput(int index, String sourceValue) throws IOException {
        var original = wire.getGraph();
        if (index < 0 || index >= original.getOutputCount()) throw new IOException("Choose an existing public ONNX output.");
        var values = definedValues(original);
        String name = original.getOutput(index).getName();
        if (name.equals(sourceValue) || sourceValue == null && !values.contains(name)) return this;
        if (sourceValue != null && !values.contains(sourceValue)) throw new IOException("Choose an existing ONNX output.");
        var editor = wire.toBuilder();
        var graph = editor.getGraphBuilder();
        if (values.contains(name)) {
            var producer = graph.getNodeBuilderList().stream().filter(node -> node.getOutputList().contains(name)).findFirst();
            if (producer.isEmpty()) throw new IOException("An output shared with a graph input or initializer cannot be rewired.");
            String internal = uniqueValue(original, "unpublished_" + name);
            var node = producer.orElseThrow();
            node.setOutput(node.getOutputList().indexOf(name), internal);
            renameUses(graph, name, internal);
            var info = graph.getValueInfoBuilderList().stream().filter(annotation -> annotation.getName().equals(name)).findFirst();
            if (info.isPresent()) info.orElseThrow().setName(internal);
            else graph.addValueInfo(original.getOutput(index).toBuilder().setName(internal));
        }
        if (sourceValue != null) graph.addNode(NodeProto.newBuilder().setName(uniqueValue(original, "publish_" + name))
                .setOpType("Identity").addInput(sourceValue).addOutput(name));
        return orderDraft(editor, groups(diagram(false)));
    }

    private static void renameUses(GraphProto.Builder graph, String name, String replacement) {
        for (var node : graph.getNodeBuilderList()) {
            for (int port = 0; port < node.getInputCount(); port++)
                if (node.getInput(port).equals(name)) node.setInput(port, replacement);
            for (var attribute : node.getAttributeBuilderList()) {
                if (attribute.hasG()) renameCapture(attribute.getGBuilder(), name, replacement);
                for (var body : attribute.getGraphsBuilderList()) renameCapture(body, name, replacement);
            }
        }
    }

    private static void renameCapture(GraphProto.Builder graph, String name, String replacement) {
        if (definedValues(graph.build()).contains(name)) return;
        renameUses(graph, name, replacement);
        for (var ports : List.of(graph.getOutputBuilderList(), graph.getValueInfoBuilderList()))
            for (var port : ports) if (port.getName().equals(name)) port.setName(replacement);
    }

    private OnnxDocument orderDraft(ModelProto.Builder editor, List<OnnxGroups.Group> groups) throws IOException {
        var graph = editor.getGraphBuilder();
        var nodes = List.copyOf(graph.getNodeList());
        var producers = new HashMap<String, Integer>();
        var consumers = new ArrayList<List<Integer>>(nodes.size());
        for (int i = 0; i < nodes.size(); i++) {
            for (var value : nodes.get(i).getOutputList()) if (!value.isEmpty()) producers.put(value, i);
            consumers.add(new ArrayList<>());
        }
        var pending = new int[nodes.size()];
        var ready = new PriorityQueue<Integer>();
        for (int i = 0; i < nodes.size(); i++) {
            for (var name : dependencies(nodes.get(i))) {
                var producer = producers.get(name);
                if (producer != null) {
                    consumers.get(producer).add(i);
                    pending[i]++;
                }
            }
            if (pending[i] == 0) ready.add(i);
        }
        var indices = new int[nodes.size()];
        graph.clearNode();
        while (!ready.isEmpty()) {
            int current = ready.remove();
            indices[current] = graph.getNodeCount();
            graph.addNode(nodes.get(current));
            for (int target : consumers.get(current)) if (--pending[target] == 0) ready.add(target);
        }
        if (graph.getNodeCount() != nodes.size()) throw new IOException("This connection would create a cycle.");
        OnnxGroups.write(editor, groups.stream().map(group -> new OnnxGroups.Group(group.name(),
                group.nodes().stream().map(i -> indices[i]).collect(Collectors.toSet()))).toList());
        return draft(editor.build(), ownedInitializers);
    }

    private static Set<String> dependencies(NodeProto node) {
        var names = new HashSet<>(node.getInputList());
        names.remove("");
        for (var attribute : node.getAttributeList()) {
            if (attribute.hasG()) names.addAll(captures(attribute.getG()));
            for (var graph : attribute.getGraphsList()) names.addAll(captures(graph));
        }
        return names;
    }

    private static Set<String> captures(GraphProto graph) {
        var names = new HashSet<String>();
        graph.getNodeList().forEach(node -> names.addAll(dependencies(node)));
        graph.getOutputList().forEach(port -> names.add(port.getName()));
        names.removeAll(definedValues(graph));
        return names;
    }

    private static Set<String> definedValues(GraphProto graph) {
        var names = new HashSet<String>();
        graph.getInputList().forEach(port -> names.add(port.getName()));
        graph.getInitializerList().forEach(value -> names.add(value.getName()));
        graph.getSparseInitializerList().forEach(value -> names.add(value.getValues().getName()));
        graph.getNodeList().forEach(node -> names.addAll(node.getOutputList()));
        names.remove("");
        return names;
    }

    private static String uniqueValue(GraphProto graph, String prefix) {
        var names = definedValues(graph);
        graph.getNodeList().forEach(node -> {
            names.add(node.getName());
            names.addAll(dependencies(node));
        });
        graph.getValueInfoList().forEach(value -> names.add(value.getName()));
        graph.getOutputList().forEach(value -> names.add(value.getName()));
        String name = prefix;
        for (int i = 2; !names.add(name); i++) name = prefix + "_" + i;
        return name;
    }

    private OnnxDocument draft(ModelProto updated, Set<String> owned) throws IOException {
        if (updated.getSerializedSize() > Onnx.MAX_BYTES) throw new IOException("ONNX file exceeds the 16 MiB limit");
        var draft = new OnnxDocument(source, updated, repairBatch, null, owned);
        if (!draft.groupsAreValid()) throw new IOException("This edit would create a path through the outside of a group.");
        return draft;
    }

    /**
     * @param beforeLstm show only data dependencies up to the recurrent inputs
     * @return connected source operation diagram with node indices in its attributes
     */
    public ModelStructure diagram(boolean beforeLstm) {
        return diagram(beforeLstm, false);
    }

    private record DiagramInitializer(int type, List<Long> dimensions) {}

    private ModelStructure diagram(boolean beforeLstm, boolean showAllInitializers) {
        var graph = wire.getGraph();
        var stored = new LinkedHashMap<String, DiagramInitializer>();
        for (var initializer : graph.getInitializerList())
            stored.put(initializer.getName(), new DiagramInitializer(initializer.getDataType(), initializer.getDimsList()));
        for (var initializer : graph.getSparseInitializerList())
            stored.put(initializer.getValues().getName(), new DiagramInitializer(initializer.getValues().getDataType(), initializer.getDimsList()));
        var descriptors = new HashMap<String, TensorDescriptor>();
        for (var values : List.of(graph.getInputList(), graph.getValueInfoList(), graph.getOutputList())) {
            for (var info : values) {
                var type = info.getType().getTensorType();
                if (info.getType().hasTensorType()) descriptors.put(info.getName(), OnnxTensor.of(type.getElemType())
                        .descriptor(type.hasShape() ? OnnxValueTypes.shape(type.getShape()) : Shape.unranked()));
            }
        }
        var references = new HashMap<String, String>();
        var inputs = new ArrayList<TensorDescriptor>();
        var root = new LinkedHashMap<String, String>();
        for (var input : graph.getInputList()) {
            if (stored.containsKey(input.getName())) continue;
            references.put(input.getName(), "in:" + inputs.size());
            root.put("inputName/" + inputs.size(), input.getName());
            inputs.add(descriptors.getOrDefault(input.getName(), UNKNOWN));
        }
        var targets = beforeLstm && hasLstm() ? lstmInputs()
                : graph.getOutputList().stream().map(info -> info.getName()).toList();
        var included = beforeLstm ? ancestors(targets) : null;
        var names = new HashSet<String>();
        var operationNames = new String[graph.getNodeCount()];
        var uses = new HashMap<String, Integer>();
        for (int index = 0; index < graph.getNodeCount(); index++) {
            if (included != null && !included.contains(index)) continue;
            var node = graph.getNode(index);
            String name = node.getName().isBlank() ? node.getOpType() : node.getName();
            if (!names.add(name)) {
                name += " #" + (index + 1);
                while (!names.add(name)) name += "#";
            }
            operationNames[index] = name;
            for (String value : node.getInputList())
                if (stored.containsKey(value)) uses.merge(value, 1, Integer::sum);
        }

        for (String target : targets)
            if (stored.containsKey(target)) uses.merge(target, 1, Integer::sum);

        OnnxGroups.read(wire, List.of()).forEach(group -> names.add(group.name()));
        var defaultInputs = wire.getIrVersion() >= 4 ? graph.getInputList().stream()
                .map(info -> info.getName()).collect(Collectors.toSet()) : Set.<String>of();
        var children = new ArrayList<ModelStructure>();
        for (var entry : stored.entrySet()) {
            String value = entry.getKey();
            var initializer = entry.getValue();
            int referencesToValue = uses.getOrDefault(value, 0);
            if (referencesToValue < (showAllInitializers ? 1 : 2) || defaultInputs.contains(value)
                    || initializer.type() == OnnxValueTypes.STRING) continue;
            var shape = Shape.of(initializer.dimensions().stream().mapToLong(Long::longValue).toArray());
            if (!showAllInitializers && shape.elementCount() <= PARAMETER_ELEMENTS) continue;
            var descriptor = OnnxTensor.of(initializer.type()).descriptor(shape);
            String name = "initializer/" + value;
            while (!names.add(name)) name += "#";
            references.put(value, "out:0:" + name);
            descriptors.put(value, descriptor);
            var layer = new LayerInfo(name, "Initializer", List.of(), List.of(descriptor), List.of());
            children.add(new ModelStructure(layer, List.of(), Map.of("onnxInitializer", value, "outputName/0", value)));
        }
        for (int index = 0; index < graph.getNodeCount(); index++) {
            if (included != null && !included.contains(index)) continue;
            var node = graph.getNode(index);
            var attrs = new LinkedHashMap<String, String>();
            attrs.put("onnxNode", Integer.toString(index));
            var in = new ArrayList<TensorDescriptor>();
            for (int port = 0; port < node.getInputCount(); port++) {
                String value = node.getInput(port);
                if (value.isEmpty()) continue;
                String reference = references.get(value);
                if (stored.containsKey(value)) {
                    if (reference == null) continue;
                    attrs.put("onnxInitializerInput/" + in.size(), value);
                }
                if (reference != null) attrs.put("input/" + in.size(), reference);
                if (isDraft() && reference == null) attrs.put("onnxDisconnected/" + in.size(), "true");
                attrs.put("inputName/" + in.size(), value.startsWith(DISCONNECTED) ? "Input " + (port + 1) : value);
                attrs.put("onnxInput/" + in.size(), Integer.toString(port));
                in.add(descriptors.getOrDefault(value, UNKNOWN));
            }
            String name = operationNames[index];
            var out = new ArrayList<TensorDescriptor>();
            for (String value : node.getOutputList()) {
                if (value.isEmpty()) continue;
                references.put(value, "out:" + out.size() + ":" + name);
                attrs.put("outputName/" + out.size(), value);
                out.add(descriptors.getOrDefault(value, UNKNOWN));
            }
            var layer = new LayerInfo(name, node.getOpType(), in, out, List.of());
            children.add(new ModelStructure(layer, List.of(), attrs));
        }
        for (int index = 0; index < targets.size(); index++) {
            root.put("outputName/" + index, targets.get(index));
            var reference = references.get(targets.get(index));
            if (reference != null) root.put("output/" + index, reference);
            else if (isDraft() && !stored.containsKey(targets.get(index))) root.put("onnxDisconnected/" + index, "true");
        }
        var outputs = targets.stream().map(value -> descriptors.getOrDefault(value, UNKNOWN)).toList();
        return new ModelStructure(new LayerInfo(beforeLstm ? "Before LSTM" : "ONNX graph", "Wired", inputs, outputs, List.of()),
                children, root);
    }

    /** @return the source operations, arranged in their Workbench diagram groups */
    public ModelStructure groupedDiagram() {
        return groupedDiagram(false);
    }

    /**
     * @param showAllInitializers show every referenced numeric initializer defined as a constant
     * @return the source operations, arranged in their Workbench diagram groups
     */
    public ModelStructure groupedDiagram(boolean showAllInitializers) {
        var full = diagram(false, showAllInitializers);
        try {
            return OnnxGroups.layout(full, groups(full));
        } catch (IllegalArgumentException staleGroups) {
            return full;
        }
    }

    /**
     * @param scope current diagram scope
     * @param names selected direct child names
     * @return a path that would turn into a cycle after grouping, or an empty list
     */
    public static List<String> groupingPath(ModelStructure scope, Set<String> names) {
        return OnnxGroups.blockingPath(scope.children(), names);
    }

    /**
     * @param message validation message for the attempted group
     * @param menuLabel short description for the context menu
     * @param path directed path that leaves and re-enters the selection, when present
     * @param affectedBlocks diagram blocks to highlight
     */
    public record GroupingProblem(String message, String menuLabel, List<String> path, Set<String> affectedBlocks) {
        public GroupingProblem {
            path = List.copyOf(path);
            affectedBlocks = Set.copyOf(affectedBlocks);
        }
    }

    /**
     * @param scope current diagram scope
     * @param names selected direct child names
     * @return the reason a selection of two or more blocks cannot be grouped, or null if its topology allows grouping
     */
    public static GroupingProblem groupingProblem(ModelStructure scope, Set<String> names) {
        return OnnxGroups.groupingProblem(scope.children(), names);
    }

    /**
     * @param scopeName parent group name, or null for the top-level graph
     * @param names selected direct child names
     * @param name display name for the new group
     * @return a document with the new diagram group
     * @throws IOException if the group cannot be created
     */
    public OnnxDocument group(String scopeName, Set<String> names, String name) throws IOException {
        name = name.strip();
        if (!OnnxGroups.validName(name)) throw new IOException("Enter a group name of 1–100 characters.");
        var full = diagram(false);
        var groups = groups(full);
        var scope = findGroup(groupedDiagram(), scopeName);
        if (names.size() < 2) throw new IOException("Select at least two blocks in the same graph.");
        var layers = selectedLayers(scope, names);
        var problem = groupingProblem(scope, names);
        if (problem != null) throw new IOException(problem.message());
        var updated = new ArrayList<>(groups);
        int parent = groupIndex(groups, scopeName);
        updated.add(parent < 0 ? updated.size() : parent, new OnnxGroups.Group(name, OnnxGroups.members(layers)));
        return withGroups(full, updated, Set.of());
    }

    /**
     * @param scopeName group containing the selected blocks, or null for the top-level graph
     * @param names selected direct child names in the scope
     * @param destination sibling group to move into, or null to move out of the current group
     * @return the same graph with validated group membership
     * @throws IOException if the move has an invalid destination or would break the group topology
     */
    public OnnxDocument moveGroupMembers(String scopeName, Set<String> names, String destination) throws IOException {
        var full = diagram(false);
        // Keep children first if shrinking the parent gives both groups the same operation indices.
        var groups = OnnxGroups.insideFirst(groups(full));
        var graph = groupedDiagram();
        var scope = findGroup(graph, scopeName);
        var layers = selectedLayers(scope, names);
        String changed = destination == null ? scopeName : destination;
        int index = groupIndex(groups, changed);
        if (destination != null && (names.contains(destination) || scope.children().stream()
                .noneMatch(child -> destination.equals(child.attributes().get("onnxGroup"))))) {
            throw new IOException("Choose a sibling group on this canvas.");
        }
        if (index < 0) throw new IOException("Select a block inside a group to move it out.");

        var members = new HashSet<>(groups.get(index).nodes());
        var moved = OnnxGroups.members(layers);
        if (destination == null) members.removeAll(moved);
        else members.addAll(moved);
        var updated = new ArrayList<>(groups);
        if (members.isEmpty()) updated.remove(index);
        else updated.set(index, new OnnxGroups.Group(changed, members));

        var resized = new HashSet<String>();
        resized.add(changed);
        if (destination == null) {
            var parent = parentOf(graph, scope);
            String parentName = parent.attributes().get("onnxGroup");
            if (parentName != null) {
                var children = parent.children().stream().map(child -> child.layer().name()).collect(Collectors.toSet());
                if (groupingProblem(parent, children) == null) resized.add(parentName);
            }
        }
        return withGroups(full, updated, resized);
    }

    private static ModelStructure findGroup(ModelStructure graph, String name) {
        if (name == null) return graph;
        var pending = new ArrayDeque<>(graph.children());
        while (!pending.isEmpty()) {
            var child = pending.removeFirst();
            if (name.equals(child.attributes().get("onnxGroup"))) return child;
            pending.addAll(child.children());
        }
        return null;
    }

    private static ModelStructure parentOf(ModelStructure graph, ModelStructure child) {
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(graph);
        while (!pending.isEmpty()) {
            var parent = pending.removeFirst();
            if (parent.children().stream().anyMatch(candidate -> candidate == child)) return parent;
            pending.addAll(parent.children());
        }
        throw new IllegalStateException("Group is outside its graph.");
    }

    private static List<ModelStructure> selectedLayers(ModelStructure scope, Set<String> names) throws IOException {
        if (scope == null || names.isEmpty()) throw new IOException("Select blocks in the same graph.");
        var layers = scope.children().stream().filter(child -> names.contains(child.layer().name())
                && !child.attributes().containsKey("onnxInitializer")).toList();
        if (layers.size() != names.size()) throw new IOException("Select blocks in the same graph.");
        return layers;
    }

    /**
     * @param name group to remove while preserving its operations
     * @return a document with the group removed
     * @throws IOException if the group diagram is invalid
     */
    public OnnxDocument ungroup(String name) throws IOException {
        var full = diagram(false);
        var current = groups(full);
        var updated = current.stream().filter(group -> !group.name().equals(name)).toList();
        return updated.size() == current.size() ? this : withGroups(full, updated, Set.of());
    }

    private OnnxDocument withGroups(ModelStructure full, List<OnnxGroups.Group> groups, Set<String> resized) throws IOException {
        try {
            OnnxGroups.layout(full, groups, resized);
        } catch (IllegalArgumentException invalid) {
            throw new IOException(invalid.getMessage(), invalid);
        }
        var builder = wire.toBuilder();
        OnnxGroups.write(builder, groups);
        var updated = builder.build();
        if (updated.getSerializedSize() > Onnx.MAX_BYTES) throw new IOException("ONNX file exceeds the 16 MiB limit");
        return new OnnxDocument(source, updated, repairBatch, model, ownedInitializers);
    }

    private boolean groupsAreValid() {
        var full = diagram(false);
        try {
            OnnxGroups.layout(full, groups(full));
            return true;
        } catch (IllegalArgumentException invalid) {
            return false;
        }
    }

    private static int groupIndex(List<OnnxGroups.Group> groups, String name) {
        for (int i = 0; i < groups.size(); i++) if (groups.get(i).name().equals(name)) return i;
        return -1;
    }

    private List<OnnxGroups.Group> groups(ModelStructure full) {
        var saved = OnnxGroups.read(wire, null);
        if (saved != null) return saved;
        var before = ancestors(lstmInputs());
        var graph = wire.getGraph();
        if (before.isEmpty() || before.stream().anyMatch(index -> lstm(graph.getNode(index)))) return List.of();

        var names = full.children().stream().map(layer -> layer.layer().name()).collect(Collectors.toSet());
        String title = "Preprocessing";
        for (int i = 2; names.contains(title); i++) title = "Preprocessing " + i;
        return List.of(new OnnxGroups.Group(title, before));
    }

    private List<String> lstmInputs() {
        return wire.getGraph().getNodeList().stream().filter(OnnxDocument::lstm)
                .map(node -> node.getInput(0)).distinct().toList();
    }

    private Set<Integer> ancestors(List<String> targets) {
        var nodes = wire.getGraph().getNodeList();
        var definitions = new HashMap<String, Integer>();
        for (int i = 0; i < nodes.size(); i++)
            for (String out : nodes.get(i).getOutputList()) if (!out.isEmpty()) definitions.put(out, i);
        var result = new HashSet<Integer>();
        var pending = new ArrayDeque<>(targets);
        while (!pending.isEmpty()) {
            var producer = definitions.get(pending.removeFirst());
            if (producer != null && result.add(producer)) pending.addAll(nodes.get(producer).getInputList());
        }
        return result;
    }

    private static boolean lstm(NodeProto node) {
        return standard(node) && node.getOpType().equals("LSTM") && node.getInputCount() > 0;
    }

    private static boolean standard(NodeProto node) { return node.getDomain().isEmpty() || node.getDomain().equals("ai.onnx"); }

    private List<Field> fields(NodeProto node) {
        if (!standard(node)) return List.of();
        var fields = new ArrayList<Field>();
        for (int i = 0; i < node.getAttributeCount(); i++) {
            var attr = node.getAttribute(i);
            String value = switch (attr.getType()) {
                case INT -> Long.toString(attr.getI());
                case FLOAT -> Float.toString(attr.getF());
                case INTS -> join(attr.getIntsList());
                case FLOATS -> join(attr.getFloatsList());
                default -> null;
            };
            if (value != null) fields.add(new Field(new Parameter("attr/" + attr.getName(), attr.getName(), value), new Attribute(i), null));
        }
        var roles = switch (node.getOpType()) {
            case "Slice" -> List.of("", "Starts", "Ends", "Axes", "Steps");
            case "Clip" -> List.of("", "Minimum", "Maximum");
            case "Reshape" -> List.of("", "Shape");
            case "Gather", "GatherElements", "GatherND" -> List.of("", "Indices");
            case "Squeeze", "Unsqueeze" -> List.of("", "Axes");
            case "Add", "Sub", "Mul", "Div", "Pow", "Min", "Max" -> List.of("Left constant", "Right constant");
            default -> List.<String>of();
        };
        for (int i = 0; i < Math.min(node.getInputCount(), roles.size()); i++) {
            var tensor = initializers.get(node.getInput(i));
            if (roles.get(i).isEmpty() || tensor == null || wire.getGraph().getInputList().stream()
                    .anyMatch(input -> input.getName().equals(tensor.getName()))) continue;
            String value = numericText(tensor);
            if (value != null) fields.add(new Field(new Parameter("input/" + i, roles.get(i), value), null, new Operand(i, tensor)));
        }
        return fields;
    }

    private static String numericText(TensorProto tensor) {
        if (tensor.getDataLocation() == TensorProto.DataLocation.EXTERNAL || tensor.getExternalDataCount() != 0) return null;
        int width = tensor.getDataType() == OnnxTensor.INT64.number ? Long.BYTES
                : tensor.getDataType() == OnnxTensor.FLOAT32.number ? Float.BYTES : 0;
        if (width == 0) return null;
        if (tensor.getRawData().isEmpty()) {
            var values = width == Long.BYTES ? tensor.getInt64DataList() : tensor.getFloatDataList();
            return values.isEmpty() || values.size() > PARAMETER_ELEMENTS ? null : join(values);
        }
        if (tensor.getRawData().size() > PARAMETER_ELEMENTS * width) return null;
        var data = tensor.getRawData().asReadOnlyByteBuffer().order(ByteOrder.LITTLE_ENDIAN);
        var values = new ArrayList<String>();
        while (data.remaining() >= width) values.add(width == Long.BYTES ? Long.toString(data.getLong()) : Float.toString(data.getFloat()));
        return data.hasRemaining() ? null : String.join(", ", values);
    }

    private static TensorProto numericTensor(TensorProto original, String text) {
        var values = numbers(text);
        if (values.length != numbers(numericText(original)).length)
            throw new IllegalArgumentException("Keep the number of constant values.");
        var tensor = original.toBuilder().clearRawData().clearInt64Data().clearFloatData();
        for (String value : values) {
            if (original.getDataType() == OnnxTensor.INT64.number) tensor.addInt64Data(Long.parseLong(value));
            else tensor.addFloatData(decimal(value));
        }
        return tensor.build();
    }

    private static void changeAttribute(AttributeProto.Builder attribute, String value) {
        switch (attribute.getType()) {
            case INT -> attribute.setI(Long.parseLong(value.strip()));
            case FLOAT -> attribute.setF(decimal(value.strip()));
            case INTS -> {
                attribute.clearInts();
                for (String number : numbers(value)) attribute.addInts(Long.parseLong(number));
            }
            case FLOATS -> {
                attribute.clearFloats();
                for (String number : numbers(value)) attribute.addFloats(decimal(number));
            }
            default -> throw new IllegalArgumentException("Unsupported numeric attribute");
        }
    }

    private static float decimal(String value) {
        float parsed = Float.parseFloat(value);
        if (!Float.isFinite(parsed)) throw new IllegalArgumentException("Enter a finite float.");
        return parsed;
    }

    private static String[] numbers(String value) {
        return value.isBlank() ? new String[0] : value.strip().split("[,\\s]+");
    }

    private static String join(List<? extends Number> values) {
        return values.stream().map(String::valueOf).collect(Collectors.joining(", "));
    }

    /**
     * Atomically saves the edited source graph in ONNX format.
     * @param target graph destination
     * @throws IOException if the file cannot be saved or relative weights would be lost
     */
    public void save(Path target) throws IOException {
        if (isDraft()) {
            validateDraft().save(target);
            return;
        }
        var name = target.toAbsolutePath().normalize();
        var parent = name.getParent().toRealPath();
        if (!parent.equals(source.getParent()) && external(wire))
            throw new IOException("Save this ONNX next to its external weights.");
        var staged = Files.createTempFile(parent, ".onnx-edit-", ".tmp");
        try {
            try (var out = Files.newOutputStream(staged)) { wire.writeTo(out); }
            Files.move(staged, parent.resolve(name.getFileName()), StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } finally {
            Files.deleteIfExists(staged);
        }
    }

    /** @param target native model destination
     * @return the saved, self-contained editor document
     * @throws IOException if validation, embedding or atomic artifact save fails
     */
    public OnnxDocument saveSynaptik(Path target) throws IOException {
        var prepared = prepareSynaptik(target);
        Artifacts.save(prepared.document().source, prepared.artifact());
        return prepared.document();
    }

    /** Self-contained editor document and its native artifact, prepared but not yet published. */
    public record PreparedSynaptik(OnnxDocument document, ModelArtifact artifact) {}

    /**
     * Validates the draft and embeds its source and weights without publishing a file.
     * @param target prospective native model destination
     * @return the editor and native artifact, suitable for conditional publication
     * @throws IOException if validation or embedding fails
     */
    public PreparedSynaptik prepareSynaptik(Path target) throws IOException {
        var document = portable();
        var path = target.toAbsolutePath().normalize();
        var editor = new OnnxDocument(path, document.wire, document.repairBatch, document.model(), document.ownedInitializers);
        return new PreparedSynaptik(editor, EmbeddedOnnx.attach(editor.model(), editor.wire));
    }

    private OnnxDocument portable() throws IOException {
        var document = validateDraft();
        if (!external(document.wire)) return document;
        ModelProto portable;
        try (var external = new OnnxExternalData(document.source.getParent())) {
            portable = EmbeddedOnnx.inlineWeights(document.wire, external);
        } catch (IllegalArgumentException | ArithmeticException error) {
            throw new IOException("Could not embed ONNX weights: " + error.getMessage(), error);
        }
        var inlined = validate(document.source, portable, document.repairBatch, null, document.ownedInitializers);
        EmbeddedOnnx.verify(document.model(), inlined.model());
        return inlined;
    }

    private static boolean external(Message message) {
        if (message instanceof TensorProto tensor)
            return tensor.getDataLocation() == TensorProto.DataLocation.EXTERNAL || tensor.getExternalDataCount() != 0;
        for (var value : message.getAllFields().values()) {
            if (value instanceof Message nested && external(nested)) return true;
            if (value instanceof List<?> list)
                for (var item : list) if (item instanceof Message nested && external(nested)) return true;
        }
        return false;
    }
}
