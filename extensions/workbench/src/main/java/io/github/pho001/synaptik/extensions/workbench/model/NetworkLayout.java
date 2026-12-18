package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.extensions.workbench.ui.graph.DiagramStyle;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.NetworkBlockStyle;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.awt.Dimension;
import java.awt.Point;
import java.awt.font.FontRenderContext;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.UUID;
import java.util.regex.Pattern;
import java.util.stream.Collectors;
import org.eclipse.elk.alg.layered.options.LayeredOptions;
import org.eclipse.elk.core.RecursiveGraphLayoutEngine;
import org.eclipse.elk.core.math.ElkPadding;
import org.eclipse.elk.core.options.CoreOptions;
import org.eclipse.elk.core.options.Direction;
import org.eclipse.elk.core.options.EdgeRouting;
import org.eclipse.elk.core.options.PortConstraints;
import org.eclipse.elk.core.options.PortSide;
import org.eclipse.elk.core.util.BasicProgressMonitor;
import org.eclipse.elk.graph.ElkEdge;
import org.eclipse.elk.graph.ElkNode;
import org.eclipse.elk.graph.ElkPort;
import org.eclipse.elk.graph.util.ElkGraphUtil;

/** Builds one scope from declared NN metadata and asks ELK to lay it out. */
final class NetworkLayout {
    static final int PADDING = 18;
    static final int GROUP_HEADER = 35, GROUP_INSET = 12;
    private static final Pattern KERNEL_FIELDS = Pattern.compile("\\b(kernel(?:Depth|Height|Width)?)=([1-9][0-9]*)(?=[,\\]])");

    private final ElkNode graph = ElkGraphUtil.createGraph();
    private final List<Node> nodes = new ArrayList<>();
    private final Set<ElkEdge> annotations = new HashSet<>();
    private final PortSide inSide;
    private final PortSide outSide;
    private final Direction direction;
    private final Set<String> expanded;
    private final Map<String, Map<String, Point>> placements;
    private final boolean orderedPorts;
    private int operationNodes;

    static final class ScopeLimit extends IllegalArgumentException {
        ScopeLimit(String message) { super(message); }
    }

    private NetworkLayout(Direction direction, Set<String> expanded, Map<String, Map<String, Point>> placements,
                          boolean orderedPorts) {
        this.direction = direction;
        this.expanded = expanded;
        this.placements = placements;
        this.orderedPorts = orderedPorts;
        inSide = direction == Direction.RIGHT ? PortSide.WEST : PortSide.NORTH;
        outSide = direction == Direction.RIGHT ? PortSide.EAST : PortSide.SOUTH;
        graph.setProperty(CoreOptions.ALGORITHM, LayeredOptions.ALGORITHM_ID);
        graph.setProperty(CoreOptions.DIRECTION, direction);
        graph.setProperty(CoreOptions.EDGE_ROUTING, EdgeRouting.ORTHOGONAL);
        graph.setProperty(CoreOptions.PADDING, new ElkPadding(PADDING));
        graph.setProperty(CoreOptions.SPACING_NODE_NODE, 22.0);
        graph.setProperty(LayeredOptions.SPACING_NODE_NODE_BETWEEN_LAYERS, 19.0);
    }

    static Result compute(ModelStructure scope, Direction direction) {
        return compute(scope, direction, Set.of());
    }

    static Result compute(ModelStructure scope, Direction direction, Set<String> expanded) {
        return compute(scope, direction, expanded, Map.of());
    }

    static Result compute(ModelStructure scope, Direction direction, Set<String> expanded,
                          Map<String, Map<String, Point>> placements) {
        var layout = new NetworkLayout(direction, expanded, placements, false);
        layout.build(scope);
        return layout.finish(Map.of(), Map.of());
    }

    static Result compute(AuthoredRegion region, Direction direction) {
        return compute(region, direction, Set.of());
    }

    static Result compute(AuthoredRegion region, Direction direction, Set<AuthoredRegion.Inlet> disconnected) {
        return compute(region, direction, disconnected, null, -1, new AuthoredPorts(region.graph()));
    }

    static Result compute(AuthoredRegion region, Direction direction, Set<AuthoredRegion.Inlet> disconnected,
                          ModelStructure focus, int focusedOperand, AuthoredPorts ports) {
        var layout = new NetworkLayout(direction, Set.of(), Map.of(), true);
        var authored = layout.new Authored(region, disconnected, focus, focusedOperand, ports);
        authored.build();
        return layout.finish(Map.copyOf(authored.valuesByPort), Map.copyOf(authored.portsByHiddenAlias));
    }

    static Result compute(AuthoredRegion.View view, Direction direction) {
        var layout = new NetworkLayout(direction, Set.of(), Map.of(), true);
        var authored = layout.new Authored(view.region, Set.of(), null, -1, view.ports);
        authored.build(view);
        return layout.finish(Map.copyOf(authored.valuesByPort), Map.copyOf(authored.portsByHiddenAlias));
    }

    private Result finish(Map<ElkPort, ValueId> authoredOutlets, Map<ValueId, ElkPort> portsByHiddenAlias) {
        new RecursiveGraphLayoutEngine().layout(graph, new BasicProgressMonitor() {
            @Override public boolean isCanceled() { return Thread.currentThread().isInterrupted(); }
        });
        return new Result(graph, List.copyOf(nodes), Set.copyOf(annotations), authoredOutlets, portsByHiddenAlias);
    }

    private record Outlet(Node node, int index) {}
    private record Operands(Node node, UUID use, List<ValueId> values, int firstOperand) {}

    private final class Authored {
        private final AuthoredRegion region;
        private final Graph ir;
        private final AuthoredPorts ports;
        private final Outlet[] outlets;
        private final Set<ValueId> sharedAnchors = new HashSet<>();
        private final Set<ValueId> scopeAliases = new HashSet<>();
        private final Map<ElkPort, ValueId> valuesByPort = new HashMap<>();
        private final Map<ValueId, ElkPort> portsByHiddenAlias = new HashMap<>();
        private final Set<AuthoredRegion.Inlet> disconnected;
        private final ModelStructure focus;
        private final int focusedOperand;

        Authored(AuthoredRegion region, Set<AuthoredRegion.Inlet> disconnected, ModelStructure focus,
                 int focusedOperand, AuthoredPorts ports) {
            this.region = region;
            this.disconnected = disconnected;
            this.focus = focus;
            this.focusedOperand = focusedOperand;
            ir = region.graph();
            this.ports = ports;
            outlets = new Outlet[ir.values().size()];
        }

        void build() {
            build(null);
        }

        void build(AuthoredRegion.View view) {
            var inputs = view == null ? region.inputs() : view.inputValues();
            var outputs = view == null || view.parent == null ? region.outputs() : List.copyOf(view.outputs);
            var uses = view == null ? region.uses() : view.uses;
            if (view != null) scopeAliases.addAll(view.aliases);
            boolean namedBoundary = view != null && view.parent == null;
            if (!inputs.isEmpty()) {
                var input = node("Input", descriptors(inputs), true, view == null ? List.of() : view.inputNames());
                for (int i = 0; i < inputs.size(); i++) {
                    var value = inputs.get(i);
                    outlets[value.value()] = register(input, i, value);
                }
            }
            var pending = new ArrayList<Operands>(focus == null ? uses.size() : 1);
            var focusResult = focus == null ? null : focus.anchor().orElseThrow().result();
            for (var use : uses) {
                var child = view == null ? null : view.children.get(use);
                if (child != null) {
                    var operands = child.parentOperands();
                    var block = block(use, descriptors(operands), descriptors(List.copyOf(child.outputs)), 0);
                    pending.add(new Operands(block, null, operands, 0));
                    int index = 0;
                    for (var result : child.outputs) registerProducer(block, index++, result);
                    continue;
                }
                var value = use.anchor().orElseThrow().result();
                if (region.isHidden(use, ports)) {
                    scopeAliases.add(value);
                    continue;
                }
                if (focus != null && use != focus) {
                    if (value.equals(focusResult) && ports.producer(value) != null) {
                        sharedAnchors.add(value);
                        outlets[value.value()] = null;
                    }
                    continue;
                }
                var producer = ports.producer(value);
                var operands = view == null ? region.operands(use, ports) : view.operands(use);
                var inlets = operands.isEmpty() ? use.layer().inputs() : descriptors(operands);
                if (focusedOperand >= 0) {
                    inlets = List.of(inlets.get(focusedOperand));
                    if (!operands.isEmpty()) operands = List.of(operands.get(focusedOperand));
                }
                var block = block(use, inlets, Math.max(0, focusedOperand));
                pending.add(new Operands(block, use.useId().orElseThrow(), operands, Math.max(0, focusedOperand)));
                if (producer == null) register(block, 0, value);
                else registerProducer(block, 0, value);
            }
            var output = outputs.isEmpty() ? null
                    : node("Output", descriptors(outputs), false, namedBoundary ? region.outputNames() : List.of());
            for (var target : pending) connect(target.node(), target.use(), target.values(), target.firstOperand());
            if (output != null) connect(output, null, outputs, 0);
        }

        private void registerProducer(Node block, int index, ValueId value) {
            var outlet = register(block, index, value);
            if (sharedAnchors.contains(value)) return;
            if (outlets[value.value()] == null) outlets[value.value()] = outlet;
            else {
                // A shared value does not select one of several named uses.
                sharedAnchors.add(value);
                outlets[value.value()] = null;
            }
        }

        private void connect(Node target, UUID use, List<ValueId> values, int firstOperand) {
            for (int port = 0; port < values.size(); port++) {
                var from = outlet(values.get(port));
                if (use != null && !disconnected.isEmpty()
                        && disconnected.contains(new AuthoredRegion.Inlet(use, port + firstOperand))) continue;
                link(from.node(), from.index(), target, port, boundaryCaption(from, target, port));
            }
        }

        private String boundaryCaption(Outlet source, Node target, int index) {
            var from = source.node().boundaryName(source.index());
            var to = target.boundaryName(index);
            if (from == null) return to == null ? "" : to;
            return to == null || from.equals(to) ? from : from + " → " + to;
        }

        private Outlet register(Node node, int index, ValueId value) {
            valuesByPort.put(node.output(index), value);
            return new Outlet(node, index);
        }

        private Outlet outlet(ValueId value) {
            var operand = value;
            // Scope entries and publications mark boundaries, not operations on the canvas.
            while (scopeAliases.contains(value) && !sharedAnchors.contains(value) && outlets[value.value()] == null)
                value = ports.producer(value).inputs().getFirst();
            var from = outlets[value.value()];
            if (from == null) {
                // Keep a wire to the exact value without expanding an arbitrary unanchored
                // subgraph or pretending that an unrelated layer name produces it.
                String label = region.internalInputs().get(value);
                if (label == null) label = "Graph value #" + value.value();
                var origin = node(label, List.of(ir.value(value).descriptor()), true);
                from = outlets[value.value()] = register(origin, 0, value);
            }
            if (!operand.equals(value)) portsByHiddenAlias.put(operand, from.node().output(from.index()));
            return from;
        }

        private List<TensorDescriptor> descriptors(List<ValueId> values) {
            return values.stream().map(value -> ir.value(value).descriptor()).toList();
        }
    }

    private void build(ModelStructure scope) {
        var layer = scope.layer();
        Node input = node("Input", layer.inputs(), true);
        Node output = node("Output", layer.outputs(), false);
        var blocks = scope.children().stream().map(this::block).toList();
        switch (layer.kind()) {
            case "Sequential", "Repeat", "Branch" -> sequence(scope, input, output, blocks);
            case "Residual" -> {
                if (blocks.size() == 2 && "0".equals(scope.attributes().get("skipInput"))) {
                    var body = blocks.getFirst();
                    var add = blocks.getLast();
                    tuple(input, body);
                    link(input, 0, add, 0, "skip");
                    link(body, 0, add, 1, "");
                    tuple(add, output);
                } else {
                    opaque(scope, input, output, blocks);
                }
            }
            case "Merging" -> {
                if (blocks.size() >= 3 && blocks.getLast().structure().layer().kind()
                        .equals(scope.attributes().get("operation"))) {
                    var merge = blocks.getLast();
                    for (int i = 0; i < blocks.size() - 1; i++) {
                        var branch = blocks.get(i);
                        tuple(input, branch);
                        link(branch, 0, merge, i, "");
                    }
                    tuple(merge, output);
                } else {
                    opaque(scope, input, output, blocks);
                }
            }
            case "Conditional" -> {
                if (blocks.size() == 3) conditional(scope, input, output, blocks);
                else opaque(scope, input, output, blocks);
            }
            case "Projection" -> {
                if (blocks.size() == 2 && number(scope.attributes().get("outputIndex")) >= 0) {
                    tuple(input, blocks.getFirst());
                    link(blocks.getFirst(), number(scope.attributes().get("outputIndex")), blocks.getLast(), 0, "");
                    tuple(blocks.getLast(), output);
                } else {
                    opaque(scope, input, output, blocks);
                }
            }
            case "Wired", "Group" -> wired(scope, input, output, blocks);
            default -> opaque(scope, input, output, blocks);
        }
    }

    private void sequence(ModelStructure scope, Node input, Node output, List<Node> blocks) {
        if (scope.layer().kind().equals("Sequential") && !blocks.isEmpty()) {
            Node previous = input;
            var auxiliary = new HashMap<String, Node>();
            for (var block : blocks) {
                link(previous, 0, block, 0, "");
                for (int port = 1; port < block.inputs().size(); port++) {
                    String name = block.structure().attributes().get("input/" + port);
                    if (name == null) continue;
                    var descriptor = block.inputs().get(port);
                    var source = auxiliary.computeIfAbsent(name, key -> node(key, List.of(descriptor), true));
                    link(source, 0, block, port, "");
                }
                previous = block;
            }
            tuple(previous, output);
        } else {
            Node previous = input;
            for (var block : blocks) {
                tuple(previous, block);
                previous = block;
            }
            tuple(previous, output);
        }
    }

    private void conditional(ModelStructure scope, Node input, Node output, List<Node> blocks) {
        var predicate = blocks.getFirst();
        var outputs = scope.layer().outputs();
        var alternatives = new ArrayList<>(outputs);
        alternatives.addAll(outputs);
        var select = add("Select", "", alternatives, outputs, null);
        tuple(input, predicate);
        for (int i = 1; i < blocks.size(); i++) {
            var branch = blocks.get(i);
            tuple(input, branch);
            if (!predicate.outputs().isEmpty())
                edge(predicate.output(0), port(branch.geometry(), inSide), i == 1 ? "true" : "false");
            for (int j = 0; j < outputs.size(); j++) link(branch, j, select, (i - 1) * outputs.size() + j, "");
        }
        tuple(select, output);
    }

    private void wired(ModelStructure scope, Node input, Node output, List<Node> blocks) {
        var previous = new HashMap<String, Node>();
        String scopeName = scope.layer().name();
        String prefix = scopeName.substring(0, scopeName.lastIndexOf('/') + 1);
        for (var block : blocks) {
            String name = block.structure().layer().name();
            var attributes = block.structure().attributes();
            boolean onnx = attributes.containsKey("onnxNode") || attributes.containsKey("onnxGroup")
                    || attributes.containsKey("onnxInitializer");
            previous.put(!onnx && name.startsWith(prefix) ? name.substring(prefix.length()) : name, block);
        }
        for (var block : blocks)
            for (int i = 0; i < block.inputs().size(); i++)
                wire(block.structure().attributes().get("input/" + i), input, previous, block, i);
        for (int i = 0; i < output.inputs().size(); i++)
            wire(scope.attributes().get("output/" + i), input, previous, output, i);
    }

    private void wire(String reference, Node input, Map<String, Node> blocks, Node target, int port) {
        if (reference == null) return;
        String[] parts = reference.split(":", 3);
        if (parts.length == 2 && parts[0].equals("in")) {
            link(input, number(parts[1]), target, port, "");
        } else if (parts.length == 3 && parts[0].equals("out")) {
            Node source = blocks.get(parts[2]);
            if (source != null) link(source, number(parts[1]), target, port, "");
        }
    }

    private void opaque(ModelStructure scope, Node input, Node output, List<Node> blocks) {
        var operation = block(scope);
        tuple(input, operation);
        tuple(operation, output);
        // shortcut: treat unsupported scope kinds as opaque until their port bindings can be represented exactly
        for (var child : blocks) {
            ensureEdgeLimit();
            var edge = ElkGraphUtil.createSimpleEdge(operation.geometry(), child.geometry());
            label(edge, "contains");
            annotations.add(edge);
        }
    }

    private Node node(String title, List<TensorDescriptor> values, boolean source) {
        return node(title, values, source, List.of());
    }

    private Node node(String title, List<TensorDescriptor> values, boolean source, List<String> names) {
        return add(title, "", source ? List.of() : values, source ? values : List.of(), null, 0, names);
    }

    private Node block(ModelStructure structure) {
        return block(structure, structure.layer().inputs(), 0);
    }

    private Node block(ModelStructure structure, List<TensorDescriptor> inputs, int firstOperand) {
        return block(structure, inputs, structure.layer().outputs(), firstOperand);
    }

    private Node block(ModelStructure structure, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs,
                       int firstOperand) {
        var layer = structure.layer();
        String name = layer.name();
        if (name.endsWith("/model")) name = name.substring(0, name.length() - "/model".length());
        String title = structure.attributes().containsKey("onnxGroup") || layer.kind().equals("ScopeOutput")
                ? name : name.substring(name.lastIndexOf('/') + 1);
        String initializer = structure.attributes().get("onnxInitializer");
        if (initializer != null)
            title = initializer.substring(Math.max(initializer.lastIndexOf('/'), initializer.lastIndexOf('.')) + 1);
        String kind = switch (layer.kind()) {
            case "ResidualAdd", "ADD" -> "Add";
            case "CONCAT" -> "Concat";
            case "STACK" -> "Stack";
            case "MULTIPLY" -> "Multiply";
            case "ScopeOutput" -> "Block result";
            default -> layer.kind();
        };
        if (layer.kind().equals("ResidualAdd") || title.equals("merge")) title = kind;
        return add(title, kind, inputs, outputs, structure, firstOperand);
    }

    private Node add(String title, String kind, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs,
                     ModelStructure structure) {
        return add(title, kind, inputs, outputs, structure, 0);
    }

    private Node add(String title, String kind, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs,
                     ModelStructure structure, int firstOperand) {
        return add(title, kind, inputs, outputs, structure, firstOperand, List.of());
    }

    private Node add(String title, String kind, List<TensorDescriptor> inputs, List<TensorDescriptor> outputs,
                     ModelStructure structure, int firstOperand, List<String> boundaryNames) {
        var style = ModelLayerCatalog.styleOf(structure);
        if (style != NetworkBlockStyle.INITIALIZER && operationNodes++ >= 256)
            throw new ScopeLimit("This scope exceeds 256 nodes.");
        var geometry = ElkGraphUtil.createNode(graph);
        geometry.setIdentifier("n" + nodes.size());
        double portSpan = 9.0 * Math.max(inputs.size(), outputs.size()) + 8;
        Result contents = style == NetworkBlockStyle.GROUP && expanded.contains(structure.layer().name())
                ? compute(structure, direction, expanded, placements) : null;
        int width = switch (style) {
            case GROUP -> 161;
            case INITIALIZER -> 154;
            case null, default -> 112;
        };
        int height = style == null || style == NetworkBlockStyle.GROUP ? 54 : 67;
        if (inSide == PortSide.WEST) geometry.setDimensions(width, Math.max(height, portSpan));
        else geometry.setDimensions(Math.max(width, portSpan), height);
        if (contents != null) {
            var size = contents.canvasSize(placements.getOrDefault(structure.layer().name(), Map.of()));
            geometry.setDimensions(Math.max(geometry.getWidth(), size.width + 2 * GROUP_INSET),
                    Math.max(geometry.getHeight(), size.height + GROUP_HEADER + GROUP_INSET));
        }
        geometry.setProperty(CoreOptions.PORT_CONSTRAINTS, orderedPorts ? PortConstraints.FIXED_ORDER : PortConstraints.FIXED_SIDE);
        for (int i = 0; i < inputs.size(); i++) {
            var port = port(geometry, inSide);
            if (orderedPorts) port.setProperty(CoreOptions.PORT_INDEX, inSide == PortSide.WEST
                    ? outputs.size() + inputs.size() - i - 1 : i);
        }
        for (int i = 0; i < outputs.size(); i++) {
            var port = port(geometry, outSide);
            if (orderedPorts) port.setProperty(CoreOptions.PORT_INDEX, outSide == PortSide.SOUTH
                    ? inputs.size() + outputs.size() - i - 1 : i);
        }
        var node = new Node(geometry, title, kind, inputs, outputs, structure, parameters(structure), style, contents, firstOperand,
                boundaryNames);
        nodes.add(node);
        return node;
    }

    private static ElkPort port(ElkNode node, PortSide side) {
        var port = ElkGraphUtil.createPort(node);
        port.setIdentifier(node.getIdentifier() + "." + node.getPorts().size());
        port.setProperty(CoreOptions.PORT_SIDE, side);
        port.setDimensions(5, 5);
        return port;
    }

    private void tuple(Node from, Node to) {
        for (int i = 0; i < Math.min(from.outputs().size(), to.inputs().size()); i++) link(from, i, to, i, "");
    }

    private void link(Node from, int output, Node to, int input, String caption) {
        if (output < 0 || output >= from.outputs().size() || input < 0 || input >= to.inputs().size()) return;
        var shape = from.outputs().get(output).shape();
        String text = shape.isFullyStatic()
                ? (shape.rank() == 0 ? "scalar" : Arrays.stream(shape.toLongArray()).mapToObj(Long::toString)
                        .collect(Collectors.joining("×")))
                : shape.toString();
        edge(from.output(output), to.geometry().getPorts().get(input), caption.isEmpty() ? text : caption + " · " + text);
    }

    private void edge(ElkPort from, ElkPort to, String caption) {
        ensureEdgeLimit();
        label(ElkGraphUtil.createSimpleEdge(from, to), caption);
    }

    private void ensureEdgeLimit() {
        if (graph.getContainedEdges().size() >= 1024)
            throw new ScopeLimit("This scope exceeds 1024 connections.");
    }

    private static void label(ElkEdge edge, String caption) {
        String text = caption.length() > 28 ? caption.substring(0, 27) + "…" : caption;
        var bounds = DiagramStyle.EDGE_FONT.getStringBounds(text, new FontRenderContext(null, true, true));
        ElkGraphUtil.createLabel(text, edge).setDimensions(Math.ceil(bounds.getWidth()), 14);
    }

    private static int number(String value) {
        try { return Integer.parseInt(value); }
        catch (NumberFormatException ignored) { return -1; }
    }

    private static String parameters(ModelStructure structure) {
        if (structure == null) return "";
        var layer = structure.layer();
        var options = structure.attributes();
        if (options.containsKey("onnxInitializer")) return initializerDetails(layer.outputs().getFirst());
        return switch (layer.kind()) {
            case "Linear" -> pair(lastExtent(layer.inputs()), " → ", lastExtent(layer.outputs()));
            case "Conv1d" -> kernel(options, "Kernel ", "kernelWidth");
            case "Conv2d" -> kernel(options, "Kernel ", "kernelHeight", "kernelWidth");
            case "Conv3d" -> kernel(options, "Kernel ", "kernelDepth", "kernelHeight", "kernelWidth");
            case "ConvTranspose" -> {
                var matcher = KERNEL_FIELDS.matcher(options.getOrDefault("configuration", ""));
                var extents = matcher.results().filter(match -> match.group(1).equals("kernel"))
                        .map(match -> match.group(2)).toList();
                yield extents.isEmpty() ? "" : "Kernel " + String.join(" × ", extents);
            }
            case "MaxPool1d", "AveragePool1d" -> kernel(options, "Window ", "kernelWidth");
            case "MaxPool2d", "AveragePool2d" -> kernel(options, "Window ", "kernelHeight", "kernelWidth");
            case "MaxPool3d", "AveragePool3d" -> kernel(options, "Window ", "kernelDepth", "kernelHeight", "kernelWidth");
            case "Embedding" -> pair(options.get("vocabularySize"), " × ", options.get("embeddingSize"));
            case "Dropout" -> pair("p", " = ", options.get("probability"));
            case "SelfAttention", "CrossAttention", "TransformerEncoder", "TransformerDecoder" ->
                    pair(options.get("heads"), " ", "1".equals(options.get("heads")) ? "head" : "heads");
            default -> "";
        };
    }

    static String initializerDetails(TensorDescriptor descriptor) {
        var type = descriptor.narrowInteger().map(Enum::name).or(() -> descriptor.encodedDataType().map(Enum::name))
                .orElse(descriptor.dataType().name());
        var shape = descriptor.shape().rank() == 0 ? "scalar"
                : Arrays.stream(descriptor.shape().toLongArray()).mapToObj(Long::toString).collect(Collectors.joining(" × "));
        return type.toLowerCase(java.util.Locale.ROOT) + " · " + shape;
    }

    private static String lastExtent(List<TensorDescriptor> ports) {
        if (ports.isEmpty()) return null;
        var shape = ports.getFirst().shape();
        if (!shape.isRanked() || shape.rank() == 0) return null;
        var extent = shape.dimension(-1);
        return extent.staticSize().isPresent() ? Long.toString(extent.staticSize().getAsLong()) : extent.dynamicSymbol().orElse(null);
    }

    private static String pair(String left, String separator, String right) {
        return left == null || left.isBlank() || right == null || right.isBlank() ? "" : left + separator + right;
    }

    private static String kernel(Map<String, String> options, String prefix, String... names) {
        var recorded = new HashMap<String, String>();
        // Older metadata and pooling carry the kernel fields in the saved configuration record.
        var matcher = KERNEL_FIELDS.matcher(options.getOrDefault("configuration", ""));
        while (matcher.find()) recorded.put(matcher.group(1), matcher.group(2));
        var extents = new ArrayList<String>(names.length);
        for (String name : names) {
            var value = options.getOrDefault(name, recorded.get(name));
            if (value == null || !value.matches("[1-9][0-9]*")) return "";
            extents.add(value);
        }
        return prefix + String.join(" × ", extents);
    }

    record Node(ElkNode geometry, String title, String kind, List<TensorDescriptor> inputs,
                List<TensorDescriptor> outputs, ModelStructure structure, String displayParameters,
                NetworkBlockStyle style, Result contents, int firstOperand, List<String> boundaryNames) {
        ElkPort output(int index) { return geometry.getPorts().get(inputs.size() + index); }
        String name() { return structure == null ? title : structure.attributes().getOrDefault("onnxInitializer", structure.layer().name()); }
        String boundaryName(int index) { return boundaryNames.isEmpty() ? null : boundaryNames.get(index); }
        String portName(boolean output, int index) {
            var boundary = boundaryName(index);
            if (boundary != null) return boundary;
            if (!output) index += firstOperand;
            String role = structure == null ? null : structure.attributes().get("outputRole");
            if (output && index == 0 && role != null) return role;
            if (output && structure != null && structure.anchor().isEmpty() && structure.attributes().containsKey("blockBoundary")
                    && index < structure.children().size()) {
                var declared = structure.children().get(index).attributes().get("outputRole");
                if (declared != null) return declared;
            }
            if (!output && structure != null && (role != null || structure.attributes().containsKey("blockBoundary"))) {
                var inputRole = AuthoredPorts.inputRole(structure, index);
                if (!inputRole.equals("input/" + index)) return inputRole;
            }
            return (output ? "Output " : "Input ") + (index + 1);
        }
        String displayTitle() { return kind.isEmpty() || kind.equals("Group") || style == NetworkBlockStyle.INITIALIZER ? title : kind; }
        String displaySubtitle() {
            if (kind.equals("Group")) return kind;
            return kind.isEmpty() || style == NetworkBlockStyle.INITIALIZER || title.equals(kind) || title.matches("[0-9]+") ? "" : title;
        }
    }

    record Result(ElkNode graph, List<Node> nodes, Set<ElkEdge> annotations, Map<ElkPort, ValueId> authoredOutlets,
                  Map<ValueId, ElkPort> portsByHiddenAlias) {
        ValueId operand(ElkPort outlet, ValueId previous) {
            // If the original operand was hidden behind this outlet, restore the exact boundary value.
            return portsByHiddenAlias.get(previous) == outlet ? previous : authoredOutlets.get(outlet);
        }

        Dimension canvasSize() { return canvasSize(Map.of()); }

        Dimension canvasSize(Map<String, Point> placements) {
            double width = graph.getWidth(), height = graph.getHeight();
            for (var node : nodes) {
                var box = node.geometry();
                var location = placements.get(NetworkCanvas.id(node));
                width = Math.max(width, (location == null ? box.getX() : location.x) + box.getWidth() + PADDING);
                height = Math.max(height, (location == null ? box.getY() : location.y) + box.getHeight() + PADDING);
            }
            return new Dimension((int) Math.ceil(width), (int) Math.ceil(height));
        }
    }
}
