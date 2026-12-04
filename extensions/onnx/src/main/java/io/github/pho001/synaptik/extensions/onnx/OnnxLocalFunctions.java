package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.FunctionProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeDeviceConfigurationProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorShapeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TypeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.UnaryOperator;

/** Inlines model-local functions before tensor lowering, retaining each operator's lexical opset. */
final class OnnxLocalFunctions {
    private static final int MAX_DEPTH = 32;
    private static final String PRIVATE_PREFIX = "__onnx_local_";

    record Expanded(GraphProto graph, Map<NodeProto, Node> nodes, Map<GraphProto, String> graphPaths) {}

    // An alias has no actual operator opset. Its Identity encoding only conveys its two value names.
    record Node(long opset, String path, boolean alias) {}

    private record Key(String domain, String name, String overload) {
        @Override public String toString() {
            return (domain.isEmpty() ? "ai.onnx" : shortName(domain)) + "::" + shortName(name)
                    + (overload.isEmpty() ? "" : "[" + shortName(overload) + "]");
        }
    }

    private record Definition(FunctionProto function, Map<String, Long> opsets, Set<String> attributes) {}
    private record Edge(Key target, String path) {}
    private record Visit(Key key, Iterator<Edge> edges) {}
    private record Lexical(Map<String, Long> opsets, Map<String, Argument> attributes, Map<String, String> symbols) {}
    private record Argument(AttributeProto value, Lexical lexical, View captures) {}
    private record Binding(String name, int index) {}

    // A graph literal sees its author's bindings, as they were before the owning node's outputs.
    private record View(Scope scope, int before) {
        String find(String raw) {
            var local = scope.values.get(raw);
            if (local != null && local.index < before) return local.name;
            return scope.outer == null ? null : scope.outer.find(raw);
        }

        String resolve(String raw, String path) {
            var name = find(raw);
            if (name == null) throw failure(path, "Unknown input or graph output: " + shortName(raw));
            return name;
        }
    }

    private static final class Scope {
        final View outer;
        final Map<String, Binding> values = new HashMap<>();

        Scope(View outer) { this.outer = outer; }

        void put(String raw, String name, int index, String path) {
            if (raw.isEmpty() || values.putIfAbsent(raw, new Binding(name, index)) != null)
                throw failure(path, "Empty or duplicate value definition: " + shortName(raw));
        }
    }

    private final Map<Key, Definition> definitions = new LinkedHashMap<>();
    private final Set<String> occupied = new HashSet<>();
    private final Map<NodeProto, Node> metadata = new IdentityHashMap<>();
    private final Map<GraphProto, String> graphPaths = new IdentityHashMap<>();
    private int serial;
    private int entries;
    private int sourceEntries;

    private final long ir;

    private OnnxLocalFunctions(long ir) { this.ir = ir; }

    static Expanded expand(ModelProto model) {
        var expander = new OnnxLocalFunctions(model.getIrVersion());
        for (var function : model.getFunctionsList()) expander.register(function);
        expander.rejectCycles();
        var graph = model.getGraph();
        var path = graph.getName().isEmpty() ? "graph" : "graph " + shortName(graph.getName());
        Map<String, Long> imports;
        if (expander.ir < 3) {
            check(model.getOpsetImportCount() == 0 && model.getFunctionsCount() == 0, path,
                    "ONNX IR before 3 uses implicit default opset 1 and has no local functions");
            imports = Map.of("", 1L);
        } else imports = opsets(model.getOpsetImportList(), path);
        var lexical = new Lexical(imports, Map.of(), null);
        expander.reserve(graph, 0, path);
        var expanded = expander.graph(graph, lexical, null, false, 0, path);
        // Protobuf nodes compare structurally; equal nodes in different regions need different metadata.
        return new Expanded(expanded, Collections.unmodifiableMap(expander.metadata),
                Collections.unmodifiableMap(expander.graphPaths));
    }

    private void register(FunctionProto function) {
        var key = new Key(domain(function.getDomain()), function.getName(), function.getOverload());
        var path = "function " + key;
        check(!key.name.isEmpty(), path, "Missing function name");
        check(function.getUnknownFields().asMap().isEmpty(), path, "Unsupported ONNX function fields");
        names(function.getInputList(), "formal input", path);
        names(function.getOutputList(), "formal output", path);
        var attrs = names(function.getAttributeList(), "required attribute", path);
        for (var attr : function.getAttributeProtoList()) {
            check(attrs.add(attr.getName()), path, "Duplicate function attribute: " + attr.getName());
            validateLiteral(attr, attributePath(path, attr.getName()));
        }
        var annotations = new HashSet<String>();
        for (var info : function.getValueInfoList()) {
            check(!info.getName().isEmpty() && annotations.add(info.getName()), path,
                    "Empty or duplicate function value annotation: " + info.getName());
        }
        var definition = new Definition(function, opsets(function.getOpsetImportList(), path), attrs);
        check(definitions.putIfAbsent(key, definition) == null, path, "Duplicate model-local function definition");
    }

    private static Set<String> names(List<String> names, String kind, String path) {
        var seen = new HashSet<String>();
        for (var name : names)
            check(!name.isEmpty() && seen.add(name), path, "Empty or duplicate " + kind + ": " + name);
        return seen;
    }

    private void rejectCycles() {
        var dependencies = new LinkedHashMap<Key, List<Edge>>();
        definitions.forEach((key, definition) -> {
            var edges = new LinkedHashMap<Key, Edge>();
            var path = "function " + key;
            inspect(definition.function.getNodeList(), definition, 0, path, edges);
            for (var attr : definition.function.getAttributeProtoList())
                inspectRegions(attr, definition, 0, attributePath(path, attr.getName()), edges);
            dependencies.put(key, List.copyOf(edges.values()));
        });
        var active = new HashSet<Key>();
        var done = new HashSet<Key>();
        var stack = new ArrayDeque<Visit>();
        for (var key : dependencies.keySet()) {
            if (done.contains(key)) continue;
            active.add(key);
            stack.push(new Visit(key, dependencies.get(key).iterator()));
            while (!stack.isEmpty()) {
                var visit = stack.peek();
                if (!visit.edges.hasNext()) {
                    stack.pop();
                    active.remove(visit.key);
                    done.add(visit.key);
                    continue;
                }
                var edge = visit.edges.next();
                check(!active.contains(edge.target), edge.path,
                        "Recursive model-local function reference to " + edge.target);
                if (!done.contains(edge.target)) {
                    active.add(edge.target);
                    stack.push(new Visit(edge.target, dependencies.get(edge.target).iterator()));
                }
            }
        }
    }

    private void inspect(List<NodeProto> nodes, Definition definition, int depth, String path, Map<Key, Edge> edges) {
        depth(depth, path);
        for (int i = 0; i < nodes.size(); i++) {
            var node = nodes.get(i);
            var key = key(node);
            var at = nodePath(path, node, key, i);
            operatorVersion(definition.opsets, key, at);
            if (definitions.containsKey(key)) edges.putIfAbsent(key, new Edge(key, at));
            else check(key.overload.isEmpty(), at, "Unknown model-local function overload: " + key);
            for (var attr : node.getAttributeList()) {
                var attrPath = attributePath(at, attr.getName());
                if (attr.hasRefAttrName()) {
                    validateReference(attr, attrPath);
                    check(definition.attributes.contains(attr.getRefAttrName()), attrPath,
                            "Unbound function attribute reference: " + attr.getRefAttrName());
                }
                inspectRegions(attr, definition, depth, attrPath, edges);
            }
        }
    }

    private void inspectRegions(AttributeProto attr, Definition definition, int depth, String path, Map<Key, Edge> edges) {
        if (attr.hasG()) inspect(attr.getG().getNodeList(), definition, depth + 1, path, edges);
        for (int i = 0; i < attr.getGraphsCount(); i++)
            inspect(attr.getGraphs(i).getNodeList(), definition, depth + 1, path + "[" + i + "]", edges);
    }

    private void reserve(GraphProto graph, int depth, String path) {
        depth(depth, path);
        sourceEntries += graph.getNodeCount() + (depth == 0 ? 0 : 1);
        check(sourceEntries <= Onnx.MAX_NODES, path, "ONNX graph exceeds the 10,000-entry limit across all regions");
        for (var info : graph.getInputList()) reserve(info);
        for (var info : graph.getOutputList()) reserve(info);
        for (var info : graph.getValueInfoList()) reserve(info);
        for (var initializer : graph.getInitializerList()) occupy(initializer.getName());
        for (var initializer : graph.getSparseInitializerList()) occupy(initializer.getValues().getName());
        for (int i = 0; i < graph.getNodeCount(); i++) {
            var node = graph.getNode(i);
            node.getOutputList().forEach(this::occupy);
            for (var attr : node.getAttributeList()) {
                if (attr.hasTp()) type(attr.getTp(), this::occupy);
                for (var type : attr.getTypeProtosList()) type(type, this::occupy);
                if (!attr.hasG() && attr.getGraphsCount() == 0) continue;
                var at = attributePath(nodePath(path, node, key(node), i), attr.getName());
                if (attr.hasG()) reserve(attr.getG(), depth + 1, at);
                for (int graphIndex = 0; graphIndex < attr.getGraphsCount(); graphIndex++)
                    reserve(attr.getGraphs(graphIndex), depth + 1, at + "[" + graphIndex + "]");
            }
        }
    }

    private void reserve(ValueInfoProto info) {
        occupy(info.getName());
        if (info.hasType()) type(info.getType(), this::occupy);
    }

    private String occupy(String name) {
        if (name.startsWith(PRIVATE_PREFIX)) occupied.add(name);
        return name;
    }

    private String fresh() {
        String candidate;
        do candidate = PRIVATE_PREFIX + ++serial;
        while (occupied.contains(candidate));
        return candidate;
    }

    private GraphProto graph(GraphProto source, Lexical lexical, View captures, boolean copied, int depth, String path) {
        depth(depth, path);
        if (depth != 0) spend(1, path);
        if (copied) spend((long) source.getInputCount() + source.getOutputCount() + source.getInitializerCount()
                + source.getSparseInitializerCount() + source.getValueInfoCount() + source.getQuantizationAnnotationCount(), path);
        var scope = new Scope(captures);
        var target = source.toBuilder().clearNode().clearValueInfo();
        for (int i = 0; i < source.getInputCount(); i++) {
            var info = source.getInput(i);
            var name = copied ? fresh() : info.getName();
            scope.put(info.getName(), name, -1, path);
            if (copied) target.setInput(i, info(info, name, lexical));
        }
        var initializers = new HashSet<String>();
        for (int i = 0; i < source.getInitializerCount(); i++) {
            var tensor = source.getInitializer(i);
            var name = initializer(scope, initializers, tensor.getName(), copied, path);
            if (!tensor.getName().equals(name)) target.setInitializer(i, tensor.toBuilder().setName(name));
        }
        for (int i = 0; i < source.getSparseInitializerCount(); i++) {
            var tensor = source.getSparseInitializer(i);
            var values = tensor.getValues();
            var name = initializer(scope, initializers, values.getName(), copied, path);
            if (!values.getName().equals(name)) target.setSparseInitializer(i, tensor.toBuilder()
                    .setValues(values.toBuilder().setName(name)));
        }
        body(source.getNodeList(), target, lexical, scope, Map.of(), copied, depth, path);
        var visible = new View(scope, source.getNodeCount());
        for (int i = 0; i < source.getOutputCount(); i++) {
            var info = source.getOutput(i);
            var rewritten = info(info, requiredValue(info.getName(), visible, path), lexical);
            if (rewritten != info) target.setOutput(i, rewritten);
        }
        for (var info : source.getValueInfoList()) {
            var name = visible.find(info.getName());
            if (copied && name == null) throw failure(path, "Unknown value annotation: " + info.getName());
            if (name == null) target.addValueInfo(info);
            else if (!name.isEmpty()) target.addValueInfo(info(info, name, lexical));
        }
        for (int i = 0; i < source.getQuantizationAnnotationCount(); i++) {
            var annotation = source.getQuantizationAnnotation(i);
            var name = visible.find(annotation.getTensorName());
            var rewritten = annotation.toBuilder();
            if (name != null) rewritten.setTensorName(name);
            for (int j = 0; j < annotation.getQuantParameterTensorNamesCount(); j++) {
                var parameter = annotation.getQuantParameterTensorNames(j);
                var binding = visible.find(parameter.getValue());
                if (binding != null) rewritten.setQuantParameterTensorNames(j, parameter.toBuilder().setValue(binding));
            }
            target.setQuantizationAnnotation(i, rewritten);
        }
        var result = target.build();
        graphPaths.put(result, path);
        return result;
    }

    private String initializer(Scope scope, Set<String> initializers, String raw, boolean copied, String path) {
        check(!raw.isEmpty() && initializers.add(raw), path, "Empty or duplicate initializer: " + raw);
        var input = scope.values.get(raw);
        if (input != null) return input.name;
        var name = copied ? fresh() : raw;
        scope.put(raw, name, -1, path);
        return name;
    }

    private void body(List<NodeProto> nodes, GraphProto.Builder target, Lexical lexical, Scope scope,
                      Map<String, String> preferred, boolean copied, int depth, String path) {
        spend(nodes.size(), path);
        for (int i = 0; i < nodes.size(); i++) {
            var node = nodes.get(i);
            var key = key(node);
            var at = nodePath(path, node, key, i);
            long opset = operatorVersion(lexical.opsets, key, at);
            var visible = new View(scope, i);
            List<String> inputs = node.getInputList();
            for (int j = 0; j < node.getInputCount(); j++) {
                var raw = node.getInput(j);
                if (raw.isEmpty()) continue;
                var name = visible.resolve(raw, at);
                if (!name.equals(raw)) {
                    if (inputs == node.getInputList()) inputs = new ArrayList<>(inputs);
                    inputs.set(j, name);
                }
            }
            List<String> outputs = node.getOutputList();
            for (int j = 0; j < node.getOutputCount(); j++) {
                var raw = node.getOutput(j);
                var name = raw;
                if (!raw.isEmpty()) {
                    name = preferred.get(raw);
                    if (name == null) {
                        // If a later local definition shadows an outer binding, earlier reads must still capture it.
                        boolean shadows = scope.outer != null && scope.outer.find(raw) != null;
                        name = copied || shadows ? fresh() : raw;
                    }
                    scope.put(raw, name, i, at);
                }
                if (!name.equals(raw)) {
                    if (outputs == node.getOutputList()) outputs = new ArrayList<>(outputs);
                    outputs.set(j, name);
                }
            }
            var definition = definitions.get(key);
            if (definition != null) {
                check(node.getUnknownFields().asMap().isEmpty(), at, "Unsupported model-local function call fields");
                call(definition, node, inputs, outputs, target, lexical, visible, depth + 1, at);
                continue;
            }
            if (!key.overload.isEmpty()) throw failure(at, "Unknown model-local function overload: " + key);
            boolean normalize = key.domain.isEmpty() && !node.getDomain().isEmpty();
            NodeProto.Builder rewritten = null;
            if (normalize || inputs != node.getInputList() || outputs != node.getOutputList()) {
                rewritten = node.toBuilder();
                if (normalize) rewritten.clearDomain();
                if (inputs != node.getInputList()) rewritten.clearInput().addAllInput(inputs);
                if (outputs != node.getOutputList()) rewritten.clearOutput().addAllOutput(outputs);
                for (int configuration = 0; configuration < node.getDeviceConfigurationsCount(); configuration++) {
                    var placement = rewritten.getDeviceConfigurationsBuilder(configuration);
                    for (int j = 0; j < placement.getShardingSpecCount(); j++) {
                        var spec = placement.getShardingSpecBuilder(j);
                        String raw = spec.getTensorName();
                        if (raw.isEmpty()) continue;
                        int index = node.getInputList().indexOf(raw);
                        if (index >= 0) spec.setTensorName(inputs.get(index));
                        else if ((index = node.getOutputList().indexOf(raw)) >= 0) spec.setTensorName(outputs.get(index));
                    }
                }
            }
            boolean gradient = OnnxGradient.matches(node);
            for (int j = 0; j < node.getAttributeCount(); j++) {
                var attr = node.getAttribute(j);
                var original = attr;
                if (ir < 3) attr = legacyAttribute(attr, ir, attributePath(at, attr.getName()));
                boolean derivativeNames = gradient && (attr.getName().equals("xs") || attr.getName().equals("zs") || attr.getName().equals("y"));
                if (attr == original && !derivativeNames && !attr.hasRefAttrName() && !attr.hasG() && attr.getGraphsCount() == 0
                        && (lexical.symbols == null || !attr.hasTp() && attr.getTypeProtosCount() == 0)) continue;
                var attrPath = attributePath(at, attr.getName());
                var argument = argument(attr, lexical, visible, attrPath, false);
                var replacement = materialize(attr.getName(), argument, copied || attr.hasRefAttrName(), depth, attrPath);
                if (derivativeNames) replacement = OnnxGradient.resolveNames(replacement, name -> visible.resolve(name, attrPath));
                if (rewritten == null) rewritten = node.toBuilder();
                rewritten.setAttribute(j, replacement);
            }
            // Reused protos still need a distinct identity for every expanded occurrence.
            if (rewritten == null && metadata.containsKey(node)) rewritten = node.toBuilder();
            var resolved = rewritten == null ? node : rewritten.build();
            add(target, resolved, new Node(opset, at, false));
        }
    }


    private void call(Definition definition, NodeProto node, List<String> inputs, List<String> outputs,
                      GraphProto.Builder target, Lexical caller, View visible, int depth, String path) {
        depth(depth, path);
        var function = definition.function;
        check(inputs.size() == function.getInputCount() && outputs.size() == function.getOutputCount(), path,
                "Invalid function call arity: expected " + function.getInputCount() + " inputs and "
                        + function.getOutputCount() + " outputs, got " + inputs.size() + " and " + outputs.size());
        var scope = new Scope(null);
        for (int i = 0; i < inputs.size(); i++) scope.put(function.getInput(i), inputs.get(i), -1, path);
        var preferred = new HashMap<String, String>();
        for (int i = 0; i < outputs.size(); i++) {
            // A discarded result can still be consumed inside the function.
            if (!outputs.get(i).isEmpty()) preferred.put(function.getOutput(i), outputs.get(i));
        }
        var params = new HashMap<String, Argument>();
        var lexical = new Lexical(definition.opsets, params, new HashMap<>());
        for (var attr : node.getAttributeList()) {
            var at = attributePath(path, attr.getName());
            check(definition.attributes.contains(attr.getName()), at, "Unknown function attribute: " + attr.getName());
            check(params.putIfAbsent(attr.getName(), argument(attr, caller, visible, at, true)) == null,
                    at, "Duplicate function argument: " + attr.getName());
        }
        for (var name : function.getAttributeList())
            check(params.containsKey(name), path, "Missing required function attribute: " + name);
        var defaults = new View(scope, 0);
        for (var attr : function.getAttributeProtoList()) {
            var overridden = params.get(attr.getName());
            if (overridden == null) params.put(attr.getName(), new Argument(attr, lexical, defaults));
            else if (overridden.value.getType() != attr.getType())
                throw failure(attributePath(path, attr.getName()),
                        "Function attribute expects " + attr.getType() + ", got " + overridden.value.getType());
        }
        body(function.getNodeList(), target, lexical, scope, preferred, true, depth, path);
        var complete = new View(scope, function.getNodeCount());
        for (int i = 0; i < outputs.size(); i++) {
            var raw = function.getOutput(i);
            var name = outputs.get(i);
            var result = complete.resolve(raw, path);
            if (name.isEmpty() || name.equals(result)) continue;
            check(!result.isEmpty(), path, "Named function output " + raw + " forwards an omitted input");
            spend(1, path);
            add(target, NodeProto.newBuilder().setOpType("Identity").addInput(result).addOutput(name).build(),
                    new Node(0, path + "/output " + raw, true));
        }
        describeCall(node, inputs, outputs, target, path);
        spend(function.getValueInfoCount(), path);
        for (var info : function.getValueInfoList()) {
            var name = complete.resolve(info.getName(), path);
            if (!name.isEmpty()) target.addValueInfo(info(info, preferred.getOrDefault(info.getName(), name), lexical));
        }
    }

    private void describeCall(NodeProto call, List<String> inputs, List<String> outputs, GraphProto.Builder target, String path) {
        if (!OnnxGraphAnnotations.annotated(call)) return;
        var ports = new LinkedHashMap<String, String>();
        for (int i = 0; i < outputs.size(); i++) if (!outputs.get(i).isEmpty()) ports.put(call.getOutput(i), outputs.get(i));
        for (int i = 0; i < inputs.size(); i++) if (!inputs.get(i).isEmpty()) ports.putIfAbsent(call.getInput(i), inputs.get(i));
        check(!ports.isEmpty(), path, "Annotated model-local function call has no named tensor ports");
        var anchor = ports.firstEntry().getValue();
        var aliases = new LinkedHashMap<String, NodeProto.Builder>();
        aliases.put(anchor, callEdge(anchor).setName(call.getName()).setDocString(call.getDocString())
                .addAllMetadataProps(call.getMetadataPropsList()));
        for (var placement : call.getDeviceConfigurationsList()) {
            var allocations = new LinkedHashMap<String, NodeDeviceConfigurationProto.Builder>();
            allocations.put(anchor, placement.toBuilder().clearShardingSpec());
            for (var shard : placement.getShardingSpecList()) {
                var actual = ports.get(shard.getTensorName());
                check(actual != null, path, "Sharding must refer to a named function-call port: " + shard.getTensorName());
                allocations.computeIfAbsent(actual, ignored -> placement.toBuilder().clearShardingSpec())
                        .addShardingSpec(shard.toBuilder().setTensorName(actual));
            }
            allocations.forEach((actual, allocation) ->
                    aliases.computeIfAbsent(actual, this::callEdge).addDeviceConfigurations(allocation));
        }
        // The call has been inlined. These unconsumed, descriptive aliases keep the call-site
        // hints on its original input/output values rather than on arbitrary inlined operators.
        spend(aliases.size(), path);
        for (var alias : aliases.values()) add(target, alias.build(), new Node(0, path + "/call annotation", true));
    }

    private NodeProto.Builder callEdge(String actual) {
        return NodeProto.newBuilder().setOpType("Identity").addInput(actual).addOutput(fresh());
    }

    private static Argument argument(AttributeProto attr, Lexical lexical, View captures, String path, boolean functionCall) {
        if (!attr.hasRefAttrName()) {
            if (functionCall) validateLiteral(attr, path);
            return new Argument(attr, lexical, captures);
        }
        validateReference(attr, path);
        var bound = lexical.attributes.get(attr.getRefAttrName());
        check(bound != null, path, "Unbound function attribute reference: " + attr.getRefAttrName());
        check(bound.value.getType() == attr.getType(), path, "Function attribute reference " + attr.getRefAttrName()
                + " expects " + attr.getType() + ", got " + bound.value.getType());
        return bound;
    }

    private AttributeProto materialize(String name, Argument argument, boolean copied, int depth, String path) {
        var attr = argument.value;
        boolean renameTypes = argument.lexical.symbols != null && (attr.hasTp() || attr.getTypeProtosCount() != 0);
        if (name.equals(attr.getName()) && !attr.hasG() && attr.getGraphsCount() == 0 && !renameTypes) return attr;
        var rewritten = attr.toBuilder();
        if (!name.equals(attr.getName())) rewritten.setName(name);
        if (attr.hasG()) rewritten.setG(graph(attr.getG(), argument.lexical, argument.captures, copied, depth + 1, path));
        for (int i = 0; i < attr.getGraphsCount(); i++)
            rewritten.setGraphs(i, graph(attr.getGraphs(i), argument.lexical, argument.captures, copied,
                    depth + 1, path + "[" + i + "]"));
        if (renameTypes) {
            UnaryOperator<String> rename = raw -> symbol(argument.lexical, raw);
            if (attr.hasTp()) rewritten.setTp(type(attr.getTp(), rename));
            for (int i = 0; i < attr.getTypeProtosCount(); i++)
                rewritten.setTypeProtos(i, type(attr.getTypeProtos(i), rename));
        }
        return rewritten.build();
    }

    private ValueInfoProto info(ValueInfoProto info, String name, Lexical lexical) {
        var annotated = info.getType();
        if (info.hasType() && lexical.symbols != null) annotated = type(annotated, raw -> symbol(lexical, raw));
        if (name.equals(info.getName()) && annotated == info.getType()) return info;
        var rewritten = info.toBuilder().setName(name);
        if (info.hasType()) rewritten.setType(annotated);
        return rewritten.build();
    }

    private String symbol(Lexical lexical, String raw) {
        // Keep malformed symbols intact so normal annotation validation still diagnoses them.
        if (raw.isBlank() || !raw.equals(raw.strip()) || raw.codePoints().anyMatch(Character::isISOControl)) return raw;
        return lexical.symbols.computeIfAbsent(raw, unused -> fresh());
    }

    private static TypeProto type(TypeProto type, UnaryOperator<String> rename) {
        return switch (type.getValueCase()) {
            case TENSOR_TYPE -> {
                var tensor = type.getTensorType();
                var old = tensor.getShape();
                var shape = shape(old, rename);
                yield shape == old ? type : type.toBuilder().setTensorType(tensor.toBuilder().setShape(shape)).build();
            }
            case SPARSE_TENSOR_TYPE -> {
                var tensor = type.getSparseTensorType();
                var old = tensor.getShape();
                var shape = shape(old, rename);
                yield shape == old ? type : type.toBuilder().setSparseTensorType(tensor.toBuilder().setShape(shape)).build();
            }
            case SEQUENCE_TYPE -> {
                var sequence = type.getSequenceType();
                var old = sequence.getElemType();
                var elem = type(old, rename);
                yield elem == old ? type : type.toBuilder().setSequenceType(sequence.toBuilder().setElemType(elem)).build();
            }
            case OPTIONAL_TYPE -> {
                var optional = type.getOptionalType();
                var old = optional.getElemType();
                var elem = type(old, rename);
                yield elem == old ? type : type.toBuilder().setOptionalType(optional.toBuilder().setElemType(elem)).build();
            }
            case MAP_TYPE -> {
                var map = type.getMapType();
                var old = map.getValueType();
                var value = type(old, rename);
                yield value == old ? type : type.toBuilder().setMapType(map.toBuilder().setValueType(value)).build();
            }
            default -> type;
        };
    }

    private static TensorShapeProto shape(TensorShapeProto shape, UnaryOperator<String> rename) {
        TensorShapeProto.Builder rewritten = null;
        for (int i = 0; i < shape.getDimCount(); i++) {
            var dim = shape.getDim(i);
            if (!dim.hasDimParam()) continue;
            var name = rename.apply(dim.getDimParam());
            if (name.equals(dim.getDimParam())) continue;
            if (rewritten == null) rewritten = shape.toBuilder();
            rewritten.setDim(i, dim.toBuilder().setDimParam(name));
        }
        return rewritten == null ? shape : rewritten.build();
    }

    private void add(GraphProto.Builder target, NodeProto node, Node data) {
        target.addNode(node);
        metadata.put(node, data);
    }

    private void spend(long count, String path) {
        // Count visited operators (including calls), aliases, regions and copied declarations.
        check(count <= Onnx.MAX_NODES - entries, path, "ONNX function expansion exceeds the 10,000-entry limit across all regions");
        entries += (int) count;
    }

    private static void depth(int depth, String path) {
        check(depth <= MAX_DEPTH, path, "ONNX function and region nesting exceeds the 32-level limit");
    }

    private static String requiredValue(String raw, View visible, String path) {
        check(!raw.isEmpty(), path, "Unnamed graph output");
        var name = visible.resolve(raw, path);
        check(!name.isEmpty(), path, "Graph output " + raw + " forwards an omitted input");
        return name;
    }

    private static String domain(String domain) { return domain.equals("ai.onnx") ? "" : domain; }

    private static Key key(NodeProto node) { return new Key(domain(node.getDomain()), node.getOpType(), node.getOverload()); }

    private static Map<String, Long> opsets(List<OperatorSetIdProto> imports, String path) {
        var result = new HashMap<String, Long>();
        for (var declaration : imports) {
            var domain = domain(declaration.getDomain());
            long version = declaration.getVersion();
            var label = domain.isEmpty() ? "ai.onnx" : domain;
            check(version > 0, path, "Invalid operator-set version for " + label + ": " + version);
            check(result.putIfAbsent(domain, version) == null, path, "Duplicate operator-set import for " + label);
        }
        return result;
    }

    private static long operatorVersion(Map<String, Long> imports, Key key, String path) {
        check(!key.name.isEmpty(), path, "Missing operator name");
        var version = imports.get(key.domain);
        if (version == null) throw failure(path, "Missing operator-set import for " + (key.domain.isEmpty() ? "ai.onnx" : key.domain));
        return version;
    }

    private static String nodePath(String path, NodeProto node, Key key, int index) {
        var label = node.getName().isEmpty() ? "" : " (" + shortName(node.getName()) + ")";
        return path + "/node #" + index + label + " " + key;
    }

    private static String attributePath(String path, String name) { return path + "/attribute " + shortName(name); }

    // One declaration can be displayed for thousands of inlined occurrences.
    private static String shortName(String name) {
        return name.length() <= 96 ? name : name.substring(0, 96) + "...";
    }

    private static AttributeProto legacyAttribute(AttributeProto attr, long ir, String path) {
        if (attr.hasType()) {
            validateLiteral(attr, path);
            return attr;
        }
        check(ir == 1, path, "ONNX IR 2 requires an attribute type");
        AttributeType type = null;
        for (var descriptor : attr.getAllFields().keySet()) {
            var field = switch (descriptor.getNumber()) {
                case AttributeProto.F_FIELD_NUMBER -> AttributeType.FLOAT;
                case AttributeProto.I_FIELD_NUMBER -> AttributeType.INT;
                case AttributeProto.S_FIELD_NUMBER -> AttributeType.STRING;
                case AttributeProto.T_FIELD_NUMBER -> AttributeType.TENSOR;
                case AttributeProto.G_FIELD_NUMBER -> AttributeType.GRAPH;
                case AttributeProto.FLOATS_FIELD_NUMBER -> AttributeType.FLOATS;
                case AttributeProto.INTS_FIELD_NUMBER -> AttributeType.INTS;
                case AttributeProto.STRINGS_FIELD_NUMBER -> AttributeType.STRINGS;
                case AttributeProto.TENSORS_FIELD_NUMBER -> AttributeType.TENSORS;
                case AttributeProto.GRAPHS_FIELD_NUMBER -> AttributeType.GRAPHS;
                default -> null;
            };
            if (field == null) continue;
            check(type == null, path, "ONNX IR 1 attribute has more than one payload");
            type = field;
        }
        check(type != null, path, "Cannot infer the ONNX IR 1 attribute type from its payload");
        var typed = attr.toBuilder().setType(type).build();
        validateLiteral(typed, path);
        return typed;
    }

    private static void validateLiteral(AttributeProto attr, String path) {
        check(!attr.hasRefAttrName(), path, "Function attribute default must be a literal");
        validatePayload(attr, path, false);
    }

    private static void validateReference(AttributeProto attr, String path) {
        check(!attr.getRefAttrName().isEmpty(), path, "Empty function attribute reference");
        validatePayload(attr, path, true);
    }

    private static void validatePayload(AttributeProto attr, String path, boolean reference) {
        check(!attr.getName().isEmpty(), path, "Missing function attribute name");
        int field = switch (attr.getType()) {
            case FLOAT -> AttributeProto.F_FIELD_NUMBER;
            case INT -> AttributeProto.I_FIELD_NUMBER;
            case STRING -> AttributeProto.S_FIELD_NUMBER;
            case TENSOR -> AttributeProto.T_FIELD_NUMBER;
            case GRAPH -> AttributeProto.G_FIELD_NUMBER;
            case SPARSE_TENSOR -> AttributeProto.SPARSE_TENSOR_FIELD_NUMBER;
            case TYPE_PROTO -> AttributeProto.TP_FIELD_NUMBER;
            case FLOATS -> AttributeProto.FLOATS_FIELD_NUMBER;
            case INTS -> AttributeProto.INTS_FIELD_NUMBER;
            case STRINGS -> AttributeProto.STRINGS_FIELD_NUMBER;
            case TENSORS -> AttributeProto.TENSORS_FIELD_NUMBER;
            case GRAPHS -> AttributeProto.GRAPHS_FIELD_NUMBER;
            case SPARSE_TENSORS -> AttributeProto.SPARSE_TENSORS_FIELD_NUMBER;
            case TYPE_PROTOS -> AttributeProto.TYPE_PROTOS_FIELD_NUMBER;
            default -> 0;
        };
        check(field != 0 && attr.getUnknownFields().asMap().isEmpty(), path, "Invalid function attribute type or fields");
        boolean present = false;
        for (var descriptor : attr.getAllFields().keySet()) {
            switch (descriptor.getNumber()) {
                case AttributeProto.NAME_FIELD_NUMBER, AttributeProto.TYPE_FIELD_NUMBER,
                     AttributeProto.DOC_STRING_FIELD_NUMBER, AttributeProto.REF_ATTR_NAME_FIELD_NUMBER -> { }
                default -> {
                    check(!reference && descriptor.getNumber() == field, path, "Invalid function attribute payload");
                    present = true;
                }
            }
        }
        boolean repeated = switch (attr.getType()) {
            case FLOATS, INTS, STRINGS, TENSORS, GRAPHS, SPARSE_TENSORS, TYPE_PROTOS -> true;
            default -> false;
        };
        check(reference || present || repeated, path, "Missing function attribute payload");
    }

    private static void check(boolean valid, String path, String message) {
        if (!valid) throw failure(path, message);
    }

    private static IllegalArgumentException failure(String path, String message) {
        return new IllegalArgumentException(path + ": " + message);
    }
}
