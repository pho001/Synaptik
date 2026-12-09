package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

final class OnnxGroups {
    private static final String KEY = "io.github.pho001.synaptik.workbench.groups.v1";

    record Group(String name, Set<Integer> nodes) {
        Group { nodes = Set.copyOf(nodes); }
    }

    private record Block(ModelStructure structure, Set<Integer> nodes, int depth) {}
    private record Value(String reference, String name, TensorDescriptor descriptor) {}

    private OnnxGroups() {}

    static List<Group> read(ModelProto model, List<Group> defaults) {
        for (var entry : model.getMetadataPropsList()) {
            if (!entry.getKey().equals(KEY)) continue;
            try {
                var groups = new ArrayList<Group>();
                for (String line : entry.getValue().lines().toList()) {
                    String[] parts = line.split("\t", 2);
                    if (parts.length != 2 || !validName(parts[0])) return defaults;
                    var nodes = Arrays.stream(parts[1].split(",")).map(Integer::parseInt).collect(Collectors.toSet());
                    groups.add(new Group(parts[0], nodes));
                }
                return List.copyOf(groups);
            } catch (IllegalArgumentException invalid) {
                return defaults;
            }
        }
        return defaults;
    }

    static void write(ModelProto.Builder model, List<Group> groups) {
        String value = groups.stream().map(group -> group.name() + "\t" + group.nodes().stream().sorted()
                .map(String::valueOf).collect(Collectors.joining(","))).collect(Collectors.joining("\n"));
        for (int i = model.getMetadataPropsCount() - 1; i >= 0; i--)
            if (model.getMetadataProps(i).getKey().equals(KEY)) model.removeMetadataProps(i);
        model.addMetadataProps(StringStringEntryProto.newBuilder().setKey(KEY).setValue(value));
    }

    static boolean validName(String name) {
        return !name.isBlank() && name.length() <= 100 && name.codePoints().noneMatch(Character::isISOControl);
    }

    static Set<Integer> members(List<ModelStructure> blocks) {
        var result = new LinkedHashSet<Integer>();
        var pending = new ArrayDeque<>(blocks);
        while (!pending.isEmpty()) {
            var block = pending.removeFirst();
            String index = block.attributes().get("onnxNode");
            if (index != null) result.add(Integer.parseInt(index));
            pending.addAll(block.children());
        }
        return result;
    }

    static List<Group> insideFirst(List<Group> groups) {
        return groups.stream().sorted(Comparator.comparingInt(group -> group.nodes().size())).toList();
    }

    static ModelStructure layout(ModelStructure root, List<Group> groups) {
        return layout(root, groups, Set.of());
    }

    static ModelStructure layout(ModelStructure root, List<Group> groups, Set<String> resized) {
        if (groups.isEmpty()) return root;
        var blocks = new ArrayList<Block>();
        var names = new HashSet<String>();
        for (var layer : root.children()) {
            names.add(layer.layer().name());
            blocks.add(new Block(layer, members(List.of(layer)), 0));
        }
        for (var group : insideFirst(groups)) {
            if (!names.add(group.name())) throw new IllegalArgumentException("This block name is already in use.");
            var inside = new LinkedHashSet<String>();
            var covered = new HashSet<Integer>();
            var layers = blocks.stream().map(Block::structure).toList();
            int depth = 1;
            for (var block : blocks) {
                if (block.nodes().isEmpty() || !group.nodes().containsAll(block.nodes())) continue;
                inside.add(block.structure().layer().name());
                covered.addAll(block.nodes());
                depth = Math.max(depth, block.depth() + 1);
            }
            // shortcut: bound imported nesting until the canvas can lay out and render nested groups iteratively.
            if (depth > 24) throw new IllegalArgumentException("The graph has too many nested groups.");
            if (inside.isEmpty() || !covered.equals(group.nodes()))
                throw new IllegalArgumentException("Group members must belong to one graph.");
            if (resized.contains(group.name())) {
                var problem = groupingProblem(layers, inside);
                if (problem != null) throw new IllegalArgumentException(group.name() + " · " + problem.message());
            } else {
                var path = blockingPath(layers, inside);
                if (!path.isEmpty()) throw new IllegalArgumentException(group.name()
                        + " would contain a cycle through " + String.join(" → ", path) + ".");
            }
            root = wrap(root, layers, group.name(), inside);
            blocks.removeIf(block -> inside.contains(block.structure().layer().name()));
            var nodesByName = new HashMap<String, Block>();
            for (var block : blocks) nodesByName.put(block.structure().layer().name(), block);
            nodesByName.put(group.name(), new Block(root.children().getFirst(), group.nodes(), depth));
            blocks.clear();
            for (var child : root.children()) {
                var block = nodesByName.get(child.layer().name());
                blocks.add(new Block(child, block.nodes(), block.depth()));
            }
        }
        return root;
    }

    private static Map<String, Set<String>> consumers(List<ModelStructure> layers) {
        var consumers = new LinkedHashMap<String, Set<String>>();
        for (var layer : layers) {
            for (int port = 0; port < layer.layer().inputs().size(); port++) {
                String reference = layer.attributes().get("input/" + port);
                if (reference == null || !reference.startsWith("out:")) continue;
                String[] parts = reference.split(":", 3);
                if (parts.length != 3) continue;
                String source = parts[2];
                consumers.computeIfAbsent(source, ignored -> new LinkedHashSet<>()).add(layer.layer().name());
            }
        }
        return consumers;
    }

    static List<String> blockingPath(List<ModelStructure> layers, Set<String> selected) {
        return blockingPath(consumers(layers), selected);
    }

    static OnnxDocument.GroupingProblem groupingProblem(List<ModelStructure> layers, Set<String> selected) {
        if (selected.size() < 2) return null;
        var consumers = consumers(layers);
        var path = blockingPath(consumers, selected);
        if (!path.isEmpty()) {
            return new OnnxDocument.GroupingProblem(
                    "Cannot group selection. Include the missing blocks on this path: " + String.join(" → ", path) + ".",
                    "Path through " + path.get(1) + " leaves the selection", path, Set.copyOf(path));
        }

        // Connectivity ignores wire direction, but every endpoint must be inside the selection.
        var neighbors = new HashMap<String, Set<String>>();
        for (String source : selected) {
            for (String target : consumers.getOrDefault(source, Set.of())) {
                if (!selected.contains(target)) continue;
                neighbors.computeIfAbsent(source, ignored -> new HashSet<>()).add(target);
                neighbors.computeIfAbsent(target, ignored -> new HashSet<>()).add(source);
            }
        }
        var names = layers.stream().map(block -> block.layer().name()).filter(selected::contains).toList();
        if (names.size() < 2) return null;
        String start = names.getFirst();
        var remaining = new LinkedHashSet<>(names);
        var pending = new ArrayDeque<String>();
        remaining.remove(start);
        pending.add(start);
        while (!pending.isEmpty()) {
            for (String neighbor : neighbors.getOrDefault(pending.removeFirst(), Set.of()))
                if (remaining.remove(neighbor)) pending.add(neighbor);
        }
        if (remaining.isEmpty()) return null;
        return new OnnxDocument.GroupingProblem(
                "Cannot group selection. No connection within the selection between " + start + " and "
                        + remaining.getFirst() + ". Select the connecting blocks or group each branch separately.",
                "Selected blocks are disconnected", List.of(), Set.copyOf(remaining));
    }

    private static List<String> blockingPath(Map<String, Set<String>> consumers, Set<String> selected) {
        var previous = new HashMap<String, String>();
        var pending = new ArrayDeque<String>();
        for (String source : selected) {
            for (String target : consumers.getOrDefault(source, Set.of())) {
                if (!selected.contains(target) && previous.putIfAbsent(target, source) == null)
                    pending.add(target);
            }
        }
        while (!pending.isEmpty()) {
            String source = pending.removeFirst();
            for (String target : consumers.getOrDefault(source, Set.of())) {
                if (selected.contains(target)) {
                    var path = new ArrayList<String>();
                    path.add(target);
                    for (String node = source; node != null; node = previous.get(node)) path.add(node);
                    Collections.reverse(path);
                    return List.copyOf(path);
                }
                if (previous.putIfAbsent(target, source) == null) pending.add(target);
            }
        }
        return List.of();
    }

    private static ModelStructure wrap(ModelStructure parent, List<ModelStructure> layers, String name, Set<String> inside) {
        var available = new HashMap<String, Value>();
        for (int port = 0; port < parent.layer().inputs().size(); port++) {
            String reference = "in:" + port;
            available.put(reference, new Value(reference, parent.attributes().get("inputName/" + port),
                    parent.layer().inputs().get(port)));
        }
        for (var layer : layers) {
            for (int port = 0; port < layer.layer().outputs().size(); port++) {
                String reference = out(layer.layer().name(), port);
                available.put(reference, new Value(reference, layer.attributes().get("outputName/" + port),
                        layer.layer().outputs().get(port)));
            }
        }

        var inputs = new LinkedHashMap<Value, Integer>();
        var outputs = new LinkedHashMap<Value, Integer>();
        var inputTargets = new HashMap<String, String>();
        var outputTargets = new HashMap<String, String>();
        var body = new ArrayList<ModelStructure>();
        var children = new ArrayList<ModelStructure>();
        for (var layer : layers) {
            boolean internal = inside.contains(layer.layer().name());
            var rewritten = remap(layer, "input/", (port, reference) -> {
                if (inside(reference, inside) == internal) return reference;
                var value = available.get(reference);
                if (internal) {
                    inputTargets.merge(reference, inputTarget(layer, port), (a, b) -> "");
                    return "in:" + inputs.computeIfAbsent(value, ignored -> inputs.size());
                }
                outputTargets.merge(reference, inputTarget(layer, port), (a, b) -> "");
                return out(name, outputs.computeIfAbsent(value, ignored -> outputs.size()));
            });
            (internal ? body : children).add(rewritten);
        }

        var root = remap(parent, "output/", (port, reference) -> {
            if (!inside(reference, inside)) return reference;
            outputTargets.put(reference, "");
            return out(name, outputs.computeIfAbsent(available.get(reference), ignored -> outputs.size()));
        });
        var attributes = new LinkedHashMap<String, String>();
        attributes.put("onnxGroup", name);
        ports(attributes, "input", inputs, inputTargets);
        ports(attributes, "output", outputs, outputTargets);
        var layer = new LayerInfo(name, "Group", inputs.keySet().stream().map(Value::descriptor).toList(),
                outputs.keySet().stream().map(Value::descriptor).toList(), List.of());
        children.addFirst(new ModelStructure(layer, body, attributes));
        return new ModelStructure(root.layer(), children, root.attributes());
    }

    private static String inputTarget(ModelStructure layer, String port) {
        var attrs = layer.attributes();
        if (attrs.containsKey("onnxInitializerInput/" + port)) return "";
        String node = attrs.get("onnxNode");
        String input = attrs.get("onnxInput/" + port);
        return node != null && input != null ? node + ":" + input
                : attrs.getOrDefault("onnxInputTarget/" + port, "");
    }

    private static boolean inside(String reference, Set<String> nodes) {
        return reference.startsWith("out:") && nodes.contains(reference.split(":", 3)[2]);
    }

    private static String out(String name, int port) { return "out:" + port + ":" + name; }

    private static void ports(Map<String, String> attributes, String role, Map<Value, Integer> ports, Map<String, String> targets) {
        ports.forEach((value, port) -> {
            attributes.put(role + "/" + port, value.reference());
            if (value.name() != null) attributes.put(role + "Name/" + port, value.name());
            String target = targets.getOrDefault(value.reference(), "");
            if (!target.isEmpty()) attributes.put("onnx" + (role.equals("input") ? "Input" : "Output") + "Target/" + port, target);
        });
    }

    private static ModelStructure remap(ModelStructure layer, String prefix, java.util.function.BinaryOperator<String> remap) {
        var attributes = new LinkedHashMap<>(layer.attributes());
        attributes.replaceAll((key, value) -> key.startsWith(prefix) ? remap.apply(key.substring(prefix.length()), value) : value);
        return new ModelStructure(layer.layer(), layer.children(), attributes);
    }
}
