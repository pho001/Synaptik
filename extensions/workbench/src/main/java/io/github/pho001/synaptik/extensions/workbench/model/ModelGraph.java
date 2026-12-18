package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.Point;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import org.eclipse.elk.core.options.Direction;

final class ModelGraph {
    private static final String FEATURES = "workbench.features/";
    private ModelGraph() {}

    record Source(String reference, String label, TensorDescriptor descriptor) {
        @Override public String toString() { return label; }
    }

    record Insertion(ModelStructure definition, String layer) {}

    enum FeatureKind {
        FIXED("Fixed value"), SYMBOLIC("Symbolic"), WORKFLOW("From workflow");

        private final String label;

        FeatureKind(String label) { this.label = label; }
        @Override public String toString() { return label; }
    }

    record FeatureBinding(FeatureKind kind, String symbol) {}

    static FeatureBinding featureBinding(ModelStructure root, int index) {
        return featureBinding(root.attributes(), index);
    }

    static FeatureBinding featureBinding(Map<String, String> properties, int index) {
        var stored = properties.get(FEATURES + index);
        if (stored == null) return null;
        var parts = stored.split(" ", 2);
        try { return new FeatureBinding(FeatureKind.valueOf(parts[0]), parts.length == 1 ? "" : parts[1]); }
        catch (IllegalArgumentException ignored) { return null; }
    }

    static ModelStructure bindFeatures(ModelStructure root, int index, FeatureBinding binding) {
        var attributes = new LinkedHashMap<>(root.attributes());
        bindFeatures(attributes, index, binding);
        return withAttributes(root, attributes);
    }

    static void bindFeatures(Map<String, String> properties, int index, FeatureBinding binding) {
        if (binding == null) properties.remove(FEATURES + index);
        else properties.put(FEATURES + index, binding.kind().name()
                + (binding.symbol().isBlank() ? "" : " " + binding.symbol()));
    }

    static Direction direction(ModelStructure root) { return ModelLayout.direction(root.attributes()); }

    static Point position(ModelStructure root, String id) { return ModelLayout.position(root.attributes(), id); }

    static ModelStructure place(ModelStructure root, Direction direction, Map<String, Point> positions) {
        var attributes = new LinkedHashMap<>(root.attributes());
        new ModelLayout(direction, positions).write(attributes);
        return withAttributes(root, attributes);
    }

    private static boolean sameDeclarationAttributes(Map<String, String> left, Map<String, String> right) {
        for (var entry : left.entrySet()) {
            if (!ModelLayout.key(entry.getKey()) && !entry.getValue().equals(right.get(entry.getKey()))) return false;
        }
        return true;
    }

    static boolean sameDeclaration(ModelStructure left, ModelStructure right) {
        return left.layer().equals(right.layer()) && left.children().equals(right.children())
                && sameDeclarationAttributes(left.attributes(), right.attributes())
                && sameDeclarationAttributes(right.attributes(), left.attributes());
    }

    static ModelStructure withLayout(ModelStructure root, ModelStructure layout) {
        var attributes = new LinkedHashMap<>(root.attributes());
        attributes.keySet().removeIf(ModelLayout::key);
        for (var entry : layout.attributes().entrySet()) {
            if (ModelLayout.key(entry.getKey())) attributes.put(entry.getKey(), entry.getValue());
        }
        return withAttributes(root, attributes);
    }

    static ModelStructure wired(ModelStructure root) {
        if (root.layer().kind().equals("Wired")) return root;
        if (!root.layer().kind().equals("Sequential") || root.layer().outputs().size() != 1)
            throw new IllegalArgumentException("Connection editing needs a Wired graph or a sequence with one output.");
        var sides = new LinkedHashMap<String, Integer>();
        for (int port = 1; port < root.layer().inputs().size(); port++) {
            String name = root.attributes().get("inputName/" + port);
            if (name != null) sides.put(name, port);
        }
        var children = new ArrayList<ModelStructure>();
        String previous = "in:0";
        for (var layer : root.children()) {
            if (layer.layer().inputs().isEmpty() || layer.layer().outputs().size() != 1)
                throw new IllegalArgumentException("This sequence has a layer with a different port layout.");
            var attributes = new LinkedHashMap<>(layer.attributes());
            attributes.put("input/0", previous);
            for (int port = 1; port < layer.layer().inputs().size(); port++) {
                String key = "input/" + port;
                String alias = layer.attributes().get(key);
                if (alias == null)
                    throw new IllegalArgumentException("This sequence has an implicit input at " + layer.layer().name() + ".");
                int input = sides.computeIfAbsent(alias, ignored -> sides.size() + 1);
                if (input >= root.layer().inputs().size() || !root.layer().inputs().get(input).equals(layer.layer().inputs().get(port)))
                    throw new IllegalArgumentException("Cannot map model input " + alias + ".");
                attributes.put(key, "in:" + input);
            }
            children.add(withAttributes(layer, attributes));
            previous = output(layer.layer().name(), 0);
        }
        if (sides.size() + 1 != root.layer().inputs().size())
            throw new IllegalArgumentException("Some sequence inputs have no explicit binding.");
        var layer = root.layer();
        var attributes = new LinkedHashMap<>(root.attributes());
        attributes.put("output/0", previous);
        return new ModelStructure(new LayerInfo(layer.name(), "Wired", layer.inputs(), layer.outputs(), layer.stateNames()), children, attributes);
    }

    static ModelStructure layer(ModelStructure root, String name) {
        return root.children().stream().filter(child -> child.layer().name().equals(name)).findFirst().orElseThrow();
    }

    static String output(String layer, int index) { return layer == null ? "in:" + index : "out:" + index + ":" + layer; }

    static String input(ModelStructure root, String layer, int index) {
        return layer == null ? root.attributes().get("output/" + index) : layer(root, layer).attributes().get("input/" + index);
    }

    static List<Source> sources(ModelStructure root) {
        var sources = new ArrayList<Source>();
        for (int i = 0; i < root.layer().inputs().size(); i++)
            sources.add(new Source(output(null, i), "Model input " + (i + 1), root.layer().inputs().get(i)));
        for (var node : root.children()) {
            var layer = node.layer();
            for (int i = 0; i < layer.outputs().size(); i++)
                sources.add(new Source(output(layer.name(), i), layer.name() + " · output " + (i + 1), layer.outputs().get(i)));
        }
        return sources;
    }

    static ModelStructure connect(ModelStructure root, String layer, int index, String source) {
        if (source != null && sources(root).stream().noneMatch(port -> port.reference().equals(source)))
            throw new IllegalArgumentException("Choose a model input or layer output.");
        var target = layer == null ? root : layer(root, layer);
        var ports = layer == null ? root.layer().outputs() : target.layer().inputs();
        if (index < 0 || index >= ports.size()) throw new IllegalArgumentException("Unknown model port.");
        var attributes = new LinkedHashMap<>(target.attributes());
        var key = (layer == null ? "output/" : "input/") + index;
        if (source == null) attributes.remove(key); else attributes.put(key, source);
        var changed = withAttributes(target, attributes);
        return layer == null ? changed : ordered(replace(root, changed));
    }

    static ModelStructure parameters(ModelStructure root, String layer, Map<String, String> fields) {
        var target = layer(root, layer);
        var attributes = new LinkedHashMap<>(target.attributes());
        attributes.putAll(fields);
        return replace(root, withAttributes(target, attributes));
    }

    static ModelStructure inputShapes(ModelStructure root, List<Shape> shapes) {
        var layer = root.layer();
        if (shapes.size() != layer.inputs().size()) throw new IllegalArgumentException("Keep the number of model inputs.");
        var inputs = new ArrayList<TensorDescriptor>();
        for (int i = 0; i < shapes.size(); i++) inputs.add(layer.inputs().get(i).withShape(shapes.get(i)));
        return new ModelStructure(new LayerInfo(layer.name(), layer.kind(), inputs, layer.outputs(), layer.stateNames()),
                root.children(), root.attributes());
    }

    static Insertion insert(ModelStructure root, String target, int port, ModelLayerCatalog layer) {
        String reference = input(root, target, port);
        if (reference == null) throw new IllegalArgumentException("Connect the destination before inserting a layer.");
        var source = sources(root).stream().filter(candidate -> candidate.reference().equals(reference)).findFirst().orElseThrow();
        var inserted = append(root, layer, source.descriptor());
        var defined = connect(inserted.definition(), inserted.layer(), 0, reference);
        return new Insertion(connect(defined, target, port, output(inserted.layer(), 0)), inserted.layer());
    }

    static Insertion add(ModelStructure root, ModelLayerCatalog layer, TensorDescriptor input) {
        try { return append(root, layer, input); }
        catch (IllegalArgumentException | IllegalStateException error) {
            var fallback = layer.prototypeInput();
            if (fallback.equals(input)) throw error;
            return append(root, layer, fallback);
        }
    }

    private static Insertion append(ModelStructure root, ModelLayerCatalog layer, TensorDescriptor input) {
        String prefix = layer.name().toLowerCase(Locale.ROOT).replace('_', '-');
        var names = root.children().stream().map(child -> child.layer().name()).toList();
        int next = 1;
        while (names.contains(prefix + "-" + next)) next++;
        var precision = PrecisionPolicy.valueOf(root.attributes().getOrDefault("precision", "FLOAT32"));
        var added = layer.create.create(prefix + "-" + next, input, precision);
        var children = new ArrayList<>(root.children());
        children.add(added);
        return new Insertion(new ModelStructure(root.layer(), children, root.attributes()), added.layer().name());
    }

    static ModelStructure remove(ModelStructure root, String layer) {
        var children = root.children().stream().filter(child -> !child.layer().name().equals(layer))
                .map(child -> removeReferences(child, "input/", layer)).toList();
        var changed = removeReferences(root, "output/", layer);
        var attrs = new LinkedHashMap<>(changed.attributes());
        attrs.remove(ModelLayout.POSITION + "layer/" + layer);
        return new ModelStructure(changed.layer(), children, attrs);
    }

    private static ModelStructure removeReferences(ModelStructure node, String prefix, String layer) {
        var attributes = new LinkedHashMap<>(node.attributes());
        attributes.entrySet().removeIf(entry -> entry.getKey().startsWith(prefix) && layer.equals(producer(entry.getValue())));
        return withAttributes(node, attributes);
    }

    private static ModelStructure replace(ModelStructure root, ModelStructure changed) {
        var children = root.children().stream().map(layer -> layer.layer().name().equals(changed.layer().name()) ? changed : layer).toList();
        return new ModelStructure(root.layer(), children, root.attributes());
    }

    private static ModelStructure withAttributes(ModelStructure node, Map<String, String> attributes) {
        return new ModelStructure(node.layer(), node.children(), attributes);
    }

    private static ModelStructure ordered(ModelStructure root) {
        var waiting = new ArrayList<>(root.children());
        var layers = new ArrayList<ModelStructure>();
        var ready = new HashSet<String>();
        while (!waiting.isEmpty()) {
            var next = waiting.stream().filter(layer -> layer.attributes().entrySet().stream()
                    .filter(entry -> entry.getKey().startsWith("input/")).map(Map.Entry::getValue)
                    .map(ModelGraph::producer).allMatch(name -> name == null || ready.contains(name)))
                    .findFirst().orElseThrow(() -> new IllegalArgumentException("This connection would create a cycle."));
            waiting.remove(next);
            layers.add(next);
            ready.add(next.layer().name());
        }
        return new ModelStructure(root.layer(), layers, root.attributes());
    }

    private static String producer(String reference) {
        return reference.startsWith("out:") ? reference.substring(reference.indexOf(':', 4) + 1) : null;
    }
}
