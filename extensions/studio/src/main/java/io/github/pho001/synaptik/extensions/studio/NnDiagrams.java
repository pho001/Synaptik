package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;

/** One lexical scope at a time: never expands a child or evaluates a model. */
final class NnDiagrams {
    private final StateSchema schema;
    private NnDiagrams(StateSchema schema) { this.schema = schema; }
    private final List<MermaidDiagram.Node> nodes = new ArrayList<>();
    private final List<MermaidDiagram.Edge> edges = new ArrayList<>();
    private final Map<Integer, ModelStructure> blocks = new LinkedHashMap<>();

    static MermaidDiagram of(ModelStructure root, boolean showStateLinks) {
        return of(root, showStateLinks, null);
    }

    static MermaidDiagram of(ModelStructure root, boolean showStateLinks, StateSchema schema) {
        return new NnDiagrams(schema).build(root, showStateLinks);
    }

    static MermaidDiagram authoredOutline(ModelStructure root, boolean showStateLinks, StateSchema schema) {
        var diagram = new NnDiagrams(schema);
        if (root.children().isEmpty()) return diagram.build(root, showStateLinks);
        var layer = root.layer();
        boolean blockBoundary = root.attributes().containsKey("blockBoundary");
        int previous = LayerDiagrams.supports(root)
                ? diagram.add(layer.name() + " / internal operations", MermaidDiagram.Shape.BOX,
                        new MermaidDiagram.Computation(layer.kind(), layer.name(),
                                blockBoundary ? "Logical layer equations" : "Logical cell equations", "",
                                blockBoundary ? "Output ports are listed in declaration order."
                                        : "Recurrent output ports are listed in declaration order.", Optional.of(root)))
                : diagram.boundary(layer.name(), layer.outputs());
        for (var child : root.children()) {
            if (blockBoundary && LayerDiagrams.boundaryPort(child)) continue;
            int next = diagram.block(child);
            diagram.edge(previous, next, "declared order", true);
            previous = next;
        }
        if (showStateLinks) diagram.states();
        return new MermaidDiagram("NN: " + layer.name(), "Authored use order, not computation edges.",
                diagram.nodes, diagram.edges);
    }

    private MermaidDiagram build(ModelStructure root, boolean showStateLinks) {
        var layer = root.layer();
        var children = root.children();
        if (layer.kind().equals("Wired")) return wired(root, showStateLinks);
        if (layer.kind().equals("Scan")) {
            var steps = children.stream().filter(child -> !LayerDiagrams.boundaryPort(child)).toList();
            if (steps.size() == 1 && scanBoundary(root, steps.getFirst()))
                return scan(root, steps.getFirst(), showStateLinks);
        }
        int input = add("Scope inputs (" + layer.inputs().size() + ")", MermaidDiagram.Shape.BOX,
                new MermaidDiagram.Boundary(layer.name() + " inputs", layer.inputs()));
        int output = add("Scope outputs (" + layer.outputs().size() + ")", MermaidDiagram.Shape.BOX,
                new MermaidDiagram.Boundary(layer.name() + " outputs", layer.outputs()));
        var ids = new ArrayList<Integer>(Math.min(children.size(), 256));
        for (ModelStructure child : children) ids.add(block(child));
        String semantics = "NN composition / Tab selects a block; g opens its contents.";
        String kind = switch (layer.kind()) {
            case "Conditional" -> children.size() == 3 ? "Conditional" : "Opaque";
            case "While" -> children.size() == 2 && count(root, "carryCount") > 0
                    && count(root, "carryCount") <= layer.inputs().size() ? "While" : "Opaque";
            case "Scan" -> "Opaque";
            case "Residual" -> children.size() == 2 && "0".equals(root.attributes().get("skipInput")) ? "Residual" : "Opaque";
            case "Projection" -> children.size() == 2 && count(root, "outputIndex") >= 0 ? "Projection" : "Opaque";
            default -> layer.kind();
        };
        switch (kind) {
            case "Sequential", "Repeat" -> {
                int previous = input;
                for (int i = 0; i < children.size(); i++) {
                    edge(previous, ids.get(i), layer.kind().equals("Repeat") ? "tuple, step " + i : "primary value");
                    auxiliary(children.get(i), ids.get(i));
                    previous = ids.get(i);
                }
                edge(previous, output, children.isEmpty() ? "identity" : "result");
            }
            case "Conditional" -> {
                int predicate = ids.get(0), yes = ids.get(1), no = ids.get(2);
                int decision = add("Predicate result", MermaidDiagram.Shape.DECISION,
                        new MermaidDiagram.Boundary("predicate scalar BOOL", children.getFirst().layer().outputs()));
                int merge = add("Branch result merge", MermaidDiagram.Shape.BOX,
                        new MermaidDiagram.Boundary("conditional selected branch results", layer.outputs()));
                edge(input, predicate, "predicate inputs");
                edge(predicate, decision, "scalar BOOL");
                edge(input, yes, "branch inputs");
                edge(input, no, "branch inputs");
                edge(decision, yes, "true route");
                edge(decision, no, "false route");
                edge(yes, merge, "true results");
                edge(no, merge, "false results");
                edge(merge, output, "selected results");
            }
            case "While" -> {
                int condition = ids.get(0), body = ids.get(1);
                int carryCount = count(root, "carryCount");
                var descriptors = layer.inputs().subList(0, carryCount);
                int carry = add("Current carry (" + carryCount + ")", MermaidDiagram.Shape.BOX,
                        new MermaidDiagram.Boundary("while current carry", descriptors));
                int next = add("Next carry (" + carryCount + ")", MermaidDiagram.Shape.BOX,
                        new MermaidDiagram.Boundary("while next carry", descriptors));
                int decision = add("Condition result", MermaidDiagram.Shape.DECISION,
                        new MermaidDiagram.Boundary("while condition scalar BOOL", children.getFirst().layer().outputs()));
                edge(input, carry, "initial carry");
                edge(carry, condition, "current carry");
                edge(condition, decision, "scalar BOOL");
                edge(carry, body, "current carry");
                if (carryCount < layer.inputs().size()) {
                    edge(input, condition, "read-only invariants");
                    edge(input, body, "read-only invariants");
                }
                edge(decision, body, "true: execute body");
                edge(body, next, "next carry");
                edge(next, carry, "iteration feedback");
                edge(carry, output, "final carry");
                edge(decision, output, "false: exit, including zero iterations");
            }
            case "Residual" -> {
                edge(input, ids.get(0), "block inputs");
                edge(ids.get(0), ids.get(1), "block result");
                edge(input, ids.get(1), "skip input 0");
                edge(ids.get(1), output, "sum");
            }
            case "Projection" -> {
                edge(input, ids.get(0), "block inputs");
                edge(ids.get(0), ids.get(1), "result tuple");
                edge(ids.get(1), output, "selected output " + count(root, "outputIndex"));
            }
            default -> {
                int scope = block(root);
                edge(input, scope, "opaque inputs");
                edge(scope, output, "opaque outputs");
                for (int child : ids) edge(scope, child, "declared containment only", true);
                semantics += " Opaque/custom scope: child containment does not imply dataflow.";
            }
        }
        if (showStateLinks) states();
        return new MermaidDiagram("NN: " + layer.name() + " (" + layer.kind() + ")", semantics, nodes, edges);
    }

    private MermaidDiagram wired(ModelStructure root, boolean showStateLinks) {
        var model = root.layer();
        var inputIds = new ArrayList<Integer>();
        for (int i = 0; i < model.inputs().size(); i++)
            inputIds.add(add("Input " + i, MermaidDiagram.Shape.BOX,
                    new MermaidDiagram.Boundary("Input " + i, List.of(model.inputs().get(i)))));
        var childIds = new LinkedHashMap<String, Integer>();
        String prefix = model.name().contains("/") ? model.name().substring(0, model.name().lastIndexOf('/') + 1) : "";
        for (var child : root.children()) {
            int destination = block(child);
            for (int port = 0; port < child.layer().inputs().size(); port++) {
                String label = ModelDetails.inputLabel(child.layer().kind(), port).toLowerCase(java.util.Locale.ROOT);
                wire(child.attributes().get("input/" + port), inputIds, childIds, destination, label);
            }
            String name = child.layer().name();
            childIds.put(name.startsWith(prefix) ? name.substring(prefix.length()) : name, destination);
        }
        for (int i = 0; i < model.outputs().size(); i++) {
            int destination = boundary("Output " + i, List.of(model.outputs().get(i)));
            wire(root.attributes().get("output/" + i), inputIds, childIds, destination, "output " + i);
        }
        if (showStateLinks) states();
        return new MermaidDiagram("NN: " + model.name(), "Declared input and output connections.", nodes, edges);
    }

    private void wire(String reference, List<Integer> inputs, Map<String, Integer> children, int destination, String label) {
        if (reference == null) return;
        try {
            if (reference.startsWith("in:")) {
                int port = Integer.parseInt(reference.substring(3));
                if (port >= 0 && port < inputs.size()) edge(inputs.get(port), destination, label);
            } else if (reference.startsWith("out:")) {
                int split = reference.indexOf(':', 4);
                if (split < 0) return;
                Integer source = children.get(reference.substring(split + 1));
                int port = Integer.parseInt(reference.substring(4, split));
                if (source != null && port >= 0) {
                    if (edges.size() >= 1024) throw new IllegalArgumentException("NN scope exceeds 1024 edges");
                    edges.add(new MermaidDiagram.Edge(source, destination, label, false, false, port));
                }
            }
        } catch (NumberFormatException ignored) {
            // An unrecognized route does not establish a connection.
        }
    }

    private static boolean scanBoundary(ModelStructure root, ModelStructure step) {
        int carry = count(root, "carryCount"), sequences = count(root, "sequenceCount");
        return carry >= 0 && sequences > 0
                && carry <= root.layer().inputs().size() - sequences
                && step.layer().inputs().size() == root.layer().inputs().size()
                && step.layer().outputs().size() == root.layer().outputs().size()
                && carry <= root.layer().outputs().size();
    }

    private MermaidDiagram scan(ModelStructure root, ModelStructure child, boolean showStateLinks) {
        var layer = root.layer();
        int carries = count(root, "carryCount"), sequences = count(root, "sequenceCount");
        var info = RecurrentInfo.of(root).orElseThrow();
        boolean empty = info.count().equals("0");
        boolean positive = info.count().matches("[0-9]+") && !empty;
        var carryInputs = layer.inputs().subList(0, carries);
        int sequence = boundary("Sequence (" + info.count() + " steps)", layer.inputs().subList(carries, carries + sequences));
        int initial = carries == 0 ? -1 : boundary("Initial state", carryInputs);
        int step = block(child, empty ? "not executed (empty sequence)" : "one time step");
        int result = carries == 0 ? -1 : boundary("Final state", layer.outputs().subList(0, carries));
        if (empty) {
            if (carries > 0) edge(initial, result, "initial carry: zero time steps");
        } else {
            int slice = boundary("Sequence slice at t", child.layer().inputs().subList(carries, carries + sequences));
            edge(sequence, slice, "one slice along sequenceAxis " + root.attributes().get("sequenceAxis"));
            edge(slice, step, "sequence slice");
            if (carries > 0) {
                int current = boundary("Current state", carryInputs);
                int next = boundary("Next state", child.layer().outputs().subList(0, carries));
                edge(initial, current, "initial carry");
                edge(current, step, "current carry");
                edge(step, next, "next carry");
                if (!info.count().equals("1")) edges.add(new MermaidDiagram.Edge(next, current, "next iteration", false, true));
                edge(next, result, "final carry after last time step");
                if (!positive) {
                    int zero = boundary("If sequence is empty", carryInputs);
                    edge(initial, zero, "initial carry: empty sequence");
                    edge(zero, result, "final carry: zero time steps");
                }
            }
            if (carries + sequences < layer.inputs().size()) {
                int invariants = boundary("Shared inputs (every step)", layer.inputs().subList(carries + sequences, layer.inputs().size()));
                edge(invariants, step, "read-only invariants");
            }
        }
        if (carries < layer.outputs().size()) {
            int emissions = boundary(empty ? "Empty output sequence" : "Stacked outputs (all steps)",
                    layer.outputs().subList(carries, layer.outputs().size()));
            edge(empty ? sequence : step, emissions, empty ? "empty emissions" : "time-major emissions");
        }
        if (showStateLinks) states();
        String direction = Boolean.parseBoolean(root.attributes().get("reverse")) ? "reverse" : "forward";
        String note = "Scan / " + info.cardLine() + " / " + direction + " / sequence axis " + root.attributes().get("sequenceAxis")
                + (empty ? ". No body execution; initial state is the result."
                        : carries > 0 ? ". Side loop: state for next step. Final state: after last step."
                                : ". One body execution per sequence slice.");
        return new MermaidDiagram("NN: " + layer.name() + " (Scan)", note, nodes, edges);
    }

    private int boundary(String name, List<TensorDescriptor> descriptors) {
        return add(name, MermaidDiagram.Shape.BOX, new MermaidDiagram.Boundary(name, descriptors));
    }

    private void auxiliary(ModelStructure child, int destination) {
        for (int port = 1; port < child.layer().inputs().size(); port++) {
            String name = child.attributes().get("input/" + port);
            if (name == null) continue; // Only explicit builder input bindings prove named side routes.
            int source = add("Declared auxiliary input: " + name, MermaidDiagram.Shape.BOX,
                    new MermaidDiagram.Boundary("declared input " + name + " to " + child.layer().name()
                            + " input " + port, List.of(child.layer().inputs().get(port))));
            edge(source, destination, "input " + port);
        }
    }

    private void states() {
        var canonical = new LinkedHashMap<String, Integer>();
        for (var block : blocks.entrySet()) {
            for (String name : new LinkedHashSet<>(block.getValue().layer().stateNames())) {
                Integer state = canonical.get(name);
                if (state == null) {
                    state = add("State: " + name, MermaidDiagram.Shape.BOX, new MermaidDiagram.State(name));
                    canonical.put(name, state);
                }
                edge(state, block.getKey(), "declared state reference", true);
            }
        }
    }

    private int block(ModelStructure structure) {
        return block(structure, "");
    }

    private int block(ModelStructure structure, String caption) {
        if (structure.layer().kind().equals("Repeat") && caption.isEmpty())
            caption = "×" + structure.attributes().getOrDefault("count", Integer.toString(structure.children().size()))
                    + ("shared".equals(structure.attributes().get("sharing")) ? " · shared weights" : " · independent weights");
        int id = add(structure.layer().name() + " : " + structure.layer().kind(), MermaidDiagram.Shape.BOX,
                new MermaidDiagram.Block(structure, schema == null ? List.of() : structure.layer().stateNames().stream()
                        .distinct().map(schema::entry).toList(), caption));
        blocks.put(id, structure);
        return id;
    }

    private int add(String label, MermaidDiagram.Shape shape, MermaidDiagram.Target target) {
        if (nodes.size() >= 256)
            throw new IllegalArgumentException("NN scope exceeds 256 boxes; select a smaller child scope in the NN tree.");
        int id = nodes.size();
        nodes.add(new MermaidDiagram.Node(label, shape, target));
        return id;
    }

    private void edge(int from, int to, String label) { edge(from, to, label, false); }

    private void edge(int from, int to, String label, boolean dotted) {
        if (edges.size() >= 1024)
            throw new IllegalArgumentException("NN scope exceeds 1024 edges; select a smaller child scope in the NN tree.");
        edges.add(new MermaidDiagram.Edge(from, to, label, dotted));
    }

    private static int count(ModelStructure scope, String attribute) {
        try { return Integer.parseInt(scope.attributes().get(attribute)); }
        catch (NumberFormatException ignored) { return -1; }
    }
}
