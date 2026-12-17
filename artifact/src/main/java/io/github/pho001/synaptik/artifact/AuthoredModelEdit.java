package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.function.UnaryOperator;

/** Keeps NN metadata aligned with the actual graph on either side of an edit. */
final class AuthoredModelEdit {
    private AuthoredModelEdit() {}

    record Use(ModelStructure declaration, GraphNode node) {
        List<RegionStep> region() { return declaration.anchor().orElseThrow().region(); }
    }

    static Use find(Model.Source source, UUID id) {
        return find(source, declaration(source, id));
    }

    private static Use find(Model.Source source, ModelStructure use) {
        var anchor = use.anchor().orElseThrow(() -> new IllegalArgumentException("Use has no graph result: " + use.layer().name()));
        var graph = region(source.graph(), anchor.region());
        for (var node : graph.nodes())
            if (node.outputs().contains(anchor.result())) return new Use(use, node);
        throw new IllegalArgumentException("Use has no editable producer: " + use.layer().name());
    }

    static ModelStructure declaration(Model.Source source, UUID id) {
        Objects.requireNonNull(id, "use ID");
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(source.structure());
        while (!pending.isEmpty()) {
            var use = pending.removeFirst();
            if (use.useId().filter(id::equals).isPresent()) return use;
            pending.addAll(use.children());
        }
        throw new IllegalArgumentException("Unknown authored use: " + id);
    }

    static ModelStructure editUse(ModelStructure tree, UUID id, UnaryOperator<ModelStructure> change) {
        if (tree.useId().filter(id::equals).isPresent()) return change.apply(tree);
        for (int i = 0; i < tree.children().size(); i++) {
            var child = tree.children().get(i);
            var revised = editUse(child, id, change);
            if (revised != child) {
                var children = new ArrayList<>(tree.children());
                children.set(i, revised);
                return new ModelStructure(tree.layer(), children, tree.attributes(), tree.useId(), tree.stateUses(), tree.anchor());
            }
        }
        return tree;
    }

    static String mergeOperation(ModelStructure use) {
        String operation = use.attributes().getOrDefault("operation", "");
        return operation.equals(use.layer().kind()) ? operation : "";
    }

    static void validateChangedInputs(ModelStructure use, Graph graph, List<ValueId> inlets, List<TensorDescriptor> inputs) {
        if (use.layer().kind().equals("LastTimeStep")) {
            var shape = inputs.getFirst().shape();
            if (!shape.isRanked() || shape.rank() != 3 || shape.dimension(0).staticSize().orElse(0) <= 0)
                throw new IllegalArgumentException("LastTimeStep requires a time-major input with a positive static time extent at "
                        + use.layer().name());
        }
        if (recurrentBoundary(use)) {
            var original = use.layer().inputs();
            for (int i = 0; i < original.size(); i++) {
                if (!original.get(i).hasSameElementType(inputs.get(i)))
                    throw new IllegalArgumentException("Cannot change the input dtype of recurrence " + use.layer().name());
            }
            var before = original.getFirst().shape();
            var after = inputs.getFirst().shape();
            if (!after.isRanked() || after.rank() != 3 || after.dimension(0).staticSize().orElse(0) <= 0
                    || after.dimension(1).staticSize().orElse(0) <= 0 || after.dimension(2).staticSize().orElse(0) <= 0)
                throw new IllegalArgumentException("Recurrence requires positive static time, batch and feature extents at "
                        + use.layer().name());
            boolean sameTime = before.dimension(0).equals(after.dimension(0));
            if (Boolean.parseBoolean(use.attributes().get("lengthAware"))) {
                if (!sameTime || !before.dimension(1).equals(after.dimension(1)))
                    validateSharedLengths(graph, inlets.get(1), after, use.layer().name());
            } else if (!sameTime) {
                throw new IllegalArgumentException("Cannot change the time extent of FULL recurrence " + use.layer().name());
            }
        }
        var operation = mergeOperation(use);
        if (("ADD".equals(operation) || "MULTIPLY".equals(operation) || "STACK".equals(operation))
                && inputs.stream().anyMatch(input -> !input.equals(inputs.getFirst())))
            throw new IllegalArgumentException("Merge inputs must have exactly equal descriptors at " + use.layer().name());
    }

    private static void validateSharedLengths(Graph graph, ValueId lengths, Shape shape, String name) {
        for (var node : graph.nodes()) {
            if (!(node.operation() instanceof GraphOperation.Primitive primitive)
                    || !(primitive.operation() instanceof StructuredOperation.Rnn
                        || primitive.operation() instanceof StructuredOperation.Gru
                        || primitive.operation() instanceof StructuredOperation.Lstm)
                    || !node.inputs().get(1).equals(lengths)) continue;
            var sibling = graph.value(node.inputs().getFirst()).descriptor().shape();
            if (!shape.dimension(0).equals(sibling.dimension(0)) || !shape.dimension(1).equals(sibling.dimension(1)))
                throw new IllegalArgumentException("Recurrent uses that share lengths must share time and batch extents at " + name);
        }
    }

    private static boolean recurrentBoundary(ModelStructure use) {
        return "sequence".equals(use.attributes().get("outputRole"));
    }

    static Model.Source withStructure(Model.Source source, ModelStructure structure) {
        return new Model.Source(source.computation(), structure, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());
    }

    static Graph region(Graph graph, List<RegionStep> path) {
        for (var step : path) graph = branch(graph, step).graph();
        return graph;
    }

    static Model.Source selectRepeatOutput(Model.Source source, ModelStructure projection, int outputIndex) {
        if (!projection.layer().kind().equals("Projection") || projection.children().isEmpty()
                || !zeroSharedRepeat(projection.children().getFirst()))
            throw new IllegalArgumentException("Expected a Projection of an authored zero-iteration shared Repeat");
        var ports = projection.children().getFirst().children();
        if (outputIndex < 0 || outputIndex >= ports.size())
            throw new IllegalArgumentException("Repeat output index is outside the port range: " + outputIndex);

        var use = find(source, projection);
        var port = ports.get(outputIndex);
        String index = Integer.toString(outputIndex);
        if (!port.layer().kind().equals("RepeatPort") || !index.equals(port.attributes().get("outputIndex")))
            throw new IllegalArgumentException("Expected RepeatPort at output index " + index);
        var target = find(source, port);
        if (!target.region().equals(use.region()))
            throw new IllegalArgumentException("RepeatPort belongs to a different region");
        if (!(use.node().operation() instanceof GraphOperation.Alias) || use.node().inputs().size() != 1
                || !(target.node().operation() instanceof GraphOperation.Alias) || target.node().inputs().size() != 1)
            throw new IllegalArgumentException("Projection and RepeatPort must each have one Alias operand");
        var result = port.anchor().orElseThrow().result();
        if (use.node().inputs().getFirst().equals(result) && index.equals(projection.attributes().get("outputIndex")))
            return source;

        var attributes = new HashMap<>(projection.attributes());
        attributes.put("outputIndex", index);
        var tree = editUse(source.structure(), projection.useId().orElseThrow(),
                current -> new ModelStructure(current.layer(), current.children(), attributes,
                        current.useId(), current.stateUses(), current.anchor()));
        return replace(source, tree, use, use.node().operation(), List.of(result));
    }

    static boolean zeroSharedRepeat(ModelStructure use) {
        return use.layer().kind().equals("Repeat") && "0".equals(use.attributes().get("count"))
                && "shared".equals(use.attributes().get("sharing"));
    }

    static Model.Source replace(Model.Source source, Use use, GraphOperation operation, List<ValueId> inputs) {
        return replace(source, source.structure(), use, operation, inputs);
    }

    private static Model.Source replace(Model.Source source, ModelStructure tree, Use use,
                                        GraphOperation operation, List<ValueId> inputs) {
        requireUniqueAnchor(source.structure(), use.declaration());
        var edit = rewrite(source.graph(), use.region(), 0, use.node(), operation, inputs);
        var graph = edit.result().graph();
        var original = source.computation();
        var publications = original.graph().forwardOutputs();
        var computation = new StatefulGraph(new CapturedGraph(graph, publications, List.of()), original.schema(),
                original.bindings(), original.forwardOutputCount());
        var retyped = new HashSet<TensorDescriptor>();
        collectRetyped(source.graph(), graph, edit, retyped);
        var structure = remap(tree, source.graph(), graph, edit, new IdentityHashMap<>(), retyped, true);
        var publicResults = descriptors(graph, publications.subList(0, original.forwardOutputCount()));
        var root = structure.layer();
        var publicInputs = source.structure().layer().inputs();
        if (!root.inputs().equals(publicInputs) || !root.outputs().equals(publicResults)) {
            structure = new ModelStructure(new LayerInfo(root.name(), root.kind(), publicInputs, publicResults,
                    root.stateNames()), structure.children(), structure.attributes(), structure.useId(), structure.stateUses(), structure.anchor());
        }
        return new Model.Source(computation, structure, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());
    }

    private static void requireUniqueAnchor(ModelStructure scope, ModelStructure use) {
        if (scope != use && scope.anchor().equals(use.anchor()))
            throw new IllegalArgumentException("The graph result is also anchored at " + scope.layer().name());
        for (var child : scope.children()) requireUniqueAnchor(child, use);
    }

    private record ScopeEdit(GraphEdit.Result result, RegionStep step, ScopeEdit child) {}

    private static ScopeEdit rewrite(Graph graph, List<RegionStep> path, int depth, GraphNode node,
                                     GraphOperation operation, List<ValueId> inputs) {
        if (depth == path.size()) return new ScopeEdit(GraphEdit.replace(graph, node.id(), operation, inputs), null, null);
        var step = path.get(depth);
        var owner = graph.node(step.enclosingNode());
        var conditional = (GraphOperation.If) owner.operation();
        var original = branch(graph, step);
        var child = rewrite(original.graph(), path, depth + 1, node, operation, inputs);
        var next = new GraphRegion(child.result().graph(), original.results(), original.residuals());
        var replacement = yes(step) ? new GraphOperation.If(next, conditional.whenFalse())
                : new GraphOperation.If(conditional.whenTrue(), next);
        return new ScopeEdit(GraphEdit.replace(graph, owner.id(), replacement, owner.inputs()), step, child);
    }

    private static ModelStructure remap(ModelStructure use, Graph before, Graph graph, ScopeEdit edit,
                                        Map<Graph, AuthoredPorts> ports, Set<TensorDescriptor> retyped, boolean root) {
        var children = new ArrayList<ModelStructure>(use.children().size());
        boolean changed = false;
        for (var child : use.children()) {
            var next = remap(child, before, graph, edit, ports, retyped, false);
            children.add(next);
            changed |= child != next;
        }
        var anchor = use.anchor();
        var layer = use.layer();
        if (anchor.isPresent()) {
            var original = anchor.orElseThrow();
            var region = graph;
            var prior = before;
            var mapping = edit;
            var path = new ArrayList<RegionStep>(original.region().size());
            for (var step : original.region()) {
                var next = mapping == null ? step : new RegionStep(mapping.result().node(step.enclosingNode()), step.regionName());
                region = branch(region, next).graph();
                prior = branch(prior, step).graph();
                path.add(next);
                mapping = mapping != null && step.equals(mapping.step()) ? mapping.child() : null;
            }
            var result = mapping == null ? original.result() : mapping.result().value(original.result());
            var next = new Anchor(path, result);
            // A retyped recurrent input can outgrow its original autocast chain. Its logical
            // inlets still refer to the same ValueIds, since the recurrence itself cannot be reconnected.
            var inletGraph = recurrentBoundary(use) ? prior : region;
            var operands = ports.computeIfAbsent(inletGraph, AuthoredPorts::new).inputs(use);
            List<TensorDescriptor> inputs;
            if (operands.isEmpty() && !layer.inputs().isEmpty()) {
                if (layer.inputs().stream().anyMatch(retyped::contains)
                        && couldRetypeUnknownInputs(prior, region, original.result(), layer.inputs()))
                    throw new IllegalArgumentException("Cannot verify the changed input shapes of " + layer.kind() + " use " + layer.name());
                inputs = layer.inputs();
            } else {
                inputs = descriptors(region, operands);
            }
            if (layer.kind().equals("Opaque") && !inputs.equals(layer.inputs()))
                throw new IllegalArgumentException("Cannot verify the changed input shapes of Opaque use " + layer.name());
            if (!inputs.equals(layer.inputs())) validateChangedInputs(use, region, operands, inputs);
            var outputs = List.of(region.value(result).descriptor());
            if (!inputs.equals(layer.inputs()) || !outputs.equals(layer.outputs())) {
                layer = new LayerInfo(layer.name(), layer.kind(), inputs, outputs, layer.stateNames());
                changed = true;
            }
            if (!next.equals(original)) {
                anchor = Optional.of(next);
                changed = true;
            }
        } else if (!root && zeroSharedRepeat(use)) {
            if (changed) layer = new LayerInfo(layer.name(), layer.kind(),
                    children.stream().map(port -> port.layer().inputs().getFirst()).toList(),
                    children.stream().map(port -> port.layer().outputs().getFirst()).toList(), layer.stateNames());
        } else if (!root && !retyped.isEmpty()) {
            var next = unanchoredLayer(use, children, retyped);
            changed |= next != layer;
            layer = next;
        }
        return changed ? new ModelStructure(layer, children, use.attributes(), use.useId(), use.stateUses(), anchor) : use;
    }

    private static LayerInfo unanchoredLayer(ModelStructure use, List<ModelStructure> children, Set<TensorDescriptor> retyped) {
        var layer = use.layer();
        if (layer.inputs().stream().noneMatch(retyped::contains)) {
            if (layer.outputs().stream().noneMatch(retyped::contains)) return layer;
            // An authored Concat fork's result is its explicit merge child, not a reconstruction of its branches.
            if (layer.kind().equals("Merging") && !children.isEmpty()) {
                var merge = use.children().getLast();
                if (merge.anchor().isPresent() && merge.layer().kind().equalsIgnoreCase("concat")
                        && merge.layer().outputs().equals(layer.outputs())) {
                    var outputs = children.getLast().layer().outputs();
                    return outputs.equals(layer.outputs()) ? layer
                            : new LayerInfo(layer.name(), layer.kind(), layer.inputs(), outputs, layer.stateNames());
                }
            }
        }
        throw new IllegalArgumentException("Cannot verify the changed port shapes of unanchored use " + layer.name());
    }

    private static void collectRetyped(Graph before, Graph after, ScopeEdit edit, Set<TensorDescriptor> retyped) {
        if (before == after) return;
        for (var value : before.values())
            if (!value.descriptor().equals(after.value(value.id()).descriptor())) retyped.add(value.descriptor());
        for (var node : before.nodes()) {
            if (!(node.operation() instanceof GraphOperation.If original)) continue;
            var id = edit == null ? node.id() : edit.result().node(node.id());
            var next = (GraphOperation.If) after.node(id).operation();
            var step = edit == null ? null : edit.step();
            var child = step != null && step.enclosingNode().equals(node.id()) ? edit.child() : null;
            collectRetyped(original.whenTrue().graph(), next.whenTrue().graph(), child != null && yes(step) ? child : null, retyped);
            collectRetyped(original.whenFalse().graph(), next.whenFalse().graph(), child != null && !yes(step) ? child : null, retyped);
        }
    }

    private static boolean couldRetypeUnknownInputs(Graph before, Graph after, ValueId boundary, List<TensorDescriptor> inputs) {
        if (before.values().equals(after.values())) return false;
        // An opaque callback or a branch may only anchor its result. Do not invent a data inlet.
        // Changes downstream of that result cannot affect its input boundary.
        var downstream = new BitSet();
        downstream.set(boundary.value());
        for (var input : before.inputs()) if (changedCandidate(before, after, input, inputs)) return true;
        for (var node : before.nodes()) {
            boolean followsBoundary = node.inputs().stream().anyMatch(value -> downstream.get(value.value()));
            for (var result : node.outputs()) {
                if (followsBoundary) downstream.set(result.value());
                else if (!downstream.get(result.value()) && changedCandidate(before, after, result, inputs)) return true;
            }
        }
        return false;
    }

    private static boolean changedCandidate(Graph before, Graph after, ValueId value, List<TensorDescriptor> inputs) {
        var prior = before.value(value).descriptor();
        return !prior.equals(after.value(value).descriptor()) && inputs.contains(prior);
    }

    private static boolean yes(RegionStep step) { return step.regionName().equals("whenTrue"); }

    private static GraphRegion branch(Graph graph, RegionStep step) {
        var branch = (GraphOperation.If) graph.node(step.enclosingNode()).operation();
        return yes(step) ? branch.whenTrue() : branch.whenFalse();
    }

    private static List<TensorDescriptor> descriptors(Graph graph, List<ValueId> ids) {
        return ids.stream().map(id -> graph.value(id).descriptor()).toList();
    }
}
