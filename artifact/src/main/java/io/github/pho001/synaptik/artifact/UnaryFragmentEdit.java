package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.function.Function;

/** Inserts verified unary recipes and compacts private definitions within one lexical region. */
final class UnaryFragmentEdit {
    private UnaryFragmentEdit() {}

    record Appended(Graph graph, ValueId result) {}

    static Appended append(Graph graph, ValueId input, Graph recipe) {
        return append(graph, List.of(input), recipe);
    }

    static Appended append(Graph graph, List<ValueId> inputs, Graph recipe) {
        var ids = new LocalIds(new ValueId[recipe.values().size()], null);
        var edited = append(graph, inputs, recipe, ids);
        return new Appended(edited, ids.value(recipe.outputs().getFirst()));
    }

    record AppendedUse(Graph graph, ModelStructure use) {}

    static AppendedUse appendUse(Graph graph, ValueId input, Graph recipe, ModelStructure use) {
        var ids = new LocalIds(new ValueId[recipe.values().size()], new NodeId[recipe.nodes().size()]);
        var edited = append(graph, List.of(input), recipe, ids);
        return new AppendedUse(edited, freshUses(remap(use, List.of(), ids), new HashMap<>()));
    }

    private static Graph append(Graph graph, List<ValueId> inputs, Graph recipe, LocalIds ids) {
        var values = new ArrayList<>(graph.values());
        var nodes = new ArrayList<>(graph.nodes());
        for (int i = 0; i < inputs.size(); i++) ids.valueIds()[recipe.inputs().get(i).value()] = inputs.get(i);
        for (var node : recipe.nodes()) {
            var next = append(recipe, node, ids.valueIds(), values, nodes);
            if (ids.nodeIds() != null) ids.nodeIds()[node.id().value()] = next;
        }
        return new Graph(values, nodes, graph.inputs(), graph.outputs());
    }

    static ModelStructure appendFragment(Graph recipe, ModelStructure use, ValueId[] formals,
                                         List<GraphValue> values, List<GraphNode> nodes, Map<UUID, UUID> identities) {
        var owners = new NodeId[recipe.nodes().size()];
        for (var node : recipe.nodes()) owners[node.id().value()] = append(recipe, node, formals, values, nodes);
        return freshUses(remap(use, List.of(), new LocalIds(formals, owners)), identities);
    }

    private static ModelStructure freshUses(ModelStructure use, Map<UUID, UUID> identities) {
        return new ModelStructure(use.layer(), use.children().stream().map(child -> freshUses(child, identities)).toList(),
                use.attributes(), use.useId().map(id -> identities.computeIfAbsent(id, ignored -> UUID.randomUUID())),
                use.stateUses(), use.anchor());
    }

    static Model.Source prune(Model.Source source, List<RegionStep> path, BitSet removed) {
        if (removed.isEmpty()) return source;
        var local = AuthoredModelEdit.region(source.graph(), path);
        // A dormant control-flow history still occupies a physical result slot in its region.
        for (var output : local.outputs()) removed.clear(output.value());
        preserveAnchors(source.structure(), path, removed);
        for (int i = local.nodes().size() - 1; i >= 0; i--) {
            var node = local.nodes().get(i);
            if (!removed.get(node.outputs().getFirst().value()))
                for (var operand : node.inputs()) removed.clear(operand.value());
        }
        if (removed.isEmpty()) return source;
        return publish(source, source.structure(), path, graph -> compact(graph, removed, null, null, null));
    }

    private static void preserveAnchors(ModelStructure use, List<RegionStep> path, BitSet candidates) {
        var anchor = use.anchor().orElse(null);
        if (anchor != null && anchor.region().equals(path)) candidates.clear(anchor.result().value());
        for (var child : use.children()) preserveAnchors(child, path, candidates);
    }

    static Model.Source replace(Model.Source source, ModelStructure tree, Anchor output, ValueId[] mapped,
                                ValueId input, Graph replacement) {
        var removed = new BitSet();
        for (var value : mapped) if (!value.equals(input)) removed.set(value.value());
        return publish(source, tree, output.region(), graph -> compact(graph, removed, output.result(), input, replacement));
    }

    private static Model.Source publish(Model.Source source, ModelStructure tree, List<RegionStep> path,
                                        Function<Graph, Edit> transform) {
        var edit = rewrite(source.graph(), path, 0, transform);
        var original = source.computation();
        var publications = original.graph().forwardOutputs();
        if (path.isEmpty()) publications = edit.ids().values(publications);
        var computation = new StatefulGraph(new CapturedGraph(edit.graph(), publications, List.of()),
                original.schema(), original.bindings(), original.forwardOutputCount());
        return new Model.Source(computation, remap(tree, path, edit.ids()), source.precision(), source.inputs(),
                source.outputNames(), source.modeInputIndex(), source.stateSlots());
    }

    private record Edit(Graph graph, LocalIds ids) {}

    private record LocalIds(ValueId[] valueIds, NodeId[] nodeIds) {
        ValueId value(ValueId old) { return mappedValue(valueIds, old); }

        List<ValueId> values(List<ValueId> old) { return mapValues(valueIds, old); }
    }

    private static Edit rewrite(Graph graph, List<RegionStep> path, int depth, Function<Graph, Edit> transform) {
        if (depth == path.size()) return transform.apply(graph);
        var step = path.get(depth);
        var owner = graph.node(step.enclosingNode());
        var body = owner.operation().region(step.regionName());
        var child = rewrite(body.graph(), path, depth + 1, transform);
        // Only the directly edited scope changes IDs. Preserve the region's result and history roles.
        List<ValueId> results = body.results();
        List<ValueId> residuals = body.residuals();
        if (depth + 1 == path.size()) {
            results = child.ids().values(results);
            residuals = child.ids().values(residuals);
        }
        var next = new GraphRegion(child.graph(), results, residuals);
        var nodes = new ArrayList<>(graph.nodes());
        nodes.set(owner.id().value(), new GraphNode(owner.id(), owner.operation().withRegion(step.regionName(), next),
                owner.inputs(), owner.outputs()));
        return new Edit(new Graph(graph.values(), nodes, graph.inputs(), graph.outputs()), child.ids());
    }

    private static Edit compact(Graph graph, BitSet removed, ValueId output, ValueId input, Graph replacement) {
        int count = removed.cardinality();
        var values = new ArrayList<GraphValue>(graph.values().size() - count
                + (replacement == null ? 0 : replacement.values().size() - 1));
        var nodes = new ArrayList<GraphNode>(graph.nodes().size() - count
                + (replacement == null ? 0 : replacement.nodes().size()));
        var ids = new LocalIds(new ValueId[graph.values().size()], new NodeId[graph.nodes().size()]);
        var inputs = copyValues(graph, graph.inputs(), ids.valueIds(), values);
        for (var node : graph.nodes()) {
            // Every matched node was proved to have exactly one output.
            var first = node.outputs().getFirst();
            if (!removed.get(first.value())) {
                ids.nodeIds()[node.id().value()] = append(graph, node, ids.valueIds(), values, nodes);
            } else if (first.equals(output)) {
                // The old final producer is after the actual input and before every surviving consumer.
                var recipeIds = new ValueId[replacement.values().size()];
                recipeIds[replacement.inputs().getFirst().value()] = ids.value(input);
                for (var part : replacement.nodes()) append(replacement, part, recipeIds, values, nodes);
                ids.valueIds()[output.value()] = mappedValue(recipeIds, replacement.outputs().getFirst());
            }
        }
        return new Edit(new Graph(values, nodes, inputs, ids.values(graph.outputs())), ids);
    }

    private static NodeId append(Graph source, GraphNode node, ValueId[] ids,
                                 List<GraphValue> values, List<GraphNode> nodes) {
        var id = new NodeId(nodes.size());
        var inputs = mapValues(ids, node.inputs());
        var outputs = copyValues(source, node.outputs(), ids, values);
        nodes.add(new GraphNode(id, node.operation(), inputs, outputs));
        return id;
    }

    private static List<ValueId> copyValues(Graph source, List<ValueId> outputs, ValueId[] ids, List<GraphValue> values) {
        var copied = new ArrayList<ValueId>(outputs.size());
        for (var old : outputs) {
            var id = new ValueId(values.size());
            values.add(new GraphValue(id, source.value(old).descriptor()));
            ids[old.value()] = id;
            copied.add(id);
        }
        return copied;
    }

    private static List<ValueId> mapValues(ValueId[] ids, List<ValueId> old) {
        return old.stream().map(id -> mappedValue(ids, id)).toList();
    }

    private static ValueId mappedValue(ValueId[] ids, ValueId old) {
        var id = ids[old.value()];
        if (id == null) throw new IllegalArgumentException("A native intermediate is referenced outside its recipe");
        return id;
    }

    private static ModelStructure remap(ModelStructure use, List<RegionStep> scope, LocalIds ids) {
        var anchor = use.anchor().map(old -> remap(old, scope, ids));
        var children = use.children();
        ArrayList<ModelStructure> updated = null;
        for (int i = 0; i < children.size(); i++) {
            var child = children.get(i);
            var next = remap(child, scope, ids);
            if (next != child) {
                if (updated == null) updated = new ArrayList<>(children);
                updated.set(i, next);
            }
        }
        if (updated == null && anchor.equals(use.anchor())) return use;
        return new ModelStructure(use.layer(), updated == null ? children : updated, use.attributes(), use.useId(),
                use.stateUses(), anchor);
    }

    private static Anchor remap(Anchor anchor, List<RegionStep> scope, LocalIds ids) {
        var path = anchor.region();
        int depth = scope.size();
        if (path.size() < depth || !path.subList(0, depth).equals(scope)) return anchor;
        if (path.size() == depth) {
            var result = ids.value(anchor.result());
            return result.equals(anchor.result()) ? anchor : new Anchor(path, result);
        }
        var step = path.get(depth);
        var owner = ids.nodeIds()[step.enclosingNode().value()];
        if (owner.equals(step.enclosingNode())) return anchor;
        var updated = new ArrayList<>(path);
        updated.set(depth, new RegionStep(owner, step.regionName()));
        return new Anchor(updated, anchor.result());
    }
}
