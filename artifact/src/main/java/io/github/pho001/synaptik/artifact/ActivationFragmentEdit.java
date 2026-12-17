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
import java.util.List;

/** Splices an already matched, private unary recipe into its authored graph. */
final class ActivationFragmentEdit {
    private ActivationFragmentEdit() {}

    static Model.Source replace(Model.Source source, ModelStructure tree, Anchor output, ValueId[] mapped,
                                ValueId input, Graph replacement) {
        var path = output.region();
        var edit = rewrite(source.graph(), path, 0, output.result(), mapped, input, replacement);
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

    private static Edit rewrite(Graph graph, List<RegionStep> path, int depth, ValueId output,
                                ValueId[] mapped, ValueId input, Graph replacement) {
        if (depth == path.size()) return splice(graph, output, mapped, input, replacement);
        var step = path.get(depth);
        var owner = graph.node(step.enclosingNode());
        var body = owner.operation().region(step.regionName());
        var child = rewrite(body.graph(), path, depth + 1, output, mapped, input, replacement);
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

    private static Edit splice(Graph graph, ValueId output, ValueId[] matched, ValueId input, Graph replacement) {
        var removed = new BitSet(graph.values().size());
        for (var value : matched) if (!value.equals(input)) removed.set(value.value());
        var values = new ArrayList<GraphValue>(graph.values().size() - matched.length + replacement.values().size());
        var nodes = new ArrayList<GraphNode>(graph.nodes().size() - matched.length + 1 + replacement.nodes().size());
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
        if (id == null) throw new IllegalArgumentException("An activation intermediate is referenced outside its recipe");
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
