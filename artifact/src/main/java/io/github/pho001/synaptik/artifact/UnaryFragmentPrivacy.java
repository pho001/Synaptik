package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashSet;
import java.util.List;
import java.util.Set;
import java.util.function.Predicate;

final class UnaryFragmentPrivacy {
    private UnaryFragmentPrivacy() {}

    static void require(Model.Source source, Graph local, List<ModelStructure.RegionStep> region,
                        ValueId[] mapped, ValueId input, ValueId output, AuthoredPorts ports, GraphNode boundary) {
        require(source, local, region, mapped, input, output::equals, ports, boundary, null);
    }

    private static void require(Model.Source source, Graph local, List<ModelStructure.RegionStep> region,
                                ValueId[] mapped, ValueId input, Predicate<ValueId> published, AuthoredPorts ports, GraphNode boundary,
                                ModelStructure privateMarker) {
        var intermediates = new HashSet<ValueId>();
        var owners = new HashSet<GraphNode>();
        if (boundary != null) owners.add(boundary);
        for (var value : mapped) if (!value.equals(input)) {
            owners.add(ports.producer(value));
            if (!published.test(value)) intermediates.add(value);
        }
        requireUnconsumed(local, intermediates, owners);
        var root = source.graph();
        requireBoundary(source.structure(), root, root.outputs(), region, 0, intermediates, privateMarker);
    }

    static void requireAffectedPath(Model.Source source, Graph local, List<ModelStructure.RegionStep> region,
                                    ValueId first, ValueId result, BitSet ancestors, AuthoredPorts ports) {
        requireAffectedPath(source, local, region, first, result, ancestors, ports, null);
    }

    static void requireAffectedPath(Model.Source source, Graph local, List<ModelStructure.RegionStep> region,
                                    ValueId first, ValueId result, BitSet ancestors, AuthoredPorts ports, ModelStructure privateMarker) {
        requireAffectedPath(source, local, region, first, result::equals, ancestors, ports, privateMarker, false);
    }

    static boolean requireConnectedBoundary(Model.Source source, Graph local, List<ModelStructure.RegionStep> region,
                                         List<ModelStructure> inlets, ModelStructure edited, Set<ValueId> publications,
                                         AuthoredPorts ports, ModelStructure privateUse) {
        var markers = new BitSet();
        for (var inlet : inlets) markers.set(inlet.anchor().orElseThrow().result().value());
        var ancestors = new BitSet();
        var pending = new ArrayDeque<>(publications);
        while (!pending.isEmpty()) {
            var value = pending.removeLast();
            if (ancestors.get(value.value())) continue;
            ancestors.set(value.value());
            if (markers.get(value.value())) continue;
            var node = ports.producer(value);
            if (node != null) pending.addAll(node.inputs());
        }
        var inlet = edited.anchor().orElseThrow().result();
        if (!ancestors.get(inlet.value())) return false;
        // Result declarations can carry illustrative aliases fed by their owning block inlet.
        // They are private only while no independent graph consumer or outside anchor observes them.
        collectInletAliases(privateUse, region, ports, ancestors);
        requireAffectedPath(source, local, region, inlet, publications::contains, ancestors, ports, privateUse, true);
        return true;
    }

    private static void collectInletAliases(ModelStructure use, List<ModelStructure.RegionStep> region,
                                            AuthoredPorts ports, BitSet values) {
        if (use.layer().kind().equals("ScopeInput")) {
            use.anchor().filter(anchor -> anchor.region().equals(region)).ifPresent(anchor -> {
                var node = ports.producer(anchor.result());
                if (node != null && node.operation() instanceof GraphOperation.Alias) values.set(anchor.result().value());
            });
        }
        for (var child : use.children()) collectInletAliases(child, region, ports, values);
    }

    private static void requireAffectedPath(Model.Source source, Graph local, List<ModelStructure.RegionStep> region,
                                            ValueId first, Predicate<ValueId> published, BitSet ancestors, AuthoredPorts ports,
                                            ModelStructure privateMarker, boolean includePrimitiveSiblings) {
        var affected = new BitSet();
        affected.set(first.value());
        var fragment = new ArrayList<ValueId>();
        fragment.add(first);
        for (var node : local.nodes()) {
            if (node.inputs().stream().noneMatch(input -> affected.get(input.value()))) continue;
            // A native tuple may have unpublished siblings (for example saved attention weights).
            // Region calls also publish owned state updates, which are not private unary results.
            boolean siblings = includePrimitiveSiblings && node.operation() instanceof GraphOperation.Primitive
                    && node.outputs().size() > 1 && node.outputs().stream().anyMatch(value -> ancestors.get(value.value()));
            for (var value : node.outputs()) if (siblings || ancestors.get(value.value())) {
                affected.set(value.value());
                fragment.add(value);
            }
        }
        // The authorized publication may be observed; its private coefficient and descendants before it may not.
        require(source, local, region, fragment.toArray(ValueId[]::new), null, published, ports, null, privateMarker);
    }

    private static Set<ValueId> requireBoundary(ModelStructure tree, Graph graph, List<ValueId> results,
                                                List<ModelStructure.RegionStep> path, int depth, Set<ValueId> values,
                                                ModelStructure privateMarker) {
        if (depth < path.size()) {
            var step = path.get(depth);
            var node = graph.node(step.enclosingNode());
            var body = node.operation().region(step.regionName());
            var retained = requireBoundary(tree, body.graph(), body.results(), path, depth + 1, values, privateMarker);
            values = proxies(node, body, step.regionName(), retained);
            if (values.isEmpty()) return values;
            requireUnconsumed(graph, values, Set.of());
        }
        if (results.stream().anyMatch(values::contains) || sharesAnchor(tree, path.subList(0, depth), values, privateMarker))
            throw invalid();
        return values;
    }

    private static Set<ValueId> proxies(GraphNode node, GraphRegion body, String role, Set<ValueId> retained) {
        if (retained.isEmpty() || body.residuals().isEmpty()) return Set.of();
        // The enclosing node publishes every ordered role, including roles that alias one local value.
        int offset = body.results().size();
        if (node.operation() instanceof GraphOperation.If branch && role.equals("whenFalse"))
            offset += branch.whenTrue().residuals().size();
        Set<ValueId> values = Set.of();
        for (int i = 0; i < body.residuals().size(); i++) {
            if (!retained.contains(body.residuals().get(i))) continue;
            if (values.isEmpty()) values = new HashSet<>();
            values.add(node.outputs().get(offset + i));
        }
        return values;
    }

    private static void requireUnconsumed(Graph graph, Set<ValueId> values, Set<GraphNode> owners) {
        for (var node : graph.nodes())
            if (!owners.contains(node) && node.inputs().stream().anyMatch(values::contains)) throw invalid();
    }

    private static boolean sharesAnchor(ModelStructure use, List<ModelStructure.RegionStep> region, Set<ValueId> values,
                                        ModelStructure privateMarker) {
        if (use == privateMarker) return false;
        var anchor = use.anchor().orElse(null);
        if (anchor != null && anchor.region().equals(region) && values.contains(anchor.result())) return true;
        for (var child : use.children()) if (sharesAnchor(child, region, values, privateMarker)) return true;
        return false;
    }

    private static IllegalArgumentException invalid() {
        return new IllegalArgumentException("The saved native recipe has independently observed intermediate values");
    }
}
