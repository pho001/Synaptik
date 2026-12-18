package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Projects portable input names before the fallback strips graph references. */
final class DetachedPresentation {
    private final List<Model.DataInput> inputs;
    private final Map<List<ModelStructure.RegionStep>, Scope> scopes = new HashMap<>();

    private DetachedPresentation(Model.Source source) {
        inputs = source.inputs();
        var graph = source.graph();
        var names = new String[graph.values().size()];
        for (var input : inputs) names[graph.inputs().get(input.graphInputIndex()).value()] = input.name();
        scopes.put(List.of(), new Scope(graph, names));
    }

    static ModelStructure of(Model model) {
        return of(model, model.structure());
    }

    // Scoped declarations may rename layers and state without changing their graph-local anchors.
    static ModelStructure of(Model model, ModelStructure boundary) {
        var source = model.source().orElse(null);
        return source == null ? boundary : new DetachedPresentation(source).project(boundary, true);
    }

    private ModelStructure project(ModelStructure use, boolean root) {
        var attributes = use.attributes();
        Map<String, String> projected = null;
        if (root) {
            projected = new LinkedHashMap<>(attributes);
            for (int i = 0; i < inputs.size(); i++) projected.put("inputName/" + i, inputs.get(i).name());
        }
        var anchor = use.anchor().orElse(null);
        var descriptors = use.layer().inputs();
        if (anchor != null && descriptors.size() > 1) {
            var scope = scope(anchor.region());
            var operands = scope.ports().inputs(use);
            if (operands.size() == descriptors.size()) {
                for (int i = 1; i < operands.size(); i++) {
                    var operand = operands.get(i);
                    var name = scope.names[operand.value()];
                    if (name == null || !scope.graph.value(operand).descriptor().equals(descriptors.get(i))) continue;
                    String key = "input/" + i;
                    if (attributes.containsKey(key)) continue; // Preserve explicit detached plan wiring, if present.
                    if (projected == null) projected = new LinkedHashMap<>(attributes);
                    projected.put(key, name);
                }
            }
        }
        var children = use.children();
        List<ModelStructure> detachedChildren = null;
        for (int i = 0; i < children.size(); i++) {
            var child = children.get(i);
            // The input/output markers proved the bindings above; they are not executable steps in a detached diagram.
            var detached = switch (child.layer().kind()) {
                case "ScopeInput", "ScopeOutput" -> null;
                default -> project(child, false);
            };
            if (detachedChildren == null && detached != child) {
                detachedChildren = new ArrayList<>(children.size());
                detachedChildren.addAll(children.subList(0, i));
            }
            if (detachedChildren != null && detached != null) detachedChildren.add(detached);
        }
        if (projected == null && detachedChildren == null) return use;
        return new ModelStructure(use.layer(), detachedChildren == null ? children : detachedChildren,
                projected == null ? attributes : projected, use.useId(), use.stateUses(), use.anchor());
    }

    private Scope scope(List<ModelStructure.RegionStep> path) {
        var scope = scopes.get(path);
        if (scope != null) return scope;
        var parent = scope(path.subList(0, path.size() - 1));
        var child = parent.enter(path.getLast());
        scopes.put(path, child);
        return child;
    }

    private static final class Scope {
        final Graph graph;
        final String[] names;
        private AuthoredPorts ports;

        Scope(Graph graph, String[] names) {
            this.graph = graph;
            this.names = names;
            for (var node : graph.nodes()) {
                if (node.operation() instanceof GraphOperation.Alias)
                    names[node.outputs().getFirst().value()] = names[node.inputs().getFirst().value()];
            }
        }

        AuthoredPorts ports() {
            if (ports == null) ports = new AuthoredPorts(graph);
            return ports;
        }

        Scope enter(ModelStructure.RegionStep step) {
            var call = graph.node(step.enclosingNode());
            var operation = call.operation();
            var child = operation.region(step.regionName()).graph();
            var childNames = new String[child.values().size()];
            // Branch formals and loop invariants retain the caller's value. Carries may change,
            // and scan sequence formals are slices rather than aliases of the whole input.
            int start = switch (operation) {
                case GraphOperation.If ignored -> 0;
                case GraphOperation.While loop -> loop.carryCount();
                case GraphOperation.Scan scan -> scan.carryCount() + scan.sequenceCount();
                default -> child.inputs().size();
            };
            int offset = operation instanceof GraphOperation.If ? 1 : 0;
            for (int i = start; i < child.inputs().size(); i++)
                childNames[child.inputs().get(i).value()] = names[call.inputs().get(i + offset).value()];
            return new Scope(child, childNames);
        }
    }
}
