package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.StringJoiner;
import java.util.UUID;
import java.util.stream.IntStream;

/** An admitted graph region and its original, independently scoped uses and port roles. */
record AuthoredRegion(String title, List<RegionStep> path, Graph graph, List<ModelStructure> uses,
                      List<ValueId> inputs, List<String> inputNames,
                      List<ValueId> outputs, List<String> outputNames, Map<ValueId, String> internalInputs,
                      Set<ValueId> blockResults) {
    AuthoredRegion {
        path = List.copyOf(path);
    }

    /** A root publication has no consuming layer. Its operand is the public output index. */
    record Inlet(UUID use, int operand) {
        static Inlet publication(int index) { return new Inlet(null, index); }
        boolean publication() { return use == null; }
    }

    static List<AuthoredRegion> from(Model.Source source, ModelStructure definition) {
        var uses = new LinkedHashMap<List<RegionStep>, List<ModelStructure>>();
        uses.put(List.of(), new ArrayList<>());
        collect(definition, uses);
        var graph = source.graph();
        var internal = new HashMap<ValueId, String>();
        source.modeInputIndex().ifPresent(i -> internal.put(graph.inputs().get(i), "Forward mode"));
        var state = source.computation();
        for (int i = 0; i < state.bindings().size(); i++) {
            var value = graph.inputs().get(state.bindings().get(i).inputIndex());
            internal.put(value, "State · " + state.schema().entries().get(i).name());
        }
        var regions = new ArrayList<AuthoredRegion>(uses.size());
        var blockResults = new HashSet<ValueId>();
        if (definition.layer().kind().equals("Wired")) {
            for (var block : definition.children()) {
                if (block.layer().outputs().size() < 2) continue;
                for (var result : block.children()) {
                    if (result.layer().kind().equals("ScopeOutput"))
                        result.anchor().filter(anchor -> anchor.region().isEmpty())
                                .ifPresent(anchor -> blockResults.add(anchor.result()));
                }
            }
        }
        regions.add(new AuthoredRegion("Model", List.of(), graph, List.copyOf(uses.remove(List.of())),
                source.inputs().stream().map(input -> graph.inputs().get(input.graphInputIndex())).toList(),
                source.inputs().stream().map(Model.DataInput::name).toList(),
                state.graph().forwardOutputs().subList(0, source.outputNames().size()), source.outputNames(), Map.copyOf(internal),
                Set.copyOf(blockResults)));
        uses.forEach((path, scopedUses) -> regions.add(scoped(graph, path, scopedUses)));
        return List.copyOf(regions);
    }

    /**
     * A display scope inside one graph region. Inline logical scopes need not have boundary
     * anchors: their ports are the actual values that cross the declared subtree.
     */
    static final class View {
        final AuthoredRegion region;
        final AuthoredPorts ports;
        final View parent;
        final List<ModelStructure> uses = new ArrayList<>();
        final Map<ModelStructure, View> children = new IdentityHashMap<>();
        final Set<ValueId> inputs = new LinkedHashSet<>();
        final Set<ValueId> outputs = new LinkedHashSet<>();
        final Set<ValueId> aliases;
        private final ModelStructure inletOwner;
        private final List<ValueId> inletMarkers;
        private List<ViewInput> boundaryInputs;

        private record ViewInput(ValueId local, ValueId actual, String name) {}

        private View(AuthoredRegion region, AuthoredPorts ports, View parent, Set<ValueId> aliases, ModelStructure scope) {
            this.region = region;
            this.ports = ports;
            this.parent = parent;
            this.aliases = aliases;
            inletOwner = scope != null && scope.anchor().isEmpty() && scope.attributes().containsKey("blockBoundary")
                    ? scope.children().getFirst() : scope;
            inletMarkers = inletOwner == null || inletOwner.anchor().filter(anchor -> anchor.region().equals(region.path())).isEmpty()
                    ? List.of() : explicitPorts(inletOwner, ports, true);
        }

        List<ValueId> inputValues() {
            return parent == null ? region.inputs() : boundaryInputs.stream().map(ViewInput::local).toList();
        }

        List<String> inputNames() {
            return parent == null ? region.inputNames() : boundaryInputs.stream().map(ViewInput::name).toList();
        }

        List<ValueId> parentOperands() {
            return boundaryInputs.stream().map(ViewInput::actual).toList();
        }

        private void finishBoundaries() {
            for (var child : children.values()) child.finishBoundaries();
            if (parent == null) return;
            var boundary = new ArrayList<ViewInput>(inletMarkers.size() + inputs.size());
            boolean hasRoles = !inletMarkers.isEmpty() && inletOwner.attributes().containsKey("blockBoundary");
            // Marker-local IDs distinguish slots, even if they share one exterior value.
            for (int i = 0; i < inletMarkers.size(); i++) {
                var marker = inletMarkers.get(i);
                var actual = ports.producer(marker).inputs().getFirst();
                var role = hasRoles ? AuthoredPorts.inputRole(inletOwner, i) : inputName(actual, i);
                boundary.add(new ViewInput(marker, actual, role));
            }
            // An edit may also connect a descendant directly to a value outside the declared boundary.
            for (var input : inputs)
                if (!inletMarkers.contains(input)) boundary.add(new ViewInput(input, input, inputName(input, boundary.size())));
            boundaryInputs = boundary;
        }

        private String inputName(ValueId actual, int index) {
            var named = region.inputs().indexOf(actual);
            return named < 0 ? "Input " + (index + 1) : region.inputNames().get(named);
        }

        List<ValueId> operands(ModelStructure use) {
            return use == inletOwner && !inletMarkers.isEmpty() ? inletMarkers : region.operands(use, ports);
        }

        static View from(AuthoredRegion region, ModelStructure definition) {
            var ports = new AuthoredPorts(region.graph());
            var aliases = new HashSet<ValueId>();
            for (var use : region.uses())
                if (region.isHidden(use, ports)) aliases.add(use.anchor().orElseThrow().result());
            if (!aliases.isEmpty()) for (var use : region.uses())
                if (!region.isHidden(use, ports)) aliases.remove(use.anchor().orElseThrow().result());
            var root = new View(region, ports, null, aliases, null);
            var locations = new IdentityHashMap<ModelStructure, View>();
            var owners = new HashMap<ValueId, View>();
            var shared = new HashSet<ValueId>();
            var markers = new LinkedHashMap<ValueId, View>();
            root.collect(definition, true, locations, owners, shared, markers);
            for (var use : region.uses()) {
                var target = locations.get(use);
                if (target == null) continue;
                for (var value : target.operands(use)) target.connect(owners, markers, value);
            }
            markers.forEach((value, owner) -> owner.parent.connect(owners, markers, ports.producer(value).inputs().getFirst()));
            for (var value : region.outputs()) root.connect(owners, markers, value);
            root.finishBoundaries();
            return root;
        }

        private boolean collect(ModelStructure use, boolean root, Map<ModelStructure, View> locations,
                                Map<ValueId, View> owners, Set<ValueId> shared, Map<ValueId, View> markers) {
            var anchor = use.anchor().orElse(null);
            boolean local = anchor != null && anchor.region().equals(region.path());
            boolean group = !root && !use.children().isEmpty() && (anchor == null || local && region.isHidden(use, ports));
            var target = group ? new View(region, ports, this, aliases, use) : this;
            boolean found = local && !region.isHidden(use, ports);
            if (found) {
                target.uses.add(use);
                locations.put(use, target);
                var value = anchor.result();
                if (ports.producer(value) != null && !shared.contains(value)) {
                    var previous = owners.putIfAbsent(value, target);
                    if (previous != null && previous != target) {
                        owners.remove(value);
                        shared.add(value);
                    }
                }
            }
            for (var child : use.children()) found |= target.collect(child, false, locations, owners, shared, markers);
            if (group && found) {
                uses.add(use);
                children.put(use, target);
                for (var inlet : target.inletMarkers) markers.put(inlet, target);
            }
            return found;
        }

        private void connect(Map<ValueId, View> owners, Map<ValueId, View> markers, ValueId value) {
            View source;
            while (true) {
                var markerOwner = markers.get(value);
                if (markerOwner != null && contains(markerOwner, this)) {
                    source = markerOwner;
                    break;
                }
                if (!aliases.contains(value)) {
                    source = owners.get(value);
                    break;
                }
                value = ports.producer(value).inputs().getFirst();
            }
            var common = this;
            while (common.parent != null && !contains(common, source)) {
                common.inputs.add(value);
                common = common.parent;
            }
            for (var scope = source; scope != null && scope != common && scope.parent != null; scope = scope.parent)
                scope.outputs.add(value);
        }

        private static boolean contains(View scope, View child) {
            for (var view = child; view != null; view = view.parent)
                if (view == scope) return true;
            return false;
        }
    }

    private static void collect(ModelStructure use, Map<List<RegionStep>, List<ModelStructure>> regions) {
        use.anchor().ifPresent(anchor -> regions.computeIfAbsent(anchor.region(), ignored -> new ArrayList<>()).add(use));
        use.children().forEach(child -> collect(child, regions));
    }

    private static AuthoredRegion scoped(Graph graph, List<RegionStep> path, List<ModelStructure> uses) {
        var current = graph;
        var title = new StringJoiner(" / ");
        List<ValueId> results = List.of();
        for (var step : path) {
            var owner = current.node(step.enclosingNode()).operation();
            var region = owner.region(step.regionName());
            title.add(owner.getClass().getSimpleName() + " #" + step.enclosingNode().value() + " · " + step.regionName());
            current = region.graph();
            results = region.results();
        }
        return new AuthoredRegion(title.toString(), path, current, List.copyOf(uses), current.inputs(), portNames("Formal", current.inputs().size()),
                results, portNames("Result", results.size()), Map.of(), Set.of());
    }

    AuthoredRegion focus(ModelStructure use, AuthoredPorts ports, int operand) {
        var hidden = new HashSet<ValueId>();
        for (var candidate : uses)
            if (isHidden(candidate, ports)) hidden.add(candidate.anchor().orElseThrow().result());
        var needed = new HashSet<ValueId>();
        var sources = operands(use, ports);
        if (operand < 0) for (var value : sources) needed.add(origin(value, hidden, ports));
        else if (operand < sources.size()) needed.add(origin(sources.get(operand), hidden, ports));
        var result = use.anchor().orElseThrow().result();
        var in = new ArrayList<ValueId>();
        var inNames = new ArrayList<String>();
        for (int i = 0; i < inputs.size(); i++) if (needed.contains(inputs.get(i))) {
            in.add(inputs.get(i));
            inNames.add(inputNames.get(i));
        }
        var out = new ArrayList<ValueId>();
        var outNames = new ArrayList<String>();
        for (int i = 0; i < outputs.size(); i++) if (result.equals(origin(outputs.get(i), hidden, ports))) {
            out.add(outputs.get(i));
            outNames.add(outputNames.get(i));
        }
        return new AuthoredRegion(title, path, graph, uses, in, inNames, out, outNames, internalInputs, blockResults);
    }

    List<ValueId> operands(ModelStructure use, AuthoredPorts ports) {
        var value = use.anchor().orElseThrow().result();
        if (use.layer().kind().equals("ScopeOutput") && blockResults.contains(value))
            return ports.producer(value).inputs();
        var logical = ports.inputs(use);
        return logical.isEmpty() ? explicitOperands(use, ports) : logical;
    }

    static List<ValueId> explicitOperands(ModelStructure use, AuthoredPorts ports) {
        return explicitPorts(use, ports, false);
    }

    private static List<ValueId> explicitPorts(ModelStructure use, AuthoredPorts ports, boolean markerResults) {
        var anchor = use.anchor().orElseThrow();
        List<ValueId> values = null;
        for (var child : use.children()) {
            if (!child.layer().kind().equals("ScopeInput")) continue;
            var inlet = child.anchor().filter(candidate -> candidate.region().equals(anchor.region())).orElse(null);
            if (inlet == null) return List.of();
            var producer = ports.producer(inlet.result());
            if (producer == null || !(producer.operation() instanceof GraphOperation.Alias)) return List.of();
            if (values == null) values = new ArrayList<>(use.layer().inputs().size());
            values.add(markerResults ? inlet.result() : producer.inputs().getFirst());
        }
        return values != null && values.size() == use.layer().inputs().size() ? values : List.of();
    }

    boolean isHidden(ModelStructure use, AuthoredPorts ports) {
        return hiddenBoundary(use, ports) && !blockResults.contains(use.anchor().orElseThrow().result());
    }

    static boolean hiddenBoundary(ModelStructure use, AuthoredPorts ports) {
        var kind = use.layer().kind();
        if (!kind.equals("Sequential") && !kind.equals("Wired") && !kind.equals("ScopeInput") && !kind.equals("ScopeOutput"))
            return false;
        var producer = ports.producer(use.anchor().orElseThrow().result());
        return producer != null && producer.operation() instanceof GraphOperation.Alias;
    }

    private static ValueId origin(ValueId value, Set<ValueId> hidden, AuthoredPorts ports) {
        while (hidden.contains(value)) value = ports.producer(value).inputs().getFirst();
        return value;
    }

    private static List<String> portNames(String role, int count) {
        return IntStream.rangeClosed(1, count).mapToObj(index -> role + " " + index).toList();
    }

    @Override public String toString() { return title; }
}
