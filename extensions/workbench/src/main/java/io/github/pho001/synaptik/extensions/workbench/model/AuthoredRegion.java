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
import java.util.LinkedHashMap;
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

    record Inlet(UUID use, int operand) {}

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
        var anchor = use.anchor().orElseThrow();
        List<ValueId> values = null;
        for (var child : use.children()) {
            if (!child.layer().kind().equals("ScopeInput")) continue;
            var inlet = child.anchor().filter(candidate -> candidate.region().equals(anchor.region())).orElse(null);
            if (inlet == null) return List.of();
            var producer = ports.producer(inlet.result());
            if (producer == null || !(producer.operation() instanceof GraphOperation.Alias)) return List.of();
            if (values == null) values = new ArrayList<>(use.layer().inputs().size());
            values.add(producer.inputs().getFirst());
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
