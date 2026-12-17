package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/** An admitted graph region and its original, independently scoped uses and port roles. */
record AuthoredRegion(String title, List<RegionStep> path, Graph graph, List<ModelStructure> uses,
                      List<ValueId> inputs, List<String> inputNames,
                      List<ValueId> outputs, List<String> outputNames, Map<ValueId, String> internalInputs) {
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
        regions.add(new AuthoredRegion("Model", List.of(), graph, List.copyOf(uses.remove(List.of())),
                source.inputs().stream().map(input -> graph.inputs().get(input.graphInputIndex())).toList(),
                source.inputs().stream().map(Model.DataInput::name).toList(),
                state.graph().forwardOutputs().subList(0, source.outputNames().size()), source.outputNames(), Map.copyOf(internal)));
        uses.forEach((path, scopedUses) -> regions.add(branch(graph, path, scopedUses)));
        return List.copyOf(regions);
    }

    private static void collect(ModelStructure use, Map<List<RegionStep>, List<ModelStructure>> regions) {
        use.anchor().ifPresent(anchor -> regions.computeIfAbsent(anchor.region(), ignored -> new ArrayList<>()).add(use));
        use.children().forEach(child -> collect(child, regions));
    }

    private static AuthoredRegion branch(Graph graph, List<RegionStep> path, List<ModelStructure> uses) {
        var current = graph;
        List<ValueId> results = List.of();
        for (var step : path) {
            var branch = (GraphOperation.If) current.node(step.enclosingNode()).operation();
            var region = step.regionName().equals("whenTrue") ? branch.whenTrue() : branch.whenFalse();
            current = region.graph();
            results = region.results();
        }
        String title = path.stream().map(step -> "If #" + step.enclosingNode().value() + " · " + step.regionName())
                .collect(Collectors.joining(" / "));
        return new AuthoredRegion(title, path, current, List.copyOf(uses), current.inputs(), portNames("Formal", current.inputs().size()),
                results, portNames("Result", results.size()), Map.of());
    }

    private static List<String> portNames(String role, int count) {
        return IntStream.rangeClosed(1, count).mapToObj(index -> role + " " + index).toList();
    }

    @Override public String toString() { return title; }
}
