package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphBinding;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

/** Relates a description to a stable use through the actual expressions captured for each inference. */
public final class RevisionAnnotations {
    private RevisionAnnotations() {}

    public static Optional<GraphAnnotations> transfer(ModelProgram original, Model.Source next, StatefulGraph inference) {
        if (original.annotations().isEmpty()) return Optional.empty();
        var annotations = original.annotations().orElseThrow();
        var previous = original.source().orElseThrow();
        if (annotations.nodes().isEmpty() && annotations.exportGraph().isEmpty()) return original.annotations();
        var before = project(previous, original.inference());
        // A stored export-only tail must be the same projection, not unrelated instructions at the same indices.
        var described = annotations.exportGraph().orElse(original.inference().graph().graph());
        new GraphAnnotations(annotations.nodes(), annotations.configurations(), Optional.of(before.graph)).check(described);
        var after = project(next, inference);
        var revised = new LinkedHashMap<Integer, GraphAnnotations.Node>();
        for (var entry : annotations.nodes().entrySet()) {
            var old = before.owner(entry.getKey());
            var target = after.uses.get(old.id);
            if (target == null) {
                if (after.declarations.containsKey(old.id)) throw ambiguous(entry.getKey());
                continue;
            }
            var index = target.producer.id().value();
            after.owner(index);
            var description = entry.getValue();
            String name = old.name.equals(target.name) ? description.name() : target.name;
            var placements = description.placements().stream().map(placement ->
                    new GraphAnnotations.Placement(placement.configuration(), placement.pipelineStage(),
                            placement.tensors().stream().map(shard -> new GraphAnnotations.Sharding(
                                    old.rebind(shard.valueIndex(), target), shard.devices(), shard.deviceGroups(), shard.axes()))
                                    .toList())).toList();
            var node = new GraphAnnotations.Node(name, description.document(), description.properties(), placements);
            if (revised.putIfAbsent(index, node) != null) throw ambiguous(index);
        }
        var executable = inference.graph().graph();
        if (revised.isEmpty()) return Optional.of(new GraphAnnotations(Map.of(), annotations.configurations()));
        new GraphAnnotations(revised, annotations.configurations(), Optional.of(after.graph)).check(executable);
        boolean needsExtra = revised.keySet().stream().anyMatch(index -> index >= executable.nodes().size());
        Optional<Graph> export = needsExtra ? Optional.of(after.graph) : annotations.exportGraph().map(ignored -> executable);
        var result = new GraphAnnotations(revised, annotations.configurations(), export);
        result.check(executable);
        return Optional.of(result);
    }

    private record Site(UUID id, String name, GraphNode producer, List<ValueId> ports, ValueId result) {
        int rebind(int index, Site target) {
            var value = new ValueId(index);
            if (result.equals(value)) return target.result.value();
            int port = ports.indexOf(value);
            if (port < 0 || port >= target.ports.size() || port != ports.lastIndexOf(value))
                throw new IllegalArgumentException("Cannot identify annotated operand of " + name);
            return target.ports.get(port).value();
        }
    }

    private record Projection(Graph graph, Map<UUID, ModelStructure> declarations,
                              Map<UUID, Site> uses, Map<Integer, List<UUID>> owners) {
        Site owner(int index) {
            var ids = owners.get(index);
            if (ids == null || ids.size() != 1) throw ambiguous(index);
            return uses.get(ids.getFirst());
        }
    }

    private static IllegalArgumentException ambiguous(int index) {
        return new IllegalArgumentException("Cannot identify a unique authored use for annotated inference node " + index);
    }

    private static void collect(ModelStructure use, Map<UUID, ModelStructure> declarations) {
        use.useId().ifPresent(id -> declarations.put(id, use));
        for (var child : use.children()) collect(child, declarations);
    }

    private static Projection project(Model.Source source, StatefulGraph inference) {
        var graph = source.graph();
        var args = new ArrayList<>(graph.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList());
        source.modeInputIndex().ifPresent(index -> args.set(index, Tensor.scalar(ScalarValue.bool(false))));
        var values = GraphBinding.values(graph, args);
        var inputs = new ArrayList<Tensor>();
        for (var port : source.inputs()) inputs.add(args.get(port.graphInputIndex()));
        var state = new LinkedHashMap<String, Tensor>();
        for (int i = 0; i < source.computation().bindings().size(); i++) {
            var binding = source.computation().bindings().get(i);
            var argument = args.get(binding.inputIndex());
            inputs.add(argument);
            state.put(source.computation().schema().entries().get(i).name(), argument);
        }
        var declarations = new LinkedHashMap<UUID, ModelStructure>();
        collect(source.structure(), declarations);
        // A tuple owns the annotation of its primary result. Other results may share the same producer.
        var tuples = new HashMap<UUID, ModelStructure>();
        for (var use : declarations.values()) {
            if (use.anchor().isEmpty() && use.attributes().containsKey("blockBoundary") && use.layer().outputs().size() > 1)
                tuples.put(use.children().getFirst().useId().orElseThrow(), use);
        }
        var anchored = declarations.values().stream().filter(use -> use.anchor().filter(anchor -> anchor.region().isEmpty()).isPresent()
                && !use.layer().kind().equals("ScopeInput") && !use.layer().kind().equals("ScopeOutput")).toList();
        var roots = new ArrayList<Tensor>();
        for (var output : source.computation().graph().forwardOutputs().subList(0, source.outputNames().size()))
            roots.add(values.get(output.value()));
        // Unpublished uses can still have descriptions. Keep them after the live inference prefix.
        for (var use : anchored) roots.add(values.get(use.anchor().orElseThrow().result().value()));
        var selected = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        selected.addAll(values);
        var capture = StateCapture.captureForwardWithValues(CaptureRequest.forward(roots).withInputs(inputs),
                source.computation().schema(), state, Map.of(), selected);
        var expanded = capture.graph().graph().graph();
        var executable = inference.graph().graph();
        var retained = new Graph(expanded.values(), expanded.nodes(), expanded.inputs(), executable.outputs());
        var logical = new AuthoredPorts(graph);
        var physical = new AuthoredPorts(retained);
        var uses = new HashMap<UUID, Site>();
        var owners = new HashMap<Integer, List<UUID>>();
        for (var use : anchored) {
            if (use.layer().kind().equals("BlockOutput")) continue;
            var anchor = use.anchor().orElseThrow().result();
            var node = logical.producer(anchor);
            if (node == null || node.operation() instanceof GraphOperation.Alias
                    && !use.attributes().containsKey("transformPrecision")) continue;
            var result = capture.values().get(values.get(anchor.value()));
            var producer = physical.producer(result);
            if (producer == null) continue;
            var operands = new ArrayList<ValueId>();
            for (var input : logical.inputs(use)) operands.add(capture.values().get(values.get(input.value())));
            for (var role : use.stateUses()) operands.add(capture.values().get(state.get(role.slot())));
            // Specializing a mode branch can return its input. Its producer still belongs to the upstream use.
            if (operands.contains(result)) continue;
            var owner = tuples.getOrDefault(use.useId().orElseThrow(), use);
            if (owner != use) {
                for (int i = 1; i < owner.layer().outputs().size(); i++) {
                    var port = owner.children().get(i).anchor().orElseThrow();
                    operands.add(capture.values().get(values.get(port.result().value())));
                }
            }
            var id = owner.useId().orElseThrow();
            uses.put(id, new Site(id, owner.layer().name(), producer, operands, result));
            owners.computeIfAbsent(producer.id().value(), unused -> new ArrayList<>()).add(id);
        }
        return new Projection(retained, declarations, uses, owners);
    }
}
