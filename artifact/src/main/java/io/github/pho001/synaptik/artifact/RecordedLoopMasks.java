package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RandomOps;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Supplier;

/** A pure same-point loop replay with the masks produced by the actual forward iteration. */
final class RecordedLoopMasks {
    private RecordedLoopMasks() {}

    static Block freeze(Block objective, Supplier<String> fresh) {
        var inputs = new LinkedHashMap<String, Port>();
        objective.inputs().forEach(port -> inputs.put(port.name(), port));
        var steps = new ArrayList<Step>(objective.steps().size());
        for (var step : objective.steps()) {
            if (!StructuredOps.hasRandomUpdates(step)) {
                if (StructuredAdjoints.containsDraw(step)) return null;
                steps.add(step);
                continue;
            }
            if (!(unannotated(step) instanceof Loop loop)) return null;
            var frozen = freeze(loop, inputs, fresh);
            if (frozen == null) return null;
            steps.add(frozen);
        }
        return inputs.size() == objective.inputs().size() ? null : new Block(List.copyOf(inputs.values()), steps, objective.outputs());
    }

    private static Loop freeze(Loop loop, Map<String, Port> inputs, Supplier<String> fresh) {
        var body = loop.body();
        var iteration = body.inputs().getFirst();
        int carry = loop.initial().size();
        var available = new HashMap<String, Port>();
        for (int i = carry; i < loop.outputs().size(); i++)
            available.putIfAbsent(body.outputs().get(i + 1).name(), loop.outputs().get(i));
        var consumed = new HashSet<String>();
        var steps = new ArrayList<Step>(body.steps().size());
        for (var step : body.steps()) {
            if (!StructuredOps.hasRandomUpdates(step)) {
                if (StructuredAdjoints.containsDraw(step)) return null;
                steps.add(step);
                continue;
            }
            if (!(unannotated(step) instanceof Kernel kernel)) return null;
            var replay = freeze(kernel, available, consumed, steps, iteration, fresh);
            if (replay == null) return null;
            steps.add(replay);
        }
        if (consumed.isEmpty()) return null;
        var publications = new ArrayList<Port>(loop.outputs().size() - consumed.size());
        var emissions = new ArrayList<Port>(publications.size() + 1);
        emissions.add(body.outputs().getFirst());
        for (int i = 0; i < loop.outputs().size(); i++) {
            var published = loop.outputs().get(i);
            if (consumed.contains(published.name())) inputs.put(published.name(), published);
            else {
                publications.add(published);
                emissions.add(body.outputs().get(i + 1));
            }
        }
        return new Loop(loop.tripCount(), loop.condition(), loop.initial(), new Block(body.inputs(), steps, emissions), publications);
    }

    private static Kernel freeze(Kernel kernel, Map<String, Port> available, Set<String> consumed,
                                 List<Step> steps, Port iteration, Supplier<String> fresh) {
        var stateful = kernel.graph();
        var captured = stateful.graph();
        var graph = captured.graph();
        if (!kernel.dimensions().isEmpty() || !captured.gradients().isEmpty()
                || captured.forwardOutputs().size() != kernel.outputs().size() + 1) return null;
        var cursor = new HashSet<ValueId>();
        ValueId successor = null;
        var arguments = new ArrayList<Tensor>(graph.inputs().size());
        var formals = new ArrayList<Tensor>(graph.inputs().size());
        for (var id : graph.inputs()) {
            var formal = Tensor.input(graph.value(id).descriptor());
            arguments.add(formal);
            formals.add(formal);
        }
        var entries = new ArrayList<StateEntry>();
        var buffers = new HashMap<String, Tensor>();
        var links = new HashMap<String, String>();
        for (int i = 0; i < stateful.bindings().size(); i++) {
            var binding = stateful.bindings().get(i);
            var entry = stateful.schema().entries().get(i);
            var formal = arguments.get(binding.inputIndex());
            if (entry.role() == StateRole.RNG) {
                if (successor != null || binding.updateIndex().orElse(-1) != kernel.outputs().size()) return null;
                cursor.add(graph.inputs().get(binding.inputIndex()));
                successor = captured.forwardOutputs().getLast();
                formals.remove(formal);
            } else {
                if (binding.updateIndex().isPresent()) return null;
                entries.add(entry);
                buffers.put(entry.name(), formal);
                links.put(entry.name(), kernel.stateNames().get(entry.name()));
            }
        }
        if (successor == null) return null;
        // A named publication can be the mask itself or a contiguous alias of it.
        var aliases = new HashMap<ValueId, ValueId>();
        var histories = new HashMap<ValueId, Port>();
        for (var node : graph.nodes()) if (node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof IndexOperation.Contiguous) {
            var input = node.inputs().getFirst();
            aliases.put(node.outputs().getFirst(), aliases.getOrDefault(input, input));
        }
        for (int i = 0; i < kernel.outputs().size(); i++) {
            var history = available.get(kernel.outputs().get(i).name());
            if (history == null) continue;
            var value = captured.forwardOutputs().get(i);
            histories.putIfAbsent(aliases.getOrDefault(value, value), history);
        }
        var masks = new HashMap<ValueId, Tensor>();
        var names = new ArrayList<>(kernel.inputs());
        for (var node : graph.nodes()) {
            if (!(node.operation() instanceof GraphOperation.Primitive primitive)) return null;
            var operands = node.inputs();
            if (primitive.operation() instanceof StructuredOperation.DropoutWithMode) {
                if (!cursor.contains(operands.getLast()) || operands.subList(0, 3).stream().anyMatch(cursor::contains)) return null;
                var mask = node.outputs().get(1);
                var history = histories.get(mask);
                if (history == null) return null;
                var row = StructuredOps.kernel(List.of(history, iteration), List.of(fresh.get()),
                        args -> List.of(args.getFirst().gather(args.getLast(), 0)));
                steps.add(row);
                var observation = Tensor.input(((ValueType.Tensor) row.outputs().getFirst().type()).descriptor());
                formals.add(observation);
                names.add(row.outputs().getFirst().name());
                masks.put(mask, observation);
                consumed.add(history.name());
                cursor.add(node.outputs().getLast());
            } else if (operands.stream().anyMatch(cursor::contains)
                    || primitive.operation() instanceof StructuredOperation.Dropout
                    || primitive.operation() instanceof StructuredOperation.RandomDraw
                    || primitive.operation() instanceof StructuredOperation.RandomUniform
                    || primitive.operation() instanceof StructuredOperation.RandomNormal) return null;
        }
        var publications = captured.forwardOutputs().subList(0, kernel.outputs().size());
        if (masks.isEmpty() || !cursor.contains(successor) || publications.stream().anyMatch(cursor::contains)) return null;
        var values = DenseRowReplay.evaluate(graph, arguments, (node, args) -> {
            if (!(node.operation() instanceof GraphOperation.Primitive primitive)
                    || !(primitive.operation() instanceof StructuredOperation.DropoutWithMode)) return null;
            var mask = masks.get(node.outputs().get(1));
            // With its mask fixed, dropout is a diagonal linear map; the same
            // native scaling applies to its primal data and to its cotangent.
            return List.of(RandomOps.dropoutPullback(args.getFirst(), mask, args.get(1), args.get(2)), mask, args.getLast());
        });
        var outputs = publications.stream().map(id -> values[id.value()]).toList();
        var replay = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(formals),
                new StateSchema(entries), buffers, Map.of());
        return new Kernel(names, kernel.outputs(), replay, Map.of(), links);
    }

    private static Step unannotated(Step step) {
        return step instanceof Annotated annotated ? annotated.operation() : step;
    }
}
