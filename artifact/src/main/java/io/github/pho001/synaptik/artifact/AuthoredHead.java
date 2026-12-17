package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

/** Substitutes an NN-declared affine head while keeping the surrounding value IDs and ports. */
final class AuthoredHead {
    private AuthoredHead() {}

    static Model.Source replace(Model.Source source, ModelStructure use, long outFeatures, long seed) {
        var anchor = use.anchor().orElseThrow(() -> new IllegalArgumentException("Head must have an authored graph result"));
        var layer = use.layer();
        var computation = source.computation();
        var publications = computation.graph().forwardOutputs();
        var userOutputs = publications.subList(0, computation.forwardOutputCount());
        if (!layer.kind().equals("Linear") || layer.inputs().size() != 1 || !use.children().isEmpty()
                || !anchor.region().isEmpty() || !userOutputs.contains(anchor.result())
                || publications.subList(computation.forwardOutputCount(), publications.size()).contains(anchor.result()))
            throw new IllegalArgumentException("Expected a published Linear in the root region");
        var byRole = new HashMap<String, String>();
        for (var state : use.stateUses()) byRole.put(state.role(), state.slot());
        boolean bias = byRole.containsKey("bias");
        if (!byRole.containsKey("weight") || byRole.size() != (bias ? 2 : 1))
            throw new IllegalArgumentException("Linear head must declare its weight and optional bias");

        // The fluent NN family supplies actual operators, precision, slot identities and cold recipes.
        // No old layer is rebuilt and no initializer runs here. Equivalent operators can keep their IDs.
        var fragment = Model.builder().inputExact(layer.inputs().getFirst()).precision(source.precision())
                .seed(seed).named(layer.name()).linear(outFeatures, bias).build().source()
                .orElseThrow(() -> new IllegalArgumentException("Could not author the replacement Linear"));
        var replacement = fragment.structure().children().getFirst();
        var graph = source.graph();
        var entries = new ArrayList<>(computation.schema().entries());
        var slots = new HashMap<>(source.stateSlots());
        var inputs = new ArrayList<>(graph.inputs().stream().map(id -> graph.value(id).descriptor()).toList());
        var mapped = new HashMap<ValueId, ValueId>();
        var names = new HashSet<String>();
        for (var state : replacement.stateUses()) {
            String name = byRole.get(state.role());
            int index = computation.schema().indexOf(name);
            var old = entries.get(index);
            var binding = computation.bindings().get(index);
            var entry = fragment.computation().schema().entry(state.slot());
            if (old.role() != StateRole.PARAMETER || binding.updateIndex().isPresent()
                    || !old.descriptor().hasSameElementType(entry.descriptor()) || !names.add(name))
                throw new IllegalArgumentException("Head does not exclusively own parameter " + name);
            int formal = fragment.computation().schema().indexOf(state.slot());
            int port = fragment.computation().bindings().get(formal).inputIndex();
            mapped.put(fragment.graph().inputs().get(port), graph.inputs().get(binding.inputIndex()));
            entries.set(index, new StateEntry(name, entry.role(), entry.descriptor()));
            slots.put(name, fragment.stateSlots().get(state.slot()));
            inputs.set(binding.inputIndex(), entry.descriptor());
        }
        var data = fragment.graph().inputs().get(fragment.inputs().getFirst().graphInputIndex());
        var output = fragment.computation().graph().forwardOutputs().getFirst();
        if (!match(new AuthoredPorts(fragment.graph()), new AuthoredPorts(graph), layer.inputs().getFirst(), graph,
                data, output, anchor.result(), mapped))
            throw new IllegalArgumentException("Head graph does not match the authored Linear operands");
        var privateValues = new HashSet<>(mapped.values());
        if (privateValues.size() != mapped.size())
            throw new IllegalArgumentException("Head does not exclusively own its affine inputs");
        privateValues.remove(mapped.get(data));
        privateValues.remove(anchor.result());
        requirePrivate(graph, privateValues, anchor.result());
        privateValues.add(anchor.result());
        requirePrivate(source.structure(), use, names, privateValues);

        var edited = GraphEdit.retypeInputs(graph, inputs);
        if (!edited.value(anchor.result()).descriptor().equals(replacement.layer().outputs().getFirst()))
            throw new IllegalArgumentException("Linear replacement has an incompatible output descriptor");
        var layerOutputs = replacement.layer().outputs();
        var next = new ModelStructure(withOutputs(layer, layerOutputs), List.of(), replacement.attributes(),
                replacement.useId(), use.stateUses(), use.anchor());
        var rootOutputs = userOutputs.stream().map(result -> edited.value(result).descriptor()).toList();
        var tree = replaceUse(source.structure(), use, next, rootOutputs);
        var capture = new CapturedGraph(edited, publications, List.of());
        var revised = new StatefulGraph(capture, new StateSchema(entries), computation.bindings(), computation.forwardOutputCount());
        return new Model.Source(revised, tree, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), slots);
    }

    private static ModelStructure replaceUse(ModelStructure tree, ModelStructure old, ModelStructure next,
                                             List<TensorDescriptor> rootOutputs) {
        if (tree == old) return next;
        for (int i = 0; i < tree.children().size(); i++) {
            var child = tree.children().get(i);
            var revised = replaceUse(child, old, next, null);
            if (revised == child) continue;
            var outputs = rootOutputs;
            var layer = tree.layer();
            if (outputs == null) {
                outputs = layer.outputs();
                if (!child.layer().outputs().equals(revised.layer().outputs())) {
                    // In a sequential boundary the final child's result is the group's result.
                    if (!layer.kind().equals("Sequential") || i != tree.children().size() - 1
                            || !outputs.equals(child.layer().outputs()))
                        throw new IllegalArgumentException("Cannot verify changed output boundary at " + layer.name());
                    outputs = revised.layer().outputs();
                }
            }
            var children = new ArrayList<>(tree.children());
            children.set(i, revised);
            return new ModelStructure(withOutputs(layer, outputs), children, tree.attributes(), tree.useId(),
                    tree.stateUses(), tree.anchor());
        }
        return tree;
    }

    private static LayerInfo withOutputs(LayerInfo layer, List<TensorDescriptor> outputs) {
        return outputs.equals(layer.outputs()) ? layer
                : new LayerInfo(layer.name(), layer.kind(), layer.inputs(), outputs, layer.stateNames());
    }

    private static boolean match(AuthoredPorts expected, AuthoredPorts actual, TensorDescriptor inputType, Graph graph,
                                 ValueId data, ValueId formal, ValueId value, Map<ValueId, ValueId> mapped) {
        var existing = mapped.putIfAbsent(formal, value);
        if (existing != null) return existing.equals(value);
        if (formal.equals(data)) return graph.value(value).descriptor().equals(inputType);
        var want = expected.producer(formal);
        var have = actual.producer(value);
        if (want == null || have == null || have.outputs().size() != 1
                || !want.operation().equals(have.operation()) || want.inputs().size() != have.inputs().size()) return false;
        for (int i = 0; i < want.inputs().size(); i++)
            if (!match(expected, actual, inputType, graph, data, want.inputs().get(i), have.inputs().get(i), mapped))
                return false;
        return true;
    }

    private static void requirePrivate(Graph graph, Set<ValueId> values, ValueId result) {
        for (var publication : graph.outputs())
            if (values.contains(publication)) throw new IllegalArgumentException("Shared Linear head state or internal value");
        for (var node : graph.nodes()) {
            if (node.inputs().contains(result)) throw new IllegalArgumentException("Linear head is not terminal");
            if (node.outputs().contains(result) || node.outputs().stream().allMatch(values::contains)) continue;
            if (node.inputs().stream().anyMatch(values::contains))
                throw new IllegalArgumentException("Shared Linear head state or internal value");
        }
    }

    private static void requirePrivate(ModelStructure tree, ModelStructure head, Set<String> names, Set<ValueId> values) {
        if (tree == head) return;
        if (tree.stateUses().stream().anyMatch(state -> names.contains(state.slot()))
                || tree.anchor().filter(anchor -> anchor.region().isEmpty() && values.contains(anchor.result())).isPresent())
            throw new IllegalArgumentException("Shared Linear head state or internal value at " + tree.layer().name());
        for (var child : tree.children()) requirePrivate(child, head, names, values);
    }
}
