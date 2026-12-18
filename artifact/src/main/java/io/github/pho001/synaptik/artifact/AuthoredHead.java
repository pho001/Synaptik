package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredLinear;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.Predicate;
import java.util.function.UnaryOperator;

/** Edits NN-declared affine maps without reconstructing the surrounding graph. */
final class AuthoredHead {
    private AuthoredHead() {}

    static Model.Source resize(Model.Source source, ModelStructure use, long outFeatures) {
        return AuthoredAffineGeometry.resize(source, use, outFeatures);
    }

    static Model.Source replace(Model.Source source, ModelStructure use, long outFeatures, long seed) {
        return replace(source, use, outFeatures, seed, Set.of());
    }

    static Model.Source replace(Model.Source source, ModelStructure use, long outFeatures, long seed,
                                Set<String> retainedRoles) {
        var graph = source.graph();
        var affine = inspect(source, use, new AuthoredPorts(graph));
        var computation = source.computation();
        var publications = computation.graph().forwardOutputs();
        var userOutputs = publications.subList(0, computation.forwardOutputCount());
        if (!terminalPublication(source, use, affine.result()))
            throw new IllegalArgumentException("Expected a terminal, published Linear in the root region");
        if (!affine.slots().keySet().containsAll(retainedRoles))
            throw new IllegalArgumentException("Cannot retain an undeclared Linear role");

        // Let the NN family author the fresh role identities and seeded recipes.
        var layer = use.layer();
        var fragment = Model.builder().inputExact(layer.inputs().getFirst()).precision(source.precision())
                .seed(seed).named(layer.name()).linear(outFeatures, affine.slots().containsKey("bias")).build().source()
                .orElseThrow(() -> new IllegalArgumentException("Could not author the replacement Linear"));
        var replacement = fragment.structure().children().getFirst();
        var entries = new ArrayList<>(computation.schema().entries());
        var slots = new HashMap<>(source.stateSlots());
        var inputs = new ArrayList<>(graph.inputs().stream().map(id -> graph.value(id).descriptor()).toList());
        var renewed = new HashSet<Slot>();
        for (var state : replacement.stateUses()) {
            var old = affine.slots().get(state.role());
            var descriptor = fragment.computation().schema().entry(state.slot()).descriptor();
            if (retainedRoles.contains(state.role())) {
                if (!old.entry().descriptor().shape().equals(descriptor.shape()))
                    throw new IllegalArgumentException("Incompatible geometry for retained Linear role " + state.role());
                continue;
            }
            if (!old.entry().descriptor().hasSameElementType(descriptor))
                throw new IllegalArgumentException("Incompatible parameter type for Linear role " + state.role());
            renewed.add(old);
            entries.set(old.index(), old.withDescriptor(descriptor));
            slots.put(old.entry().name(), fragment.stateSlots().get(state.slot()));
            inputs.set(old.port(), descriptor);
        }
        requirePrivate(source, affine, renewed);

        var edited = GraphEdit.retypeInputs(graph, inputs);
        var output = edited.value(affine.result()).descriptor();
        var expected = replacement.layer().outputs().getFirst();
        if (!output.shape().equals(expected.shape()) || (retainedRoles.isEmpty() && !output.equals(expected)))
            throw new IllegalArgumentException("Linear replacement has an incompatible output descriptor");
        var attributes = AuthoredLinear.withRetainedRecipes(use.attributes(), replacement.attributes(), retainedRoles);
        var next = new ModelStructure(withOutputs(layer, List.of(output)), use.children(), attributes,
                replacement.useId(), use.stateUses(), use.anchor());
        var rootOutputs = userOutputs.stream().map(result -> edited.value(result).descriptor()).toList();
        var tree = replaceUse(source.structure(), use, next, edited, rootOutputs);
        return revised(source, edited, tree, entries, slots);
    }

    static boolean isTerminalLinear(Model.Source source, ModelStructure use) {
        var anchor = use.anchor().orElse(null);
        return linearLeaf(use)
                && anchor != null && anchor.region().isEmpty() && terminalPublication(source, use, anchor.result());
    }

    private static boolean linearLeaf(ModelStructure use) {
        var children = use.children();
        return use.layer().kind().equals("Linear") && use.layer().inputs().size() == 1
                && (children.isEmpty() || (children.size() == 1 && children.getFirst().layer().kind().equals("ScopeInput")));
    }

    private static boolean terminalPublication(Model.Source source, ModelStructure use, ValueId result) {
        var scopePublications = new HashSet<ValueId>();
        collectScopePublications(source.structure(), use, scopePublications);
        var reached = new HashSet<ValueId>();
        reached.add(result);
        for (var node : source.graph().nodes()) {
            if (node.inputs().stream().noneMatch(reached::contains)) continue;
            if (!(node.operation() instanceof GraphOperation.Alias)
                    || !scopePublications.contains(node.outputs().getFirst())) return false;
            reached.add(node.outputs().getFirst());
        }
        var computation = source.computation();
        var publications = computation.graph().forwardOutputs();
        int outputCount = computation.forwardOutputCount();
        return publications.subList(0, outputCount).stream().anyMatch(reached::contains)
                && publications.subList(outputCount, publications.size()).stream().noneMatch(reached::contains);
    }

    private static boolean collectScopePublications(ModelStructure tree, ModelStructure use, Set<ValueId> publications) {
        if (tree == use) return true;
        for (var child : tree.children()) {
            if (!collectScopePublications(child, use, publications)) continue;
            var anchor = tree.anchor().orElse(null);
            var kind = tree.layer().kind();
            if ((kind.equals("Sequential") || kind.equals("Wired")) && anchor != null && anchor.region().isEmpty())
                publications.add(anchor.result());
            if (kind.equals("Wired")) {
                for (var marker : tree.children()) {
                    if (!marker.layer().kind().equals("ScopeOutput")) continue;
                    marker.anchor().filter(output -> output.region().isEmpty())
                            .ifPresent(output -> publications.add(output.result()));
                }
            }
            return true;
        }
        return false;
    }

    static Model.Source revised(Model.Source source, Graph edited, ModelStructure tree, List<StateEntry> entries,
                                Map<String, Model.StateSlot> slots) {
        var original = source.computation();
        var capture = new CapturedGraph(edited, original.graph().forwardOutputs(), List.of());
        var revised = new StatefulGraph(capture, new StateSchema(entries), original.bindings(), original.forwardOutputCount());
        return new Model.Source(revised, tree, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), slots);
    }

    record Slot(StateEntry entry, int index, int port, ValueId value) {
        StateEntry withDescriptor(TensorDescriptor descriptor) {
            return new StateEntry(entry.name(), entry.role(), descriptor);
        }
    }

    record Affine(ModelStructure use, ValueId data, ValueId result, Map<String, Slot> slots, Set<ValueId> values) {}

    static Affine inspect(Model.Source source, ModelStructure use, AuthoredPorts ports) {
        var anchor = use.anchor().orElseThrow(() -> new IllegalArgumentException("Linear must have an authored graph result"));
        if (!anchor.region().isEmpty()) throw new IllegalArgumentException("Expected an anchored Linear in the root region");
        return inspect(source, use, source.graph(), ports, UnaryOperator.identity());
    }

    static Affine inspect(Model.Source source, ModelStructure use, Graph graph, AuthoredPorts ports,
                           UnaryOperator<ValueId> localBinding) {
        var layer = use.layer();
        var anchor = use.anchor().orElseThrow(() -> new IllegalArgumentException("Linear must have an authored graph result"));
        if (!linearLeaf(use))
            throw new IllegalArgumentException("Expected an anchored Linear");
        var computation = source.computation();
        var slots = new HashMap<String, Slot>();
        for (var state : use.stateUses()) {
            int index = computation.schema().indexOf(state.slot());
            var entry = computation.schema().entries().get(index);
            var binding = computation.bindings().get(index);
            if (entry.role() != StateRole.PARAMETER || binding.updateIndex().isPresent())
                throw new IllegalArgumentException("Linear role is not a read-only parameter: " + state.role());
            int port = binding.inputIndex();
            var value = localBinding.apply(source.graph().inputs().get(port));
            if (value == null || !graph.value(value).descriptor().equals(entry.descriptor()))
                throw new IllegalArgumentException("Cannot verify the Linear state binding at " + layer.name() + "." + state.role());
            slots.put(state.role(), new Slot(entry, index, port, value));
        }
        var weight = slots.get("weight");
        var bias = slots.get("bias");
        if (weight == null || slots.size() != (bias == null ? 1 : 2))
            throw new IllegalArgumentException("Linear must declare its weight and optional bias");

        // Match the exact operator tree at the current geometry, including precision casts.
        var builder = Model.builder().inputExact(layer.inputs().getFirst()).precision(source.precision());
        var matrix = Tensor.input(weight.entry().descriptor());
        var fragment = (bias == null ? builder.linear(matrix) : builder.linear(matrix, Tensor.input(bias.entry().descriptor())))
                .build().source().orElseThrow(() -> new IllegalArgumentException("Could not verify authored Linear"));
        var mapped = new HashMap<ValueId, ValueId>();
        for (var state : fragment.structure().children().getFirst().stateUses()) {
            int index = fragment.computation().schema().indexOf(state.slot());
            int port = fragment.computation().bindings().get(index).inputIndex();
            mapped.put(fragment.graph().inputs().get(port), slots.get(state.role()).value());
        }
        var data = fragment.graph().inputs().get(fragment.inputs().getFirst().graphInputIndex());
        var result = fragment.computation().graph().forwardOutputs().getFirst();
        if (!match(new AuthoredPorts(fragment.graph()), ports, layer.inputs().getFirst(), graph,
                data, result, anchor.result(), mapped))
            throw new IllegalArgumentException("Graph does not match the authored Linear operands at " + layer.name());
        var values = Set.copyOf(mapped.values());
        if (values.size() != mapped.size())
            throw new IllegalArgumentException("Linear has ambiguous affine operands at " + layer.name());
        var inlet = mapped.get(data);
        if (!use.children().isEmpty() && use.children().getFirst().anchor().filter(marker ->
                marker.region().equals(anchor.region()) && marker.result().equals(inlet)).isEmpty())
            throw new IllegalArgumentException("Linear does not consume its authored inlet at " + layer.name());
        return new Affine(use, inlet, anchor.result(), slots, values);
    }

    static GraphNode product(AuthoredPorts ports, ValueId result) {
        var node = ports.producer(result);
        if (node != null && node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof Operation.Add) node = ports.producer(node.inputs().getFirst());
        while (node != null && node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof Operation.Cast) node = ports.producer(node.inputs().getFirst());
        return node != null && node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof LinearOperation.Matmul ? node : null;
    }

    private static ModelStructure replaceUse(ModelStructure tree, ModelStructure old, ModelStructure next, Graph graph,
                                             List<TensorDescriptor> rootOutputs) {
        if (tree == old) return next;
        for (int i = 0; i < tree.children().size(); i++) {
            var child = tree.children().get(i);
            var revised = replaceUse(child, old, next, graph, null);
            if (revised == child) continue;
            var children = new ArrayList<>(tree.children());
            children.set(i, revised);
            var outputs = rootOutputs;
            var layer = tree.layer();
            var anchor = tree.anchor().orElse(null);
            if (outputs == null && anchor != null && anchor.region().isEmpty())
                outputs = List.of(graph.value(anchor.result()).descriptor());
            if (layer.kind().equals("Wired")) {
                var publications = new ArrayList<TensorDescriptor>();
                children.replaceAll(marker -> retypePublication(marker, graph, publications));
                if (outputs == null && publications.size() == layer.outputs().size()) outputs = List.copyOf(publications);
            }
            if (outputs == null) {
                outputs = layer.outputs();
                if (!child.layer().outputs().equals(revised.layer().outputs())) {
                    // Legacy unanchored sequential boundaries publish the final computed child.
                    if (!layer.kind().equals("Sequential") || i != tree.children().size() - 1
                            || !outputs.equals(child.layer().outputs()))
                        throw new IllegalArgumentException("Cannot verify changed output boundary at " + layer.name());
                    outputs = revised.layer().outputs();
                }
            }
            return new ModelStructure(withOutputs(layer, outputs), children, tree.attributes(), tree.useId(),
                    tree.stateUses(), tree.anchor());
        }
        return tree;
    }

    private static ModelStructure retypePublication(ModelStructure marker, Graph graph, List<TensorDescriptor> outputs) {
        var port = marker.anchor().orElse(null);
        var boundary = marker.layer();
        if (!boundary.kind().equals("ScopeOutput") || port == null || !port.region().isEmpty()) return marker;
        var descriptor = graph.value(port.result()).descriptor();
        outputs.add(descriptor);
        var descriptors = List.of(descriptor);
        if (boundary.inputs().equals(descriptors) && boundary.outputs().equals(descriptors)) return marker;
        var retyped = new LayerInfo(boundary.name(), boundary.kind(), descriptors, descriptors, boundary.stateNames());
        return new ModelStructure(retyped, marker.children(), marker.attributes(), marker.useId(),
                marker.stateUses(), marker.anchor());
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

    static void requirePrivate(Model.Source source, Affine affine, Set<Slot> slots) {
        var graph = source.graph();
        requirePrivate(source.structure(), graph, affine, slots, graph.outputs()::contains);
    }

    static void requirePrivate(ModelStructure tree, Graph graph, Affine affine, Set<Slot> slots, Predicate<ValueId> published) {
        var names = new HashSet<String>();
        var affected = new HashSet<ValueId>();
        for (var slot : slots) {
            names.add(slot.entry().name());
            affected.add(slot.value());
        }
        if (!affected.isEmpty()) {
            for (var node : graph.nodes()) {
                if (node.inputs().stream().noneMatch(affected::contains)) continue;
                for (var result : node.outputs()) {
                    if (!affine.values().contains(result) || result.equals(affine.data()))
                        throw new IllegalArgumentException("Shared Linear state or internal value at " + affine.use().layer().name());
                    if (!result.equals(affine.result())) affected.add(result);
                }
            }
            if (affected.stream().anyMatch(published))
                throw new IllegalArgumentException("Published Linear state or internal value at " + affine.use().layer().name());
        }
        affected.add(affine.result());
        requirePrivate(tree, affine.use(), names, affected, affine.use().anchor().orElseThrow().region());
    }

    private static void requirePrivate(ModelStructure tree, ModelStructure use, Set<String> names, Set<ValueId> values,
                                       List<ModelStructure.RegionStep> scope) {
        if (tree == use) return;
        if (tree.stateUses().stream().anyMatch(state -> names.contains(state.slot()))
                || tree.anchor().filter(anchor -> anchor.region().equals(scope) && values.contains(anchor.result())).isPresent())
            throw new IllegalArgumentException("Shared Linear state or internal value at " + tree.layer().name());
        for (var child : tree.children()) requirePrivate(child, use, names, values, scope);
    }
}
