package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredLinear;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collections;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;

/** Removes a root-region leaf and the graph definitions exclusive to its computation. */
final class AuthoredRemoval {
    private AuthoredRemoval() {}

    static Model.Source remove(Model.Source source, ModelStructure use, Anchor replacement) {
        Objects.requireNonNull(replacement, "replacement");
        if (AuthoredModelEdit.repeatPort(use))
            throw new IllegalArgumentException("Cannot remove a port from a Repeat output tuple");
        if (use.layer().kind().equals("ScopeInput"))
            throw new IllegalArgumentException("Cannot remove a scope input boundary");
        if (use.layer().kind().equals("ScopeOutput") || use.layer().kind().equals("BlockOutput"))
            throw new IllegalArgumentException("Cannot remove a scope output boundary");
        var anchor = use.anchor().orElseThrow(() -> new IllegalArgumentException("Use has no authored graph result"));
        if (use == source.structure() || !use.children().isEmpty() || !anchor.region().isEmpty())
            throw new IllegalArgumentException("Expected a leaf use in the root graph region");
        if (!replacement.region().equals(anchor.region()))
            throw new IllegalArgumentException("Replacement belongs to a different graph region");
        var before = source.graph();
        var from = replacement.result();
        var result = anchor.result();
        if (from.value() >= before.values().size())
            throw new IllegalArgumentException("Replacement value is outside the root graph region: " + from);
        if (from.equals(result)) throw new IllegalArgumentException("Replacement would create a cycle at " + result);

        var ports = new AuthoredPorts(before);
        var producer = ports.producer(result);
        if (producer == null) throw new IllegalArgumentException("Cannot remove a graph input boundary");
        var declared = new HashSet<>(use.layer().stateNames());
        use.stateUses().forEach(role -> declared.add(role.slot()));
        var following = following(before, result);
        if (following.get(from.value())) throw new IllegalArgumentException("Replacement would create a cycle at " + result);
        requireUnchangedUpdates(source.computation(), producer, following);
        if (producer.outputs().size() != 1)
            throw new IllegalArgumentException("Cannot bypass one result of a multi-result graph boundary");

        var inlets = ports.inputs(use);
        if (!descriptors(before, inlets).equals(use.layer().inputs()))
            throw new IllegalArgumentException("Cannot verify the input boundary of " + use.layer().kind() + " use " + use.layer().name());
        var candidates = predecessors(ports, producer, inlets);
        var needed = new BitSet();
        var referenced = new HashSet<String>();
        Set<ModelStructure> ancestors = Collections.newSetFromMap(new IdentityHashMap<>());
        retainUses(source.structure(), use, before, producer.id(), result, needed, referenced, ancestors);
        needed.set(from.value());
        var computation = source.computation();
        for (var output : computation.graph().forwardOutputs())
            needed.set(substitute(output, result, from).value());

        // The temporary alias lets the graph editor infer affected descriptors and order a later origin
        // before its new consumers. The compact graph below wires consumers straight to that origin.
        var recipes = DescriptorConstants.index(source);
        var edit = GraphEdit.replace(before, producer.id(), new GraphOperation.Alias(), List.of(from), recipes, List.of());
        var after = edit.graph();
        BitSet derived = null;
        var eligible = new BitSet();
        for (var entry : recipes.getOrDefault(List.of(), Map.of()).entrySet()) {
            var reference = entry.getValue().reference();
            if (before.value(reference).descriptor().equals(after.value(reference).descriptor())) continue;
            if (derived == null) derived = new BitSet();
            var output = before.node(entry.getKey()).outputs().getFirst();
            derived.set(output.value());
            var ingredient = DescriptorConstants.ingredient(ports, output);
            if (ingredient != null) eligible.set(edit.node(ingredient.id()).value());
        }
        if (derived != null) requireUnchangedUpdates(computation, producer, follow(after, derived));
        for (int i = candidates.nextSetBit(0); i >= 0; i = candidates.nextSetBit(i + 1))
            eligible.set(edit.node(before.nodes().get(i).id()).value());
        for (var node : before.nodes()) {
            if (node.id().equals(producer.id())) continue;
            var operation = node.operation();
            boolean retypedBoundary;
            if (operation instanceof GraphOperation.Scan) {
                // A new time extent may retype outer scope ports without changing the step graph.
                retypedBoundary = node.inputs().stream()
                        .anyMatch(id -> !before.value(id).descriptor().equals(after.value(id).descriptor()));
            } else {
                retypedBoundary = (operation instanceof GraphOperation.If || operation instanceof GraphOperation.While)
                        && !operation.equals(after.node(edit.node(node.id())).operation());
            }
            if (retypedBoundary) throw new IllegalArgumentException("Cannot retype a nested graph boundary at " + node.id());
        }
        var keptNodes = retainNodes(after, edit.node(producer.id()), eligible, needed, result, from);
        boolean resultRetyped = !before.value(result).descriptor().equals(after.value(result).descriptor());
        var retyped = resultRetyped ? retypedUnknownEdges(source.structure(), before, ports, edit, following, keptNodes)
                : RetypedEdges.NONE;

        var drop = new HashSet<String>();
        var inputPositions = new int[after.inputs().size()];
        var retainedInputs = new BitSet(after.inputs().size());
        retainedInputs.set(0, after.inputs().size());
        var entries = computation.schema().entries();
        for (int i = 0; i < entries.size(); i++) {
            String name = entries.get(i).name();
            var binding = computation.bindings().get(i);
            int port = binding.inputIndex();
            if (declared.contains(name) && !referenced.contains(name) && binding.updateIndex().isEmpty()
                    && !needed.get(after.inputs().get(port).value())) {
                drop.add(name);
                retainedInputs.clear(port);
            }
        }
        for (int port = retainedInputs.nextSetBit(0), next = 0; port >= 0; port = retainedInputs.nextSetBit(port + 1)) {
            inputPositions[port] = next++;
            needed.set(after.inputs().get(port).value());
        }
        var values = new ArrayList<GraphValue>(needed.cardinality());
        var valueIds = new ValueId[after.values().size()];
        for (int value = needed.nextSetBit(0); value >= 0; value = needed.nextSetBit(value + 1)) {
            var id = new ValueId(values.size());
            valueIds[value] = id;
            values.add(new GraphValue(id, after.values().get(value).descriptor()));
        }
        valueIds[result.value()] = valueIds[from.value()];

        var nodeIds = new NodeId[after.nodes().size()];
        var nodes = new ArrayList<GraphNode>(keptNodes.cardinality());
        for (int i = keptNodes.nextSetBit(0); i >= 0; i = keptNodes.nextSetBit(i + 1)) {
            var node = after.nodes().get(i);
            var id = new NodeId(nodes.size());
            nodeIds[i] = id;
            nodes.add(new GraphNode(id, node.operation(), map(valueIds, node.inputs()), map(valueIds, node.outputs())));
        }
        var inputs = new ArrayList<ValueId>(retainedInputs.cardinality());
        for (int i = retainedInputs.nextSetBit(0); i >= 0; i = retainedInputs.nextSetBit(i + 1))
            inputs.add(valueIds[after.inputs().get(i).value()]);
        var publications = map(valueIds, computation.graph().forwardOutputs());
        var graph = new Graph(values, nodes, inputs, publications.stream().distinct().toList());
        var edited = new CapturedGraph(graph, publications, List.of());
        var schema = new ArrayList<StateEntry>(entries.size() - drop.size());
        var bindings = new ArrayList<StateBinding>(entries.size() - drop.size());
        var slots = new LinkedHashMap<String, Model.StateSlot>();
        for (int i = 0; i < entries.size(); i++) {
            var entry = entries.get(i);
            if (drop.contains(entry.name())) continue;
            var binding = computation.bindings().get(i);
            schema.add(entry);
            bindings.add(new StateBinding(inputPositions[binding.inputIndex()], binding.updateIndex()));
            slots.put(entry.name(), source.stateSlots().get(entry.name()));
        }
        var next = new StatefulGraph(edited, new StateSchema(schema), bindings, computation.forwardOutputCount());
        var userInputs = source.inputs().stream().map(input -> new Model.DataInput(input.name(),
                inputPositions[input.graphInputIndex()], input.policy())).toList();
        var mode = source.modeInputIndex();
        var nextMode = mode.isEmpty() ? mode : OptionalInt.of(inputPositions[mode.getAsInt()]);
        var publicResults = descriptors(graph, publications.subList(0, computation.forwardOutputCount()));
        var remap = new StructureEdit(use, before, ports, edit, valueIds, nodeIds, drop, following, retyped,
                resultRetyped, declared, ancestors, resultRetyped ? new AuthoredPorts(after) : null);
        var revised = new Model.Source(next, remap.apply(source.structure(), publicResults, null), source.precision(), userInputs,
                source.outputNames(), nextMode, slots);
        return AuthoredLinear.withRetainedSlotRecipes(source, revised);
    }

    private static BitSet following(Graph graph, ValueId result) {
        var following = new BitSet();
        following.set(result.value());
        return follow(graph, following);
    }

    private static BitSet follow(Graph graph, BitSet following) {
        for (var node : graph.nodes())
            if (node.inputs().stream().anyMatch(value -> following.get(value.value())))
                for (var output : node.outputs()) following.set(output.value());
        return following;
    }

    private static void requireUnchangedUpdates(StatefulGraph computation, GraphNode producer, BitSet following) {
        for (int i = 0; i < computation.bindings().size(); i++) {
            var update = computation.bindings().get(i).updateIndex();
            if (update.isEmpty()) continue;
            String name = computation.schema().entries().get(i).name();
            var value = computation.graph().forwardOutputs().get(update.getAsInt());
            if (following.get(value.value()) || producer.outputs().contains(value))
                throw new IllegalArgumentException("Bypass would change the state update for " + name);
        }
    }

    private static BitSet predecessors(AuthoredPorts ports, GraphNode producer, List<ValueId> inlets) {
        var boundary = new HashSet<>(inlets);
        var nodes = new BitSet();
        var work = new ArrayDeque<GraphNode>();
        work.add(producer);
        while (!work.isEmpty()) {
            var node = work.removeLast();
            if (nodes.get(node.id().value())) continue;
            nodes.set(node.id().value());
            for (var input : node.inputs()) {
                if (boundary.contains(input)) continue;
                var prior = ports.producer(input);
                if (prior != null) work.add(prior);
            }
        }
        return nodes;
    }

    // Container stateNames aggregate descendants; do not treat them as independent roles of the removed leaf.
    private static boolean retainUses(ModelStructure tree, ModelStructure removed, Graph graph, NodeId producer,
                                      ValueId result, BitSet needed, Set<String> referenced, Set<ModelStructure> ancestors) {
        if (tree == removed) return true;
        boolean enclosing = false;
        for (var child : tree.children())
            enclosing |= retainUses(child, removed, graph, producer, result, needed, referenced, ancestors);
        if (enclosing) ancestors.add(tree);
        else referenced.addAll(tree.layer().stateNames());
        tree.stateUses().forEach(role -> referenced.add(role.slot()));
        tree.anchor().ifPresent(anchor -> {
            if (anchor.region().isEmpty()) {
                if (anchor.result().equals(result))
                    throw new IllegalArgumentException("Result is also anchored at " + tree.layer().name());
                needed.set(anchor.result().value());
            } else {
                var node = anchor.region().getFirst().enclosingNode();
                if (node.equals(producer))
                    throw new IllegalArgumentException("Bypass would remove the graph region for " + tree.layer().name());
                for (var output : graph.node(node).outputs()) needed.set(output.value());
            }
        });
        return enclosing;
    }

    private static BitSet retainNodes(Graph graph, NodeId alias, BitSet candidates, BitSet needed,
                                      ValueId result, ValueId from) {
        var nodes = new BitSet();
        for (var node : graph.nodes().reversed()) {
            int id = node.id().value();
            if (node.id().equals(alias) || candidates.get(id)
                    && node.outputs().stream().noneMatch(value -> needed.get(value.value()))) continue;
            nodes.set(id);
            for (var output : node.outputs()) needed.set(output.value());
            for (var input : node.inputs()) needed.set(substitute(input, result, from).value());
        }
        return nodes;
    }

    private static ValueId substitute(ValueId value, ValueId result, ValueId from) {
        return value.equals(result) ? from : value;
    }

    private static List<ValueId> map(ValueId[] ids, List<ValueId> values) {
        return values.stream().map(value -> ids[value.value()]).toList();
    }

    private static List<TensorDescriptor> descriptors(Graph graph, List<ValueId> ids) {
        return ids.stream().map(id -> graph.value(id).descriptor()).toList();
    }

    private record RetypedEdges(Set<TensorDescriptor> inputs, Set<TensorDescriptor> outputs) {
        private static final RetypedEdges NONE = new RetypedEdges(Set.of(), Set.of());
    }

    private static RetypedEdges retypedUnknownEdges(ModelStructure structure, Graph before, AuthoredPorts ports,
                                                     GraphEdit.Result edit, BitSet following, BitSet keptNodes) {
        var attributed = new BitSet();
        claimAuthoredEdges(structure, before, ports, following, attributed);
        var inputs = new HashSet<TensorDescriptor>();
        var outputs = new HashSet<TensorDescriptor>();
        for (var node : before.nodes()) {
            if (attributed.get(node.id().value()) || !keptNodes.get(edit.node(node.id()).value())) continue;
            collectRetyped(before, edit.graph(), node.inputs(), inputs);
            collectRetyped(before, edit.graph(), node.outputs(), outputs);
        }
        return new RetypedEdges(inputs, outputs);
    }

    private static void claimAuthoredEdges(ModelStructure use, Graph before, AuthoredPorts ports, BitSet following,
                                            BitSet attributed) {
        var anchor = use.anchor().orElse(null);
        if (anchor != null && anchor.region().isEmpty() && following.get(anchor.result().value())) {
            var producer = ports.producer(anchor.result());
            var inlets = ports.inputs(use);
            if (producer != null && descriptors(before, inlets).equals(use.layer().inputs())) {
                // Claim only the affected part of the anchored computation, stopping at
                // its actual inlet values. A producer of an inlet is outside this use,
                // even if its descriptor happens to match the use's result descriptor.
                var boundary = Set.copyOf(inlets);
                var work = new ArrayDeque<GraphNode>();
                work.add(producer);
                while (!work.isEmpty()) {
                    var node = work.removeLast();
                    if (attributed.get(node.id().value())) continue;
                    attributed.set(node.id().value());
                    for (var operand : node.inputs()) {
                        if (!following.get(operand.value()) || boundary.contains(operand)) continue;
                        var prior = ports.producer(operand);
                        if (prior != null) work.add(prior);
                    }
                }
            }
        }
        for (var child : use.children()) claimAuthoredEdges(child, before, ports, following, attributed);
    }

    private static void collectRetyped(Graph before, Graph after, List<ValueId> values, Set<TensorDescriptor> into) {
        for (var value : values) {
            var prior = before.value(value).descriptor();
            if (!prior.equals(after.value(value).descriptor())) into.add(prior);
        }
    }

    private static boolean declaresState(ModelStructure use, String name) {
        if (use.layer().stateNames().contains(name)) return true;
        for (var role : use.stateUses()) if (role.slot().equals(name)) return true;
        for (var child : use.children()) if (declaresState(child, name)) return true;
        return false;
    }

    private record StructureEdit(ModelStructure removed, Graph original, AuthoredPorts ports, GraphEdit.Result edit,
                                 ValueId[] values, NodeId[] nodes, Set<String> dropped, BitSet following,
                                 RetypedEdges retyped, boolean resultRetyped, Set<String> declared, Set<ModelStructure> ancestors,
                                 AuthoredPorts revisedPorts) {
        ModelStructure apply(ModelStructure use, List<TensorDescriptor> publicResults, ValueId entry) {
            var layer = use.layer();
            var oldChildren = use.children();
            boolean sequential = layer.kind().equals("Sequential");
            boolean branch = layer.kind().equals("Branch") && oldChildren.size() == 1;
            boolean merge = layer.kind().equals("Merging");
            // ScopeInput aliases are trailing boundary metadata, not sequential steps.
            int lastStep = oldChildren.size() - 1;
            while (lastStep >= 0 && oldChildren.get(lastStep).layer().kind().equals("ScopeInput")) lastStep--;
            var children = new ArrayList<ModelStructure>(oldChildren.size());
            ModelStructure first = null;
            ModelStructure last = null;
            boolean childrenChanged = false;
            var cursor = entry;
            for (int i = 0; i < oldChildren.size(); i++) {
                var child = oldChildren.get(i);
                boolean hasNext = i + 1 < oldChildren.size();
                var inlet = branch || merge && hasNext ? entry : sequential && i <= lastStep ? cursor : null;
                var revised = child == removed ? null : apply(child, null, inlet);
                if (i == 0 && lastStep >= 0) first = revised;
                if (i == lastStep) last = revised;
                if (revised != null) children.add(revised);
                childrenChanged |= revised != child;
                if (sequential && i < lastStep && resultRetyped) cursor = exitCursor(child);
            }
            var inputs = layer.inputs();
            var outputs = layer.outputs();
            var anchor = use.anchor();
            boolean firstBoundary = (sequential || branch) && lastStep >= 0
                    && inputs.equals(oldChildren.getFirst().layer().inputs());
            // A callback may specialize on its declared input descriptor without using
            // that value in its result graph. A verified sequential cursor still feeds it.
            boolean entryRetyped = resultRetyped && entry != null && !inputs.isEmpty()
                    && original.value(entry).descriptor().equals(inputs.getFirst())
                    && !edit.graph().value(entry).descriptor().equals(inputs.getFirst());
            if (anchor.isPresent()) {
                var prior = anchor.orElseThrow();
                if (prior.region().isEmpty()) {
                    var data = ports.inputs(use);
                    if (DescriptorConstants.isFill(use)) {
                        inputs = DescriptorConstants.inputs(use, edit.graph());
                    } else if (descriptors(original, data).equals(inputs)) {
                        var inferred = descriptors(edit.graph(), data);
                        if (!inputs.equals(inferred))
                            AuthoredModelEdit.validateChangedInputs(use, edit.graph(), revisedPorts, data, inferred);
                        inputs = inferred;
                    } else if (branch && firstBoundary) {
                        inputs = firstInputs(first);
                    } else if (entryRetyped
                            || following.get(prior.result().value()) && inputs.stream().anyMatch(retyped.inputs()::contains)) {
                        throw new IllegalArgumentException("Cannot verify changed inputs of " + layer.name());
                    }
                    outputs = List.of(edit.graph().value(prior.result()).descriptor());
                    anchor = Optional.of(new Anchor(List.of(), values[prior.result().value()]));
                } else {
                    var path = new ArrayList<>(prior.region());
                    var step = path.getFirst();
                    path.set(0, new RegionStep(nodes[edit.node(step.enclosingNode()).value()], step.regionName()));
                    anchor = Optional.of(new Anchor(path, prior.result()));
                }
            } else if (publicResults == null && resultRetyped && AuthoredModelEdit.zeroSharedRepeat(use)) {
                var tuple = AuthoredModelEdit.repeatTuple(layer, children);
                inputs = tuple.inputs();
                outputs = tuple.outputs();
            } else if (publicResults == null && resultRetyped && AuthoredTopK.isTuple(use)) {
                var tuple = AuthoredTopK.tupleLayer(layer, children);
                inputs = tuple.inputs();
                outputs = tuple.outputs();
            } else if (publicResults == null && resultRetyped) {
                if (firstBoundary) {
                    inputs = firstInputs(first);
                } else if (entryRetyped || inputs.stream().anyMatch(retyped.inputs()::contains)) {
                    throw new IllegalArgumentException("Cannot verify changed inputs of unanchored use " + layer.name());
                }
                if ((sequential || branch || merge) && lastStep >= 0
                        && outputs.equals(oldChildren.get(lastStep).layer().outputs())) {
                    outputs = last == null ? List.of(edit.graph().value(removed.anchor().orElseThrow().result()).descriptor())
                            : last.layer().outputs();
                } else if (outputs.stream().anyMatch(retyped.outputs()::contains)) {
                    throw new IllegalArgumentException("Cannot verify changed outputs of unanchored use " + layer.name());
                }
            }
            if (publicResults != null) {
                inputs = layer.inputs();
                outputs = publicResults;
            }
            var states = layer.stateNames();
            boolean enclosing = publicResults == null && ancestors.contains(use);
            if (!dropped.isEmpty() || enclosing)
                states = states.stream().filter(name -> !dropped.contains(name)
                        && (!enclosing || !declared.contains(name)
                            || use.stateUses().stream().anyMatch(role -> role.slot().equals(name))
                            || children.stream().anyMatch(child -> declaresState(child, name)))).toList();
            if (!inputs.equals(layer.inputs()) || !outputs.equals(layer.outputs()) || !states.equals(layer.stateNames()))
                layer = new LayerInfo(layer.name(), layer.kind(), inputs, outputs, states);
            if (!childrenChanged && layer == use.layer() && anchor.equals(use.anchor())) return use;
            return new ModelStructure(layer, childrenChanged ? children : oldChildren,
                    use.attributes(), use.useId(), use.stateUses(), anchor);
        }

        private List<TensorDescriptor> firstInputs(ModelStructure first) {
            return first == null ? descriptors(edit.graph(), ports.inputs(removed)) : first.layer().inputs();
        }

        private static ValueId exitCursor(ModelStructure use) {
            while (true) {
                var anchor = use.anchor().orElse(null);
                if (anchor != null) return anchor.region().isEmpty() ? anchor.result() : null;
                var children = use.children();
                String kind = use.layer().kind();
                if (children.isEmpty() || !(kind.equals("Sequential") || kind.equals("Merging")
                        || kind.equals("Branch") && children.size() == 1)) return null;
                var last = children.getLast();
                if (!use.layer().outputs().equals(last.layer().outputs())) return null;
                use = last;
            }
        }
    }
}
