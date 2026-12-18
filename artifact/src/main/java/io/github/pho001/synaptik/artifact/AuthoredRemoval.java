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
import java.util.UUID;

/** Bypasses authored uses and removes graph definitions exclusive to their computation. */
final class AuthoredRemoval {
    private AuthoredRemoval() {}

    static Model.Source remove(Model.Source source, ModelStructure use, Anchor replacement) {
        return prepare(source, use, replacement, false).apply();
    }

    static Plan automatic(Model.Source source, UUID id) {
        var root = source.structure();
        var kind = root.layer().kind();
        if (!kind.equals("Wired") && !kind.equals("Sequential"))
            throw new IllegalArgumentException("Select a block in an authored Wired or Sequential root");
        var use = root.children().stream().filter(child -> child.useId().filter(id::equals).isPresent()).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("Select a block directly in the model root"));
        var anchor = use.anchor().orElse(null);
        if (anchor == null || !anchor.region().isEmpty() || use.layer().kind().equals("Projection")
                || use.layer().outputs().size() != 1) throw incompatible(use);

        var graph = source.graph();
        var result = anchor.result();
        var inputs = use.layer().inputs();
        boolean fitsBypass = inputs.size() == 1 && inputs.getFirst().equals(graph.value(result).descriptor());
        // Keep the established ownership-aware bypass for matching unary blocks, which can
        // have a composite producer rather than a directly reconnectable root operand.
        if (!fitsBypass && kind.equals("Wired") && !graph.outputs().contains(result)
                && graph.nodes().stream().noneMatch(node -> node.inputs().contains(result))) {
            var inlets = new ArrayList<ValueId>(use.layer().inputs().size());
            for (int i = 0; i < use.layer().inputs().size(); i++) inlets.add(AuthoredDraft.inlet(source, id, i).value());
            return prepare(source, use, anchor, true, inlets);
        }
        if (use.layer().inputs().size() != 1) throw incompatible(use);
        var ports = new AuthoredPorts(graph);
        var producer = ports.producer(anchor.result());
        if (producer == null) throw incompatible(use);
        var logical = ports.inputs(use);
        ValueId inlet, boundary;
        var markers = use.children().stream().filter(child -> child.layer().kind().equals("ScopeInput")).toList();
        if (markers.isEmpty() && logical.size() == 1) {
            inlet = boundary = logical.getFirst();
        } else if (markers.size() == 1) {
            var marker = markers.getFirst().anchor().orElse(null);
            if (marker == null || !marker.region().isEmpty()) throw incompatible(use);
            boundary = marker.result();
            var alias = ports.producer(boundary);
            if (alias == null || !(alias.operation() instanceof GraphOperation.Alias)) throw incompatible(use);
            inlet = alias.inputs().getFirst();
            if (!(producer.operation() instanceof GraphOperation.Alias && logical.isEmpty())
                    && !logical.equals(List.of(inlet)) && !logical.equals(List.of(boundary)))
                throw incompatible(use);
        } else throw incompatible(use);
        var descriptor = graph.value(inlet).descriptor();
        if (inlet.equals(result) || !descriptor.equals(graph.value(result).descriptor())
                || !descriptor.equals(use.layer().inputs().getFirst())) throw incompatible(use);
        var state = source.computation();
        var declared = new HashSet<String>();
        collectState(use, declared);
        var privateInputs = new BitSet();
        source.modeInputIndex().ifPresent(index -> privateInputs.set(graph.inputs().get(index).value()));
        for (int i = 0; i < state.bindings().size(); i++) {
            if (declared.contains(state.schema().entries().get(i).name()))
                privateInputs.set(graph.inputs().get(state.bindings().get(i).inputIndex()).value());
        }
        var external = new BitSet();
        for (var sibling : root.children())
            if (sibling != use) collectRootAnchors(sibling, external);
        if (!onlyInlet(ports, result, boundary, inlet, privateInputs, external)) throw incompatible(use);
        return prepare(source, use, new Anchor(List.of(), inlet), true);
    }

    private static IllegalArgumentException incompatible(ModelStructure use) {
        return new IllegalArgumentException(use.layer().name() + ": removal needs one connected data input with the exact output descriptor");
    }

    private static void collectRootAnchors(ModelStructure use, BitSet anchors) {
        use.anchor().filter(anchor -> anchor.region().isEmpty()).ifPresent(anchor -> anchors.set(anchor.result().value()));
        for (var child : use.children()) collectRootAnchors(child, anchors);
    }

    private static boolean onlyInlet(AuthoredPorts ports, ValueId result, ValueId boundary, ValueId inlet,
                                     BitSet privateInputs, BitSet external) {
        var pending = new ArrayDeque<ValueId>();
        var seen = new BitSet();
        boolean reached = false;
        pending.add(result);
        while (!pending.isEmpty()) {
            var value = pending.removeLast();
            if (value.equals(boundary)) { reached = true; continue; }
            if (value.equals(inlet) || external.get(value.value())) return false;
            if (seen.get(value.value())) continue;
            seen.set(value.value());
            var producer = ports.producer(value);
            if (producer != null) pending.addAll(producer.inputs());
            else if (!privateInputs.get(value.value())) return false;
        }
        return reached;
    }

    private static void collectState(ModelStructure use, Set<String> names) {
        names.addAll(use.layer().stateNames());
        for (var role : use.stateUses()) names.add(role.slot());
        for (var child : use.children()) collectState(child, names);
    }

    private static Plan prepare(Model.Source source, ModelStructure use, Anchor replacement, boolean automatic) {
        return prepare(source, use, replacement, automatic, null);
    }

    private static Plan prepare(Model.Source source, ModelStructure use, Anchor replacement, boolean automatic,
                                List<ValueId> unusedInlets) {
        boolean discard = unusedInlets != null;
        Objects.requireNonNull(replacement, "replacement");
        if (AuthoredModelEdit.repeatPort(use))
            throw new IllegalArgumentException("Cannot remove a port from a Repeat output tuple");
        if (use.layer().kind().equals("ScopeInput"))
            throw new IllegalArgumentException("Cannot remove a scope input boundary");
        if (use.layer().kind().equals("ScopeOutput") || use.layer().kind().equals("BlockOutput"))
            throw new IllegalArgumentException("Cannot remove a scope output boundary");
        var anchor = use.anchor().orElseThrow(() -> new IllegalArgumentException("Use has no authored graph result"));
        if (use == source.structure() || (!automatic && !use.children().isEmpty()) || !anchor.region().isEmpty())
            throw new IllegalArgumentException("Expected a leaf use in the root graph region");
        if (!replacement.region().equals(anchor.region()))
            throw new IllegalArgumentException("Replacement belongs to a different graph region");
        var before = source.graph();
        var from = replacement.result();
        var result = anchor.result();
        if (from.value() >= before.values().size())
            throw new IllegalArgumentException("Replacement value is outside the root graph region: " + from);
        if (!discard && from.equals(result)) throw new IllegalArgumentException("Replacement would create a cycle at " + result);

        var ports = new AuthoredPorts(before);
        var producer = ports.producer(result);
        if (producer == null) throw new IllegalArgumentException("Cannot remove a graph input boundary");
        var declared = new HashSet<String>();
        collectState(use, declared);
        var following = following(before, result);
        if (!discard && following.get(from.value())) throw new IllegalArgumentException("Replacement would create a cycle at " + result);
        if (!automatic) requireUnchangedUpdates(source.computation(), producer, following);
        if (!automatic && producer.outputs().size() != 1)
            throw new IllegalArgumentException("Cannot bypass one result of a multi-result graph boundary");

        var inlets = discard ? unusedInlets : automatic ? List.of(from) : ports.inputs(use);
        if (!automatic && !descriptors(before, inlets).equals(use.layer().inputs()))
            throw new IllegalArgumentException("Cannot verify the input boundary of " + use.layer().kind() + " use " + use.layer().name());
        var candidates = new BitSet();
        var boundaries = Set.copyOf(inlets);
        addPredecessors(ports, producer, boundaries, candidates);
        var owned = automatic ? new BitSet() : null;
        if (automatic) collectOwnedNodes(use, before, ports, boundaries, owned, candidates);
        var needed = new BitSet();
        var referenced = new HashSet<String>();
        Set<ModelStructure> ancestors = Collections.newSetFromMap(new IdentityHashMap<>());
        retainUses(source.structure(), use, before, producer.id(), result, needed, referenced, ancestors);
        if (!discard) needed.set(from.value());
        var computation = source.computation();
        var publications = computation.graph().forwardOutputs();
        var removableUpdates = new BitSet();
        if (automatic) {
            for (int i = 0; i < computation.bindings().size(); i++) {
                var binding = computation.bindings().get(i);
                String name = computation.schema().entries().get(i).name();
                if (binding.updateIndex().isEmpty() || !declared.contains(name) || referenced.contains(name)) continue;
                int update = binding.updateIndex().getAsInt();
                removableUpdates.set(update);
                var updateProducer = ports.producer(publications.get(update));
                if (updateProducer != null) addPredecessors(ports, updateProducer, boundaries, candidates);
            }
        }
        for (int i = 0; i < publications.size(); i++)
            if (!removableUpdates.get(i)) needed.set(substitute(publications.get(i), result, from).value());

        // Only an explicit replacement can change descriptors or move the producer after a new inlet.
        GraphEdit.Result edit = null;
        Graph after = before;
        var eligible = candidates;
        if (!automatic) {
            var recipes = DescriptorConstants.index(source);
            edit = GraphEdit.replace(before, producer.id(), new GraphOperation.Alias(), List.of(from), recipes, List.of());
            after = edit.graph();
            eligible = new BitSet();
            BitSet derived = null;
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
            requireCompatibleRegions(before, edit, producer.id());
        }
        var keptNodes = automatic
                ? retainWithUpdates(computation, producer.id(), eligible, needed, result, from, removableUpdates)
                : retainNodes(after, edit.node(producer.id()), eligible, needed, result, from);
        if (automatic && (keptNodes.intersects(owned) || discard && needed.get(result.value())))
            throw new IllegalArgumentException(use.layer().name() + ": an internal result is still in use");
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
            boolean removableUpdate = binding.updateIndex().isPresent() && removableUpdates.get(binding.updateIndex().getAsInt());
            if (declared.contains(name) && !referenced.contains(name) && (binding.updateIndex().isEmpty() || removableUpdate)
                    && !needed.get(after.inputs().get(port).value())) {
                drop.add(name);
                retainedInputs.clear(port);
            }
        }
        for (int port = retainedInputs.nextSetBit(0), next = 0; port >= 0; port = retainedInputs.nextSetBit(port + 1)) {
            inputPositions[port] = next++;
            needed.set(after.inputs().get(port).value());
        }
        return new Plan(source, use, before, ports, from, edit, retainedInputs, inputPositions, keptNodes, needed,
                removableUpdates, drop, following, retyped, resultRetyped, declared, ancestors);
    }

    record Plan(Model.Source source, ModelStructure use, Graph before, AuthoredPorts ports, ValueId from,
                GraphEdit.Result edit, BitSet retainedInputs, int[] inputPositions, BitSet keptNodes,
                BitSet needed, BitSet removableUpdates, Set<String> drop, BitSet following, RetypedEdges retyped,
                boolean resultRetyped, Set<String> declared, Set<ModelStructure> ancestors) {
    Model.Source apply() {
        var after = edit == null ? before : edit.graph();
        var computation = source.computation();
        var entries = computation.schema().entries();
        var result = use.anchor().orElseThrow().result();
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
        var previousPublications = computation.graph().forwardOutputs();
        var publications = new ArrayList<ValueId>(previousPublications.size() - removableUpdates.cardinality());
        var updatePositions = new int[previousPublications.size()];
        for (int i = 0; i < previousPublications.size(); i++) {
            if (removableUpdates.get(i)) continue;
            updatePositions[i] = publications.size();
            publications.add(valueIds[previousPublications.get(i).value()]);
        }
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
            var update = binding.updateIndex();
            bindings.add(new StateBinding(inputPositions[binding.inputIndex()], update.isEmpty()
                    ? update : OptionalInt.of(updatePositions[update.getAsInt()])));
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
    }

    private static NodeId mappedNode(GraphEdit.Result edit, NodeId node) {
        return edit == null ? node : edit.node(node);
    }

    private static void requireCompatibleRegions(Graph before, GraphEdit.Result edit, NodeId removed) {
        var after = edit.graph();
        for (var node : before.nodes()) {
            if (node.id().equals(removed)) continue;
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

    private static void collectOwnedNodes(ModelStructure use, Graph graph, AuthoredPorts ports, Set<ValueId> boundaries,
                                          BitSet owned, BitSet candidates) {
        use.anchor().ifPresent(anchor -> {
            boolean root = anchor.region().isEmpty();
            var producer = root ? ports.producer(anchor.result()) : graph.node(anchor.region().getFirst().enclosingNode());
            if (producer != null) {
                owned.set(producer.id().value());
                if (!root || !boundaries.contains(anchor.result())) addPredecessors(ports, producer, boundaries, candidates);
            }
        });
        for (var child : use.children()) collectOwnedNodes(child, graph, ports, boundaries, owned, candidates);
    }

    private static void addPredecessors(AuthoredPorts ports, GraphNode producer, Set<ValueId> boundary, BitSet nodes) {
        if (nodes.get(producer.id().value())) return;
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

    private static BitSet retainWithUpdates(StatefulGraph computation, NodeId removed, BitSet candidates, BitSet needed,
                                            ValueId result, ValueId from, BitSet removableUpdates) {
        var graph = computation.graph().graph();
        var publications = computation.graph().forwardOutputs();
        var kept = retainNodes(graph, removed, candidates, needed, result, from);
        // A live read of a state input also makes its private update live. That update can in turn read other state.
        boolean changed;
        do {
            changed = false;
            for (var binding : computation.bindings()) {
                if (binding.updateIndex().isEmpty()) continue;
                int index = binding.updateIndex().getAsInt();
                if (removableUpdates.get(index) && needed.get(graph.inputs().get(binding.inputIndex()).value())) {
                    removableUpdates.clear(index);
                    needed.set(substitute(publications.get(index), result, from).value());
                    changed = true;
                }
            }
            if (changed) kept = retainNodes(graph, removed, candidates, needed, result, from);
        } while (changed && !removableUpdates.isEmpty());
        return kept;
    }

    private static BitSet retainNodes(Graph graph, NodeId alias, BitSet candidates, BitSet needed,
                                      ValueId result, ValueId from) {
        var nodes = new BitSet();
        for (var node : graph.nodes().reversed()) {
            int id = node.id().value();
            if (node.id().equals(alias)) {
                if (node.outputs().stream().anyMatch(value -> !value.equals(result) && needed.get(value.value())))
                    throw new IllegalArgumentException("Another result of the block is still in use");
                continue;
            }
            if (candidates.get(id) && node.outputs().stream().noneMatch(value -> needed.get(value.value()))) continue;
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
                    if (edit != null) {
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
                    }
                    anchor = Optional.of(new Anchor(List.of(), values[prior.result().value()]));
                } else {
                    var path = new ArrayList<>(prior.region());
                    var step = path.getFirst();
                    path.set(0, new RegionStep(nodes[mappedNode(edit, step.enclosingNode()).value()], step.regionName()));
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
