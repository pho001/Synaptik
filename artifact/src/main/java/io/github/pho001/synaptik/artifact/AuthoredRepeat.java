package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.ModelRevision.RepeatSettings;
import io.github.pho001.synaptik.artifact.checkpoint.Checkpoint;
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
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.model.AuthoredLinear;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import io.github.pho001.synaptik.nn.model.ModelStructure.StateUse;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.io.IOException;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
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
import java.util.function.BiConsumer;
import java.util.function.Function;
import java.util.function.UnaryOperator;

/** Groups private, already-authored subgraphs and rebuilds their Repeat wiring without recapturing layers. */
final class AuthoredRepeat {
    private static final String MANAGED = "nativeRepeat";
    private static final String ITERATION = "RepeatIteration";
    private static final String INLET = "ScopeInput";
    private static final String UPDATE = "ScopeOutput";
    private static final String SLOT_RECIPE = "synaptik.state.init.";
    // Bound the unrolled footprint, including regions serialized with each copy.
    private static final int MAX_EMITTED_NODES = 65_536;

    private AuthoredRepeat() {}

    static Optional<RepeatSettings> settings(Model.Source source, UUID id) {
        return source.structure().children().stream().filter(use -> managed(use) && use.useId().filter(id::equals).isPresent())
                .findFirst().map(AuthoredRepeat::declaredSettings);
    }

    private static boolean managed(ModelStructure use) {
        return use.layer().kind().equals("Repeat") && "true".equals(use.attributes().get(MANAGED));
    }

    static boolean carryBoundary(ModelStructure use) {
        return managed(use) || use.layer().kind().equals(ITERATION) && "true".equals(use.attributes().get(MANAGED));
    }

    private static RepeatSettings declaredSettings(ModelStructure use) {
        var sharing = use.attributes().get("sharing");
        if (!"shared".equals(sharing) && !"independent".equals(sharing)) throw invalid();
        try {
            return new RepeatSettings(Integer.parseInt(use.attributes().get("count")), sharing.equals("shared"));
        } catch (NumberFormatException error) {
            throw invalid();
        }
    }

    static Model.Source group(Model.Source source, String name, List<UUID> rootUses, RepeatSettings settings) {
        var root = source.structure();
        if (!root.layer().kind().equals("Wired")) throw new IllegalArgumentException("Repeat grouping requires an authored Wired root");
        StateEntry.validateName(name);
        if (root.children().stream().anyMatch(use -> use.layer().name().equals(name)))
            throw new IllegalArgumentException("There is already a root use named " + name);
        var ids = Set.copyOf(rootUses);
        if (ids.isEmpty() || ids.size() != rootUses.size())
            throw new IllegalArgumentException("Select one or more distinct connected root uses");
        var context = new SourceGraph(source);
        var selected = new HashMap<ValueId, Block>();
        for (var use : root.children()) {
            var id = use.useId().orElse(null);
            if (id == null || !ids.contains(id)) continue;
            if (use.layer().kind().equals("Repeat"))
                throw new IllegalArgumentException("Select native body uses, not an existing Repeat or Repeat output tuple");
            requireSiso(use);
            var result = rootResult(use);
            var inlet = AuthoredDraft.inlet(source, id, 0).value();
            if (selected.putIfAbsent(result, new Block(use, inlet, result)) != null) throw disconnected();
        }
        if (selected.size() != ids.size()) throw new IllegalArgumentException("Select uses directly in the model root");
        var successors = new HashMap<ValueId, Block>();
        Block start = null;
        for (var block : selected.values()) {
            var previous = precedingResult(context.ports, selected, block.inlet());
            if (previous == null) {
                if (start != null) throw disconnected();
                start = block;
            } else if (successors.putIfAbsent(previous, block) != null) throw disconnected();
        }
        if (start == null) throw disconnected();
        var uses = new ArrayList<ModelStructure>(ids.size());
        ValueId input = start.inlet(), result = null;
        for (var block = start; block != null; block = successors.get(result)) {
            uses.add(block.use());
            result = block.result();
        }
        if (uses.size() != selected.size()) throw disconnected();
        var names = stateNames(uses);
        var lanes = new ArrayList<Lane>(names.size());
        for (var slot : context.slots.values()) if (names.contains(slot.entry().name())) {
            var key = slot.entry().name();
            lanes.add(new Lane(key, slot, slot.input(), slot.update(), null));
        }
        var body = context.body(uses, input, result, lanes, null, null);
        var removed = new BitSet();
        for (var node : body.nodes()) removed.set(node.value());
        return context.replace(name, null, uses, input, result, List.of(body), removed, settings);
    }

    static Model.Source configure(Model.Source source, UUID id, RepeatSettings settings) {
        var use = source.structure().children().stream().filter(child -> child.useId().filter(id::equals).isPresent())
                .findFirst().orElseThrow(() -> new IllegalArgumentException("Select a Repeat directly in the model root"));
        if (!managed(use)) throw new IllegalArgumentException("This Repeat is not an authored repeat group with a verified single-input body");
        var previous = declaredSettings(use);
        if (previous.equals(settings)) return source;
        if (previous.count() == 0) throw new IllegalArgumentException("This identity Repeat no longer has a body; undo or group body uses again");
        var context = new SourceGraph(source);
        var boundary = context.alias(use);
        var inlet = context.alias(use.children().getLast());
        if (!use.children().getLast().layer().kind().equals(INLET) || use.children().size() - 1 != previous.count()) throw invalid();
        var input = inlet.inputs().getFirst();
        var result = rootResult(use);
        requireSameDescriptor(context, input, result);
        var bodies = new ArrayList<Body>(previous.count());
        var updates = new HashMap<String, ValueId>();
        var firstBindings = new HashMap<String, String>();
        var independentSlots = new HashSet<String>();
        var allNodes = new BitSet();
        allNodes.set(boundary.id().value());
        allNodes.set(inlet.id().value());
        var value = inlet.outputs().getFirst();
        for (var iteration : use.children().subList(0, previous.count())) {
            if (!iteration.layer().kind().equals(ITERATION)) throw invalid();
            var iterationResult = context.alias(iteration);
            var inlets = iteration.children().stream().filter(child -> child.layer().kind().equals(INLET)).toList();
            if (inlets.size() != 1) throw invalid();
            var dataMarker = inlets.getFirst();
            var data = context.alias(dataMarker);
            if (!data.inputs().getFirst().equals(value)) throw invalid();
            var bodyUses = new ArrayList<ModelStructure>();
            var markers = new HashMap<String, ModelStructure>();
            claim(allNodes, iterationResult.id());
            claim(allNodes, data.id());
            for (var child : iteration.children()) {
                if (child == dataMarker) continue;
                if (child.layer().kind().equals(UPDATE)) {
                    var stateUses = child.stateUses();
                    if (stateUses.size() != 1 || !stateUses.getFirst().role().equals("update")
                            || markers.putIfAbsent(stateUses.getFirst().slot(), child) != null) throw invalid();
                    claim(allNodes, context.alias(child).id());
                } else bodyUses.add(child);
            }
            var lanes = new ArrayList<Lane>();
            var names = new HashSet<String>();
            for (var role : iteration.stateUses()) {
                var slot = context.slots.get(role.slot());
                if (slot == null || !names.add(role.slot())) throw invalid();
                if (bodies.isEmpty()) firstBindings.put(role.role(), role.slot());
                if (previous.shared() && !role.slot().equals(firstBindings.get(role.role()))) throw invalid();
                if (!previous.shared() && !independentSlots.add(role.slot())) throw invalid();
                var read = previous.shared() ? updates.getOrDefault(role.slot(), slot.input()) : slot.input();
                var marker = markers.remove(role.slot());
                ValueId update = null;
                if (marker != null) {
                    update = context.alias(marker).inputs().getFirst();
                    updates.put(role.slot(), rootResult(marker));
                }
                lanes.add(new Lane(role.role(), slot, read, update, marker));
            }
            if (bodyUses.isEmpty() || !markers.isEmpty() || !names.equals(stateNames(bodyUses))
                    || previous.shared() && names.size() != firstBindings.size()) throw invalid();
            var output = iterationResult.inputs().getFirst();
            if (!rootResult(bodyUses.getLast()).equals(output)) throw invalid();
            var body = context.body(bodyUses, data.outputs().getFirst(), output, lanes, iteration, dataMarker);
            for (var node : body.nodes()) claim(allNodes, node);
            bodies.add(body);
            value = iterationResult.outputs().getFirst();
        }
        if (!boundary.inputs().getFirst().equals(value)) throw invalid();
        var publishedNames = new HashSet<String>();
        for (var body : bodies) for (var lane : body.lanes()) {
            var name = lane.slot().entry().name();
            if (publishedNames.add(name) && !Objects.equals(lane.slot().update(), updates.get(name))) throw invalid();
        }
        return context.replace(use.layer().name(), use, List.of(use), input, result, bodies, allNodes, settings);
    }

    private record Block(ModelStructure use, ValueId inlet, ValueId result) {}

    private static ValueId precedingResult(AuthoredPorts ports, Map<ValueId, Block> selected, ValueId value) {
        while (!selected.containsKey(value)) {
            var producer = ports.producer(value);
            if (producer == null || !(producer.operation() instanceof GraphOperation.Alias)) return null;
            value = producer.inputs().getFirst();
        }
        return value;
    }

    private static IllegalArgumentException disconnected() {
        return new IllegalArgumentException("Select root uses forming one connected Repeat chain with no branches");
    }

    private static void claim(BitSet used, NodeId node) {
        if (used.get(node.value())) throw invalid();
        used.set(node.value());
    }

    private static void requireSiso(ModelStructure use) {
        if (use.layer().inputs().size() != 1 || use.layer().outputs().size() != 1
                || use.layer().kind().equals(INLET) || use.layer().kind().equals(UPDATE))
            throw new IllegalArgumentException("Repeat requires root blocks with one data inlet and one result: " + use.layer().name());
    }

    private static void requireSameDescriptor(SourceGraph context, ValueId input, ValueId output) {
        if (!context.descriptor(input).equals(context.descriptor(output)))
            throw new IllegalArgumentException("Repeat body input and output must have the same logical descriptor");
    }

    private static IllegalArgumentException invalid() {
        return new IllegalArgumentException("Cannot verify the native Repeat body, boundaries or state bindings");
    }

    private static ValueId rootResult(ModelStructure use) {
        return use.anchor().filter(anchor -> anchor.region().isEmpty()).map(Anchor::result)
                .orElseThrow(() -> new IllegalArgumentException("Repeat requires an anchored root result at " + use.layer().name()));
    }

    private static Set<String> stateNames(List<ModelStructure> uses) {
        var names = new HashSet<String>();
        for (var use : uses) collectState(use, names);
        return names;
    }

    private static void collectState(ModelStructure use, Set<String> names) {
        names.addAll(use.layer().stateNames());
        for (var stateUse : use.stateUses()) names.add(stateUse.slot());
        for (var child : use.children()) collectState(child, names);
    }

    private static void canonicalRecipes(ModelStructure use, Set<String> names, Map<String, String> recipes) {
        use.attributes().forEach((key, value) -> {
            if (key.startsWith(SLOT_RECIPE)) {
                int sep = key.indexOf('/');
                if (sep >= 0 && names.contains(key.substring(sep + 1))) recipes.put(key, value);
            }
        });
    }

    private record Slot(StateEntry entry, Model.StateSlot owner, ValueId input, ValueId update) {}

    // role is the canonical slot in the first iteration, independent of rebinding this particular copy.
    private record Lane(String role, Slot slot, ValueId read, ValueId update, ModelStructure marker) {}

    private record Body(List<ModelStructure> uses, ValueId input, ValueId result, List<Lane> lanes, List<NodeId> nodes,
                        ModelStructure iteration, ModelStructure inlet) {}

    private record Target(StateEntry entry, Model.StateSlot owner, ValueId oldInput, ValueId untouchedUpdate) {}

    private record Iteration(Body body, Map<String, String> names, Map<UUID, UUID> identities, boolean freshUses) {}

    private static final class SourceGraph {
        final Model.Source source;
        final Graph graph;
        final AuthoredPorts ports;
        final Map<NodeId, GraphEdit.DescriptorRecipe> recipes;
        final Map<String, Slot> slots = new LinkedHashMap<>();
        final ValueId mode;

        SourceGraph(Model.Source source) {
            this.source = source;
            graph = source.graph();
            ports = new AuthoredPorts(graph);
            recipes = DescriptorConstants.index(source).getOrDefault(List.of(), Map.of());
            var computation = source.computation();
            var outputs = computation.graph().forwardOutputs();
            var entries = computation.schema().entries();
            for (int i = 0; i < entries.size(); i++) {
                var entry = entries.get(i);
                var binding = computation.bindings().get(i);
                var update = binding.updateIndex();
                slots.put(entry.name(), new Slot(entry, source.stateSlots().get(entry.name()), graph.inputs().get(binding.inputIndex()),
                        update.isPresent() ? outputs.get(update.getAsInt()) : null));
            }
            var modeIndex = source.modeInputIndex();
            mode = modeIndex.isPresent() ? graph.inputs().get(modeIndex.getAsInt()) : null;
        }

        TensorDescriptor descriptor(ValueId value) { return graph.value(value).descriptor(); }

        GraphNode alias(ModelStructure use) {
            var node = ports.producer(rootResult(use));
            if (node == null || !(node.operation() instanceof GraphOperation.Alias)) throw invalid();
            return node;
        }

        Body body(List<ModelStructure> uses, ValueId input, ValueId output, List<Lane> lanes,
                  ModelStructure iteration, ModelStructure inlet) {
            requireSameDescriptor(this, input, output);
            var formals = new HashSet<ValueId>();
            formals.add(input);
            if (mode != null) formals.add(mode);
            for (var lane : lanes) if (!formals.add(lane.read())) throw invalid();
            var seen = new HashSet<ValueId>();
            var nodes = new HashSet<NodeId>();
            trace(output, formals, seen, nodes);
            if (!seen.contains(input)) throw new IllegalArgumentException("Repeat body must consume its one connected data inlet");
            for (var lane : lanes) if (lane.update() != null) {
                LayerState.requireMutableControlState(lane.slot().entry());
                trace(lane.update(), formals, seen, nodes);
            }
            var pending = new ArrayDeque<>(uses);
            while (!pending.isEmpty()) {
                var use = pending.pop();
                use.anchor().ifPresent(anchor -> {
                    trace(rootDependency(anchor), formals, seen, nodes);
                    if (!anchor.region().isEmpty() && !nodes.contains(anchor.region().getFirst().enclosingNode()))
                        throw new IllegalArgumentException("Repeat body cannot move a use from an enclosing region");
                });
                pending.addAll(use.children());
            }
            for (var lane : lanes) if (!seen.contains(lane.read()))
                throw new IllegalArgumentException("Cannot verify Repeat state ownership at " + lane.slot().entry().name());
            return new Body(uses, input, output, lanes, nodes.stream().sorted(Comparator.comparingInt(NodeId::value)).toList(),
                    iteration, inlet);
        }

        private ValueId rootDependency(Anchor anchor) {
            return anchor.region().isEmpty() ? anchor.result()
                    : graph.node(anchor.region().getFirst().enclosingNode()).outputs().getFirst();
        }

        private void trace(ValueId value, Set<ValueId> formals, Set<ValueId> seen, Set<NodeId> nodes) {
            var pending = new ArrayDeque<ValueId>();
            pending.push(value);
            while (!pending.isEmpty()) {
                var next = pending.pop();
                if (!seen.add(next) || formals.contains(next)) continue;
                var node = ports.producer(next);
                if (node == null)
                    throw new IllegalArgumentException("Repeat body may only depend on its connected inlet, private state and mode");
                if (!nodes.add(node.id())) continue;
                pending.addAll(node.inputs());
                var recipe = recipes.get(node.id());
                if (recipe != null) pending.push(recipe.reference());
            }
        }

        Model.Source replace(String name, ModelStructure repeat, List<ModelStructure> selected, ValueId input, ValueId exit,
                             List<Body> bodies, BitSet removed, RepeatSettings settings) {
            var owned = new HashSet<String>();
            for (var body : bodies) for (var lane : body.lanes()) owned.add(lane.slot().entry().name());
            Set<ModelStructure> selection = Collections.newSetFromMap(new IdentityHashMap<>());
            selection.addAll(selected);
            requirePrivate(selection, input, exit, owned, removed);
            var targets = new LinkedHashMap<String, Target>();
            slots.forEach((key, slot) -> {
                if (!owned.contains(key)) targets.put(key, new Target(slot.entry(), slot.owner(), slot.input(), slot.update()));
            });
            var first = bodies.getFirst();
            requireSizeWithinBudget(bodies, settings.count());
            var iterations = new ArrayList<Iteration>();
            var firstByRole = new HashMap<String, Slot>();
            for (var lane : first.lanes()) firstByRole.put(lane.role(), lane.slot());
            var namesUsed = new HashSet<>(targets.keySet());
            var ownerIds = new HashSet<UUID>();
            for (int i = 0; i < settings.count(); i++) {
                var body = i < bodies.size() ? bodies.get(i) : first;
                boolean existing = i < bodies.size();
                var identities = new HashMap<UUID, UUID>();
                var names = new LinkedHashMap<String, String>();
                var bodyOwners = new HashSet<UUID>();
                for (var lane : body.lanes()) {
                    var slot = lane.slot();
                    var prior = firstByRole.get(lane.role());
                    if (settings.shared() && (prior == null || !prior.entry().descriptor().equals(slot.entry().descriptor())
                            || prior.entry().role() != slot.entry().role() || prior.owner().trainable() != slot.owner().trainable()))
                        throw new IllegalArgumentException("Repeat iterations have incompatible shared state at " + lane.role());
                    if (settings.shared() && settings.count() > 1 && lane.update() != null
                            && !descriptor(lane.update()).equals(slot.entry().descriptor()))
                        throw new IllegalArgumentException("Cannot thread a shared Repeat update with a different logical descriptor: " + lane.role());
                    String key;
                    if (settings.shared() && i != 0) {
                        key = prior.entry().name();
                    } else if (existing && !ownerIds.contains(slot.owner().ownerId()) && namesUsed.add(slot.entry().name())) {
                        key = slot.entry().name();
                        targets.put(key, new Target(slot.entry(), slot.owner(), slot.input(), null));
                        bodyOwners.add(slot.owner().ownerId());
                    } else {
                        key = name + "/iteration/" + (i + 1) + "/" + lane.role();
                        if (slots.containsKey(key) || !namesUsed.add(key))
                            throw new IllegalArgumentException("Repeat state path is already used: " + key);
                        var owner = slot.owner();
                        var freshId = identities.computeIfAbsent(owner.ownerId(), ignored -> UUID.randomUUID());
                        var recipe = owner.initialization();
                        if (recipe.orElse(null) instanceof Model.InitializationRecipe.Rng rng) {
                            // Separate random streams even when no root initialization seed is configured.
                            recipe = Optional.of(new Model.InitializationRecipe.Rng(rng.seed() + 0x9E3779B97F4A7C15L * i));
                        }
                        var entry = new StateEntry(key, slot.entry().role(), slot.entry().descriptor());
                        targets.put(key, new Target(entry, new Model.StateSlot(freshId, owner.localName(), owner.trainable(), recipe), null, null));
                    }
                    names.put(slot.entry().name(), key);
                }
                if (settings.shared() && names.size() != firstByRole.size()) throw invalid();
                ownerIds.addAll(bodyOwners);
                iterations.add(new Iteration(body, names, identities, !existing));
            }
            var schema = new StateSchema(targets.values().stream().map(Target::entry).toList());
            try {
                Checkpoint.requireWritable(schema, ArtifactLimits.defaults().stateLimits());
            } catch (IOException error) {
                throw new IllegalArgumentException("Repeat state cannot be saved; reduce the count or share state: " + error.getMessage(), error);
            }
            var next = emit(name, repeat, selection, input, exit, removed, settings, schema, targets, iterations);
            if (settings.shared() && settings.count() > 1)
                AuthoredLinear.initializers(next, new HashSet<>(iterations.getFirst().names().values()));
            return next;
        }

        private void requireSizeWithinBudget(List<Body> bodies, int count) {
            long emitted = 2; // The outer data inlet and result aliases.
            int retained = Math.min(count, bodies.size());
            for (int i = 0; i < retained; i++) {
                var body = bodies.get(i);
                long iteration = 2L + body.nodes().size();
                for (var lane : body.lanes()) if (lane.update() != null) iteration++;
                for (var node : body.nodes()) {
                    if (iteration > MAX_EMITTED_NODES) break;
                    iteration += regionNodes(graph.node(node).operation());
                }
                emitted += iteration * (i == 0 ? 1L + count - retained : 1L);
                if (emitted > MAX_EMITTED_NODES)
                    throw new IllegalArgumentException("Repeat expands past the 65,536-node authoring limit");
            }
        }

        private void requirePrivate(Set<ModelStructure> selected, ValueId input, ValueId exit, Set<String> owned, BitSet removed) {
            var unavailable = new BitSet();
            var owners = new HashSet<UUID>();
            for (var name : owned) {
                var slot = slots.get(name);
                owners.add(slot.owner().ownerId());
                unavailable.set(slot.input().value());
            }
            for (var slot : slots.values()) if (!owned.contains(slot.entry().name()) && owners.contains(slot.owner().ownerId()))
                throw new IllegalArgumentException("Repeat state ownership extends outside the selected body: " + slot.entry().name());
            for (int id = removed.nextSetBit(0); id >= 0; id = removed.nextSetBit(id + 1))
                for (var value : graph.nodes().get(id).outputs()) unavailable.set(value.value());
            unavailable.clear(exit.value());
            if (unavailable.get(input.value())) throw privateBody();
            for (var node : graph.nodes()) if (!removed.get(node.id().value())) {
                for (var operand : node.inputs()) if (unavailable.get(operand.value())) throw privateBody();
                var recipe = recipes.get(node.id());
                if (recipe != null && unavailable.get(recipe.reference().value())) throw privateBody();
            }
            var computation = source.computation();
            for (var publication : computation.graph().forwardOutputs().subList(0, computation.forwardOutputCount()))
                if (unavailable.get(publication.value())) throw privateBody();
            for (var slot : slots.values()) if (!owned.contains(slot.entry().name()) && slot.update() != null
                    && unavailable.get(slot.update().value())) throw privateBody();
            var root = source.structure();
            for (var use : root.stateUses()) if (owned.contains(use.slot())) throw privateBody();
            if (root.anchor().filter(anchor -> unavailable(anchor, unavailable, removed)).isPresent()) throw privateBody();
            var pending = new ArrayDeque<ModelStructure>();
            for (var child : root.children()) if (!selected.contains(child)) pending.add(child);
            while (!pending.isEmpty()) {
                var use = pending.pop();
                if (use.anchor().filter(anchor -> unavailable(anchor, unavailable, removed)).isPresent()
                        || use.layer().stateNames().stream().anyMatch(owned::contains)
                        || use.stateUses().stream().anyMatch(role -> owned.contains(role.slot()))) throw privateBody();
                pending.addAll(use.children());
            }
        }

        private boolean unavailable(Anchor anchor, BitSet values, BitSet nodes) {
            return anchor.region().isEmpty() ? values.get(anchor.result().value())
                    : nodes.get(anchor.region().getFirst().enclosingNode().value());
        }

        private IllegalArgumentException privateBody() {
            return new IllegalArgumentException("Repeat body has an intermediate result or state used outside the selection");
        }

        private Model.Source emit(String name, ModelStructure repeat, Set<ModelStructure> selected, ValueId input, ValueId exit,
                                  BitSet removed, RepeatSettings settings, StateSchema schema, Map<String, Target> targets,
                                  List<Iteration> iterations) {
            var output = new Assembly(graph);
            var existing = new Mapping(new ValueId[graph.values().size()], new NodeId[graph.nodes().size()]);
            var stateInputs = new HashMap<String, ValueId>();
            var stateIndices = new HashMap<String, Integer>();
            var priorState = new HashMap<ValueId, String>();
            slots.forEach((key, slot) -> priorState.put(slot.input(), key));
            var positions = new int[graph.inputs().size()];
            for (int i = 0; i < graph.inputs().size(); i++) {
                var old = graph.inputs().get(i);
                var key = priorState.get(old);
                if (key != null && !targets.containsKey(key)) continue;
                positions[i] = output.inputs.size();
                var next = output.input(descriptor(old));
                existing.values()[old.value()] = next;
                if (key != null) {
                    stateInputs.put(key, next);
                    stateIndices.put(key, positions[i]);
                }
            }
            targets.forEach((key, target) -> {
                if (target.oldInput() == null) {
                    stateIndices.put(key, output.inputs.size());
                    stateInputs.put(key, output.input(target.entry().descriptor()));
                }
            });
            var updates = new HashMap<String, ValueId>();
            var site = ports.producer(exit).id();
            ModelStructure group = null;
            for (var node : graph.nodes()) {
                if (node.id().equals(site)) {
                    var rootInlet = output.alias(existing.value(input));
                    var children = new ArrayList<ModelStructure>();
                    var result = rootInlet;
                    int index = 0;
                    for (var iteration : iterations) {
                        var applied = emitIteration(name, ++index, iteration, result, output, existing, stateInputs, updates, settings.shared());
                        children.add(applied);
                        result = rootResult(applied);
                    }
                    var priorInlet = repeat == null ? null : repeat.children().getLast();
                    children.add(marker(name + "/input", INLET, rootInlet, output.descriptor(rootInlet), List.of(), priorInlet, false));
                    var repeatedValue = output.alias(result);
                    existing.values()[exit.value()] = repeatedValue;
                    var repeatStates = iterations.stream().flatMap(iteration -> iteration.names().values().stream()).distinct().sorted().toList();
                    var attrs = Map.of(MANAGED, "true", "blockBoundary", "true", "count", Integer.toString(settings.count()),
                            "sharing", settings.shared() ? "shared" : "independent");
                    group = declaration(name, "Repeat", repeatedValue, output.descriptor(repeatedValue), repeatStates, children,
                            attrs, List.of(), repeat, false);
                }
                if (!removed.get(node.id().value())) {
                    var next = output.append(node, existing::value, (old, value) -> existing.values()[old.value()] = value);
                    existing.nodes()[node.id().value()] = next;
                }
            }
            var root = source.structure();
            var children = new ArrayList<ModelStructure>();
            boolean installed = false;
            for (var child : root.children()) {
                if (!selected.contains(child)) children.add(remap(child, existing::anchor));
                else if (!installed) {
                    children.add(group);
                    installed = true;
                }
            }
            var stateNames = schema.entries().stream().map(StateEntry::name).toList();
            var layer = root.layer();
            var tree = new ModelStructure(new LayerInfo(layer.name(), layer.kind(), layer.inputs(), layer.outputs(), stateNames),
                    children, root.attributes(), root.useId(), root.stateUses(), root.anchor().map(existing::anchor));
            int forward = source.computation().forwardOutputCount();
            var previous = source.computation().graph().forwardOutputs();
            var publications = new ArrayList<ValueId>();
            for (int i = 0; i < forward; i++) publications.add(existing.value(previous.get(i)));
            var bindings = new ArrayList<StateBinding>();
            var owners = new HashMap<String, Model.StateSlot>();
            for (var key : stateNames) {
                var target = targets.get(key);
                owners.put(key, target.owner());
                var update = target.untouchedUpdate() == null ? updates.get(key) : existing.value(target.untouchedUpdate());
                var index = update == null ? OptionalInt.empty() : OptionalInt.of(publications.size());
                if (update != null) publications.add(update);
                bindings.add(new StateBinding(stateIndices.get(key), index));
            }
            var captured = new CapturedGraph(new Graph(output.values, output.nodes, output.inputs, publications.stream().distinct().toList()),
                    publications, List.of());
            var computation = new StatefulGraph(captured, schema, bindings, forward);
            var inputs = source.inputs().stream().map(port -> new Model.DataInput(port.name(), positions[port.graphInputIndex()], port.policy())).toList();
            var modeIndex = source.modeInputIndex();
            if (modeIndex.isPresent()) modeIndex = OptionalInt.of(positions[modeIndex.getAsInt()]);
            return AuthoredLinear.withRetainedSlotRecipes(source,
                    new Model.Source(computation, tree, source.precision(), inputs, source.outputNames(), modeIndex, owners));
        }

        private ModelStructure emitIteration(String name, int index, Iteration iteration, ValueId input, Assembly output, Mapping existing,
                                      Map<String, ValueId> stateInputs, Map<String, ValueId> updates, boolean shared) {
            var body = iteration.body();
            var values = new HashMap<ValueId, ValueId>();
            var nodes = new HashMap<NodeId, NodeId>();
            var inlet = output.alias(input);
            values.put(body.input(), inlet);
            if (mode != null) values.put(mode, existing.value(mode));
            for (var lane : body.lanes()) {
                var key = iteration.names().get(lane.slot().entry().name());
                var read = shared ? updates.getOrDefault(key, stateInputs.get(key)) : stateInputs.get(key);
                values.put(lane.read(), read);
            }
            for (var id : body.nodes()) {
                var node = graph.node(id);
                var fresh = output.append(node, old -> requireValue(values.get(old)), values::put);
                nodes.put(node.id(), fresh);
            }
            var base = name + "/" + index;
            var children = new ArrayList<ModelStructure>();
            boolean rebind = iteration.names().entrySet().stream().anyMatch(entry -> !entry.getKey().equals(entry.getValue()));
            for (var use : body.uses()) {
                var rebased = rebind ? use.rebase("", iteration.names()) : use;
                children.add(remap(rebased, anchor -> remapAnchor(anchor, old -> requireValue(values.get(old)), nodes::get),
                        iteration.freshUses() ? iteration.identities() : null));
            }
            var tensor = output.descriptor(inlet);
            children.add(marker(base + "/input", INLET, inlet, tensor, List.of(), body.inlet(), iteration.freshUses()));
            var stateRoles = new ArrayList<StateUse>();
            for (var lane : body.lanes()) {
                var key = iteration.names().get(lane.slot().entry().name());
                stateRoles.add(new StateUse(lane.role(), key));
                if (lane.update() != null) {
                    var updated = output.alias(requireValue(values.get(lane.update())));
                    updates.put(key, updated);
                    children.add(marker(base + "/update/" + stateRoles.size(), UPDATE, updated, output.descriptor(updated),
                            List.of(new StateUse("update", key)), lane.marker(), iteration.freshUses()));
                }
            }
            var result = output.alias(requireValue(values.get(body.result())));
            var names = List.copyOf(iteration.names().values());
            var attrs = new HashMap<String, String>();
            canonicalRecipes(source.structure(), iteration.names().keySet(), attrs);
            if (body.iteration() != null) canonicalRecipes(body.iteration(), iteration.names().keySet(), attrs);
            var recipes = new ModelStructure(new LayerInfo(base, ITERATION, List.of(tensor), List.of(tensor), List.of()),
                    List.of(), attrs).rebase("", iteration.names()).attributes();
            var metadata = new HashMap<>(recipes);
            metadata.put("blockBoundary", "true");
            metadata.put(MANAGED, "true");
            return declaration(base, ITERATION, result, tensor, names, children, metadata, stateRoles,
                    body.iteration(), iteration.freshUses());
        }
    }

    private static long regionNodes(GraphOperation operation) {
        return switch (operation) {
            case GraphOperation.If branch -> graphNodes(branch.whenTrue().graph()) + graphNodes(branch.whenFalse().graph());
            case GraphOperation.While loop -> graphNodes(loop.condition().graph()) + graphNodes(loop.body().graph());
            case GraphOperation.Scan scan -> graphNodes(scan.body().graph());
            default -> 0;
        };
    }

    private static long graphNodes(Graph graph) {
        long count = graph.nodes().size();
        for (var node : graph.nodes()) {
            if (count > MAX_EMITTED_NODES) break;
            count += regionNodes(node.operation());
        }
        return count;
    }

    private static ModelStructure marker(String name, String kind, ValueId value, TensorDescriptor descriptor,
                                         List<StateUse> state, ModelStructure prior, boolean fresh) {
        return declaration(name, kind, value, descriptor, List.of(), List.of(), Map.of(), state, prior, fresh);
    }

    private static ModelStructure declaration(String name, String kind, ValueId value, TensorDescriptor descriptor,
                                              List<String> names, List<ModelStructure> children, Map<String, String> attrs,
                                              List<StateUse> state, ModelStructure prior, boolean fresh) {
        var id = prior == null || fresh ? UUID.randomUUID() : prior.useId().orElseThrow();
        return new ModelStructure(new LayerInfo(name, kind, List.of(descriptor), List.of(descriptor), names), children,
                attrs, Optional.of(id), state, Optional.of(new Anchor(List.of(), value)));
    }

    private record Mapping(ValueId[] values, NodeId[] nodes) {
        ValueId value(ValueId old) { return requireValue(values[old.value()]); }
        Anchor anchor(Anchor old) { return remapAnchor(old, this::value, id -> nodes[id.value()]); }
    }

    private static Anchor remapAnchor(Anchor old, Function<ValueId, ValueId> values, Function<NodeId, NodeId> nodes) {
        if (old.region().isEmpty()) return new Anchor(List.of(), values.apply(old.result()));
        var path = new ArrayList<>(old.region());
        var first = path.getFirst();
        path.set(0, new RegionStep(Objects.requireNonNull(nodes.apply(first.enclosingNode())), first.regionName()));
        return new Anchor(path, old.result());
    }

    private static ModelStructure remap(ModelStructure use, UnaryOperator<Anchor> anchors) {
        return remap(use, anchors, null);
    }

    private static ModelStructure remap(ModelStructure use, UnaryOperator<Anchor> anchors, Map<UUID, UUID> identities) {
        var id = identities == null ? use.useId() : use.useId().map(key -> identities.computeIfAbsent(key, ignored -> UUID.randomUUID()));
        var anchor = use.anchor().map(anchors);
        var children = use.children();
        ArrayList<ModelStructure> changed = null;
        for (int i = 0; i < children.size(); i++) {
            var child = children.get(i);
            var next = remap(child, anchors, identities);
            if (next != child) {
                if (changed == null) changed = new ArrayList<>(children);
                changed.set(i, next);
            }
        }
        if (changed == null && id.equals(use.useId()) && anchor.equals(use.anchor())) return use;
        return new ModelStructure(use.layer(), changed == null ? children : changed, use.attributes(), id, use.stateUses(), anchor);
    }

    private static ValueId requireValue(ValueId value) {
        if (value == null) throw new IllegalArgumentException("Repeat body has an unverified external or non-topological reference");
        return value;
    }

    private static final class Assembly {
        final Graph graph;
        final ArrayList<GraphValue> values = new ArrayList<>();
        final ArrayList<GraphNode> nodes = new ArrayList<>();
        final ArrayList<ValueId> inputs = new ArrayList<>();

        Assembly(Graph graph) { this.graph = graph; }

        TensorDescriptor descriptor(ValueId value) { return values.get(value.value()).descriptor(); }

        ValueId input(TensorDescriptor descriptor) {
            var next = value(descriptor);
            inputs.add(next);
            return next;
        }

        ValueId alias(ValueId from) {
            var next = value(descriptor(from));
            nodes.add(new GraphNode(new NodeId(nodes.size()), new GraphOperation.Alias(), List.of(from), List.of(next)));
            return next;
        }

        NodeId append(GraphNode node, Function<ValueId, ValueId> operands, BiConsumer<ValueId, ValueId> outputs) {
            var results = new ArrayList<ValueId>(node.outputs().size());
            for (var old : node.outputs()) {
                var fresh = value(graph.value(old).descriptor());
                outputs.accept(old, fresh);
                results.add(fresh);
            }
            var id = new NodeId(nodes.size());
            nodes.add(new GraphNode(id, node.operation(), node.inputs().stream().map(operands).toList(), results));
            return id;
        }

        private ValueId value(TensorDescriptor descriptor) {
            var next = new ValueId(values.size());
            values.add(new GraphValue(next, descriptor));
            return next;
        }
    }
}
