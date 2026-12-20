package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.InitializerAttributes;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.UUID;
import java.util.stream.IntStream;

/** Edits root wiring over native data, without rebuilding existing layer definitions. */
final class AuthoredDraft {
    private AuthoredDraft() {}

    static Model.Source empty(List<TensorDescriptor> inputs, List<String> names, PrecisionPolicy precision) {
        if (inputs.isEmpty() || inputs.size() != names.size())
            throw new IllegalArgumentException("Declare a name and descriptor for every model input");
        var graph = new Assembly();
        var ports = new ArrayList<Model.DataInput>(inputs.size());
        var markers = new ArrayList<ModelStructure>(inputs.size());
        var outputs = IntStream.range(0, inputs.size()).mapToObj(i -> "output_" + i).toList();
        for (int i = 0; i < inputs.size(); i++) {
            var descriptor = inputs.get(i);
            var input = graph.input(descriptor);
            var publication = graph.alias(input);
            graph.published.add(publication);
            ports.add(new Model.DataInput(names.get(i), i, Model.InputPolicy.EXACT));
            markers.add(marker("model/publication/" + i, "ScopeOutput", descriptor, publication));
        }
        var root = new ModelStructure(new LayerInfo("model", "Wired", inputs, inputs, List.of()), markers,
                Map.of("precision", precision.name()), Optional.of(UUID.randomUUID()), List.of(), Optional.empty());
        return new Model.Source(graph.capture(new StateSchema(List.of()), List.of(), outputs.size()), root,
                precision, ports, outputs, OptionalInt.empty(), Map.of());
    }

    static Model.Source addDataInput(Model.Source source, List<String> publicPrefix, String name, TensorDescriptor descriptor) {
        var appended = new Model.DataInput(name, source.graph().inputs().size(), Model.InputPolicy.EXACT);
        var ports = new ArrayList<Model.DataInput>(source.inputs().size() + 1);
        for (int i = 0; i < source.inputs().size(); i++) {
            var port = source.inputs().get(i);
            String effective = i < publicPrefix.size() ? publicPrefix.get(i) : port.name();
            if (effective.equals(name)) throw new IllegalArgumentException("Duplicate input name: " + name);
            ports.add(effective.equals(port.name()) ? port : new Model.DataInput(effective, port.graphInputIndex(), port.policy()));
        }
        ports.add(appended);
        source = wireForEdit(source);
        var root = source.structure();
        var graph = new Assembly(source);
        graph.input(descriptor);
        var layer = root.layer();
        var inputs = new ArrayList<>(layer.inputs());
        inputs.add(descriptor);
        var tree = withLayer(root, new LayerInfo(layer.name(), layer.kind(), inputs, layer.outputs(), layer.stateNames()), root.children());
        return new Model.Source(graph.capture(source.computation().schema(), source.computation().bindings(), source.outputNames().size()),
                tree, source.precision(), ports, source.outputNames(), source.modeInputIndex(), source.stateSlots());
    }

    static Model.Source addOutput(Model.Source source, List<String> publicPrefix, String name, Anchor from) {
        ModelProgram.validatePortName(name);
        int slot = source.outputNames().size();
        var names = new ArrayList<String>(slot + 1);
        for (int i = 0; i < slot; i++) {
            String effective = i < publicPrefix.size() ? publicPrefix.get(i) : source.outputNames().get(i);
            if (effective.equals(name)) throw new IllegalArgumentException("Duplicate output name: " + name);
            names.add(effective);
        }
        names.add(name);
        source = wireForEdit(source);
        var root = source.structure();
        var operand = publicOrigin(source, from);
        var graph = new Assembly(source);
        var output = graph.alias(operand);
        graph.published.add(slot, output);
        var descriptor = source.graph().value(operand).descriptor();
        var children = new ArrayList<>(root.children());
        var layer = root.layer();
        if (root.anchor().isPresent()) {
            var previous = root.anchor().orElseThrow();
            if (!previous.region().isEmpty() || !previous.result().equals(graph.published.getFirst()))
                throw new IllegalArgumentException("Cannot expand a Wired root without a verified publication boundary");
            children.add(marker(layer.name() + "/publication/0", "ScopeOutput", layer.outputs().getFirst(), previous.result()));
        }
        children.add(marker(layer.name() + "/publication/" + slot, "ScopeOutput", descriptor, output));
        var outputs = new ArrayList<>(layer.outputs());
        outputs.add(descriptor);
        var tree = new ModelStructure(new LayerInfo(layer.name(), layer.kind(), layer.inputs(), outputs, layer.stateNames()), children,
                root.attributes(), root.useId(), root.stateUses(), Optional.empty());
        var bindings = source.computation().bindings().stream().map(binding -> binding.updateIndex().isEmpty() ? binding
                : new StateBinding(binding.inputIndex(), OptionalInt.of(binding.updateIndex().getAsInt() + 1))).toList();
        return new Model.Source(graph.capture(source.computation().schema(), bindings, names.size()), tree,
                source.precision(), source.inputs(), names, source.modeInputIndex(), source.stateSlots());
    }

    static List<ValueId> origins(Model.Source source, List<Anchor> anchors) {
        return anchors.stream().map(anchor -> publicOrigin(source, anchor)).toList();
    }

    static ValueId publicOrigin(Model.Source source, Anchor from) {
        var value = from.result();
        var graph = source.graph();
        if (!from.region().isEmpty()) throw new IllegalArgumentException("Connect a value in the root scope");
        for (int i = 0; i < source.outputNames().size(); i++) {
            if (source.computation().graph().forwardOutputs().get(i).equals(value))
                return AuthoredModelEdit.publicationInlet(source, i).node().inputs().getFirst();
        }
        if (!(source.inputs().stream().anyMatch(input -> graph.inputs().get(input.graphInputIndex()).equals(value))
                || AuthoredModelEdit.declaredResult(source.structure(), from)))
            throw new IllegalArgumentException("Connect a data input or named result in the root scope");
        return value;
    }

    record Block(Model.Source source, List<ValueId> outputs) {
        ValueId output(int index) {
            if (index < 0 || index >= outputs.size()) throw new IllegalArgumentException("Choose a declared block output");
            return outputs.get(index);
        }
    }

    static Block append(Model.Source host, String name, Model.Source piece, List<ValueId> operands, UUID before) {
        var root = wired(host);
        StateEntry.validateName(name);
        if (root.children().stream().anyMatch(use -> use.layer().name().equals(name)))
            throw new IllegalArgumentException("There is already a root use named " + name);
        return insert(host, name, piece, operands, before);
    }

    static Model.Source replacePassThrough(Model.Source host, ModelStructure use, Model.Source piece) {
        var id = use.useId().orElseThrow();
        var inlet = inlet(host, id, 0);
        var block = insert(host, use.layer().name(), piece, List.of(inlet.value()), id);
        var connected = inlet.reconnect(block.source(), block.output(0));
        return AuthoredRemoval.automatic(connected, id).apply();
    }

    private static Block insert(Model.Source host, String name, Model.Source piece, List<ValueId> operands, UUID before) {
        var root = wired(host);
        if (host.precision() != piece.precision() || operands.size() != piece.inputs().size())
            throw new IllegalArgumentException("Connect each native block input at the model's precision");
        var graph = new Assembly(host);
        var recipe = piece.graph();
        var local = new ValueId[recipe.values().size()];
        var recipePorts = new AuthoredPorts(recipe);
        var declaration = blockDeclaration(piece, recipePorts);
        boolean markInlets = declaration.children().stream().noneMatch(use -> use.layer().kind().equals("ScopeInput"));
        var inlets = new ArrayList<ModelStructure>();
        for (int i = 0; i < operands.size(); i++) {
            var formal = piece.inputs().get(i);
            var value = recipe.inputs().get(formal.graphInputIndex());
            var actual = operands.get(i);
            var descriptor = graph.descriptor(actual);
            if (formal.policy() != Model.InputPolicy.EXACT || !recipe.value(value).descriptor().equals(descriptor))
                throw new IllegalArgumentException(name + "." + formal.name() + " requires the exact native inlet descriptor");
            if (markInlets) {
                actual = graph.alias(actual);
                inlets.add(marker(name + "/input/" + i, "ScopeInput", descriptor, actual));
            }
            local[value.value()] = actual;
        }
        var mode = host.modeInputIndex();
        if (piece.modeInputIndex().isPresent()) {
            var formal = recipe.inputs().get(piece.modeInputIndex().getAsInt());
            if (mode.isEmpty()) {
                mode = OptionalInt.of(graph.inputs.size());
                graph.input(recipe.value(formal).descriptor());
            }
            local[formal.value()] = graph.inputs.get(mode.getAsInt());
        }
        var owners = new HashMap<UUID, UUID>();
        var slots = new HashMap<>(host.stateSlots());
        var schemaEntries = new ArrayList<>(host.computation().schema().entries());
        var byName = bindings(host);
        var pieceState = piece.computation();
        var entries = pieceState.schema().entries();
        for (int i = 0; i < entries.size(); i++) {
            var entry = entries.get(i);
            var slot = piece.stateSlots().get(entry.name());
            var fresh = new Model.StateSlot(owners.computeIfAbsent(slot.ownerId(), ignored -> UUID.randomUUID()),
                    slot.localName(), slot.trainable(), slot.initialization());
            if (slots.putIfAbsent(entry.name(), fresh) != null)
                throw new IllegalArgumentException("State slot already belongs to the model: " + entry.name());
            var binding = pieceState.bindings().get(i);
            var formal = recipe.inputs().get(binding.inputIndex());
            int inputIndex = graph.inputs.size();
            local[formal.value()] = graph.input(entry.descriptor());
            var update = binding.updateIndex();
            if (update.isPresent()) update = OptionalInt.of(graph.published.size() + update.getAsInt() - pieceState.forwardOutputCount());
            byName.put(entry.name(), new StateBinding(inputIndex, update));
            schemaEntries.add(entry);
        }
        var rebound = InitializerAttributes.rebaseSeeds(declaration, piece.stateSlots(), owners, Map.of());
        var use = UnaryFragmentEdit.appendFragment(recipe, rebound, local, graph.values, graph.nodes, owners);
        var results = pieceState.graph().forwardOutputs().stream().map(value -> local[value.value()]).toList();
        var content = new ArrayList<>(use.children());
        content.addAll(inlets);
        var outputs = new ArrayList<ValueId>(pieceState.forwardOutputCount());
        var boundary = use.anchor();
        for (int i = 0; i < pieceState.forwardOutputCount(); i++) {
            var result = results.get(i);
            if (pieceState.forwardOutputCount() == 1) {
                var old = declaration.anchor().filter(candidate -> candidate.region().isEmpty()).orElse(null);
                if (old == null || !AuthoredModelEdit.isAliasOf(recipePorts, pieceState.graph().forwardOutputs().getFirst(),
                        old.result())) boundary = Optional.of(new Anchor(List.of(), graph.alias(result)));
                outputs.add(boundary.orElseThrow().result());
            } else if (use.children().stream().anyMatch(child -> (child.layer().kind().equals("ScopeOutput")
                    || child.layer().kind().equals("BlockOutput")) && child.anchor().filter(a -> a.region().isEmpty()
                    && a.result().equals(result)).isPresent())) {
                outputs.add(result);
            } else {
                var out = graph.alias(result);
                content.add(marker(name + "/output/" + i, "ScopeOutput", graph.descriptor(result), out));
                outputs.add(out);
            }
        }
        graph.published.addAll(results.subList(pieceState.forwardOutputCount(), results.size()));
        var layer = use.layer();
        use = new ModelStructure(new LayerInfo(name, layer.kind(), layer.inputs(), layer.outputs(), layer.stateNames()), content,
                use.attributes(), use.useId().or(() -> Optional.of(UUID.randomUUID())), use.stateUses(), boundary);
        var children = orderedChildren(root, use, before);
        var schema = new StateSchema(schemaEntries);
        var ports = schema.entries().stream().map(entry -> byName.get(entry.name())).toList();
        var rootLayer = root.layer();
        var tree = withLayer(root, new LayerInfo(rootLayer.name(), rootLayer.kind(), rootLayer.inputs(), rootLayer.outputs(),
                schema.entries().stream().map(StateEntry::name).toList()), children);
        return new Block(new Model.Source(graph.capture(schema, ports, host.outputNames().size()), tree,
                host.precision(), host.inputs(), host.outputNames(), mode, slots), outputs);
    }

    private static ModelStructure blockDeclaration(Model.Source source, AuthoredPorts ports) {
        var root = source.structure();
        if (root.layer().kind().equals("Sequential") && root.children().size() == 1) {
            var child = root.children().getFirst();
            if (child.layer().inputs().equals(root.layer().inputs()) && child.layer().outputs().equals(root.layer().outputs())
                    && source.outputNames().size() == 1
                    && child.anchor().filter(anchor -> anchor.region().isEmpty()).filter(anchor ->
                        AuthoredModelEdit.isAliasOf(ports,
                                source.computation().graph().forwardOutputs().getFirst(), anchor.result())).isPresent()
                    && !InitializerAttributes.hasSettings(root.attributes())
                    && root.attributes().keySet().stream().noneMatch(key -> key.startsWith("synaptik.state.init."))) return child;
        }
        return root;
    }

    private static List<ModelStructure> orderedChildren(ModelStructure root, ModelStructure use, UUID before) {
        var children = new ArrayList<>(root.children());
        int at = children.size();
        if (before == null) {
            while (at > 0) {
                var kind = children.get(at - 1).layer().kind();
                if (!kind.equals("ScopeInput") && !kind.equals("ScopeOutput")) break;
                at--;
            }
        } else {
            for (int i = 0; i < children.size(); i++) if (children.get(i).useId().filter(before::equals).isPresent()) {
                at = i;
                break;
            }
        }
        children.add(at, use);
        return children;
    }

    record ScalarOperand(ModelStructure use, ModelStructure.StateUse role, GraphNode consumer, int operand) {}

    static ScalarOperand scalarOperand(Model.Source source, UUID id, String role) {
        var use = wired(source).children().stream().filter(child -> child.useId().filter(id::equals).isPresent())
                .findFirst().orElseThrow(() -> new IllegalArgumentException("Expected a root layer"));
        if (use.anchor().isEmpty() || !use.anchor().get().region().isEmpty())
            throw new IllegalArgumentException("Expected an anchored root operation");
        AuthoredModelEdit.requireUniqueAnchor(source.structure(), use);
        var slot = use.stateUses().stream().filter(state -> role.equals(state.role())).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("No stored operand " + role));
        var state = source.computation();
        var entry = state.schema().entry(slot.slot());
        var binding = state.bindings().get(state.schema().indexOf(slot.slot()));
        var type = entry.descriptor();
        if (entry.role() != StateRole.BUFFER || binding.updateIndex().isPresent() || type.hasLogicalFormat()
                || !type.dataType().isFloating() || type.shape().rank() != 0)
            throw new IllegalArgumentException("Expected a read-only floating-point scalar");
        var ports = new AuthoredPorts(source.graph());
        var node = AuthoredModelEdit.find(source, id).node();
        int operand = role.equals("left") ? 0 : 1;
        if (use.layer().kind().equals("Clip") && primitive(node) instanceof IndexOperation.Contiguous) {
            var result = use.anchor().orElseThrow().result();
            var path = new ArrayList<ValueId>();
            path.add(result);
            path.add(node.inputs().getFirst());
            node = ports.producer(path.getLast());
            if (role.equals("lower") && primitive(node) instanceof ElementwiseOperation.Minimum) {
                path.add(node.inputs().getFirst());
                node = ports.producer(path.getLast());
            }
            UnaryFragmentPrivacy.require(source, source.graph(), List.of(), path.toArray(ValueId[]::new), null, result, ports, null);
        }
        boolean valid = switch (primitive(node)) {
            case Operation.Add _, Operation.Sub _, Operation.Mul _, Operation.Div _, ElementwiseOperation.Pow _ ->
                    role.equals("left") || role.equals("right");
            case ElementwiseOperation.NumericBinary.POWER -> role.equals("left") || role.equals("right");
            case ElementwiseOperation.Minimum _ -> role.equals("upper");
            case ElementwiseOperation.Maximum _ -> role.equals("lower");
            case null, default -> false;
        };
        if (!valid || !node.inputs().get(operand).equals(source.graph().inputs().get(binding.inputIndex())))
            throw new IllegalArgumentException("Cannot verify scalar operand " + role);
        return new ScalarOperand(use, slot, node, operand);
    }

    private static Operation primitive(GraphNode node) {
        return node != null && node.operation() instanceof GraphOperation.Primitive primitive ? primitive.operation() : null;
    }

    static Model.Source detachScalar(Model.Source host, ScalarOperand target) {
        var old = target.role().slot();
        var role = target.role().role();
        var input = target.consumer().inputs().get(target.operand());
        var slots = new HashMap<>(host.stateSlots());
        var fresh = new Model.StateSlot(UUID.randomUUID(), role, false, Optional.empty());
        var graph = new Assembly(host);
        boolean shared = graph.published.contains(input) || graph.nodes.stream().anyMatch(node -> {
            if (!node.id().equals(target.consumer().id())) return node.inputs().contains(input);
            return node.inputs().indexOf(input) != node.inputs().lastIndexOf(input);
        });
        if (!shared) {
            slots.put(old, fresh);
            return new Model.Source(host.computation(), host.structure(), host.precision(), host.inputs(),
                    host.outputNames(), host.modeInputIndex(), slots);
        }
        String base = old + "/copy";
        String name = base;
        for (int i = 2; slots.containsKey(name); i++) name = base + i;
        slots.put(name, fresh);
        var byName = bindings(host);
        byName.put(name, new StateBinding(graph.inputs.size(), OptionalInt.empty()));
        var entries = new ArrayList<>(host.computation().schema().entries());
        var descriptor = graph.descriptor(input);
        entries.add(new StateEntry(name, StateRole.BUFFER, descriptor));
        var node = target.consumer();
        var operands = new ArrayList<>(node.inputs());
        operands.set(target.operand(), graph.input(descriptor));
        graph.nodes.set(node.id().value(), new GraphNode(node.id(), node.operation(), operands, node.outputs()));

        var root = host.structure();
        var replacement = new ModelStructure.StateUse(role, name);
        var edited = AuthoredModelEdit.editUse(root, target.use().useId().orElseThrow(), use -> {
            var states = use.stateUses().stream().map(s -> s.equals(target.role()) ? replacement : s).toList();
            var layer = use.layer();
            var info = new LayerInfo(layer.name(), layer.kind(), layer.inputs(), layer.outputs(),
                    states.stream().map(ModelStructure.StateUse::slot).toList());
            var attributes = new HashMap<>(use.attributes());
            attributes.remove("stateName/" + role);
            return new ModelStructure(info, use.children(), attributes, use.useId(), states, use.anchor());
        });
        var schema = new StateSchema(entries);
        var ports = schema.entries().stream().map(entry -> byName.get(entry.name())).toList();
        var layer = root.layer();
        var info = new LayerInfo(layer.name(), layer.kind(), layer.inputs(), layer.outputs(),
                schema.entries().stream().map(StateEntry::name).toList());
        return new Model.Source(graph.capture(schema, ports, host.outputNames().size()), withLayer(root, info, edited.children()),
                host.precision(), host.inputs(), host.outputNames(), host.modeInputIndex(), slots);
    }

    private static Map<String, StateBinding> bindings(Model.Source source) {
        var bindings = new HashMap<String, StateBinding>();
        var computation = source.computation();
        for (int i = 0; i < computation.bindings().size(); i++)
            bindings.put(computation.schema().entries().get(i).name(), computation.bindings().get(i));
        return bindings;
    }

    record Inlet(AuthoredModelEdit.Use target, int index) {
        ValueId value() { return target.node().inputs().get(index); }

        Model.Source reconnect(Model.Source source, ValueId value) {
            if (!source.graph().value(value()).descriptor().equals(source.graph().value(value).descriptor()))
                throw new IllegalArgumentException("The connection must preserve the consumer's inlet descriptor");
            var operands = new ArrayList<>(target.node().inputs());
            operands.set(index, value);
            return AuthoredModelEdit.replace(source, target, target.node().operation(), operands);
        }
    }

    static Inlet inlet(Model.Source source, UUID id, int index) {
        boolean sequential = canWireSequential(source);
        var root = sequential ? source.structure() : wired(source);
        var declaration = root.children().stream().filter(child -> child.useId().filter(id::equals).isPresent()).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("Select a block directly in the model root"));
        var layer = declaration.layer();
        if (index < 0 || index >= layer.inputs().size() || layer.kind().equals("ScopeInput") || layer.kind().equals("ScopeOutput"))
            throw new IllegalArgumentException("Select a data inlet of a root block");
        var markers = declaration.children().stream().filter(child -> child.layer().kind().equals("ScopeInput")).toList();
        if (!markers.isEmpty()) {
            var marker = AuthoredModelEdit.markerInlet(source, declaration, index);
            if (!marker.region().isEmpty()
                    || !source.graph().value(marker.node().inputs().getFirst()).descriptor().equals(layer.inputs().get(index)))
                throw new IllegalArgumentException("Cannot verify a direct data operand at " + layer.name());
            requireUniqueInlet(root, marker.declaration(), sequential);
            return new Inlet(marker, 0);
        }
        var target = AuthoredModelEdit.find(source, id);
        var ports = new AuthoredPorts(source.graph());
        var data = ports.inputs(declaration);
        if (!target.region().isEmpty() || !data.equals(target.node().inputs()) || data.size() != layer.inputs().size()
                || !source.graph().value(data.get(index)).descriptor().equals(layer.inputs().get(index)))
            throw new IllegalArgumentException("Cannot verify a direct data operand at " + layer.name());
        requireUniqueInlet(root, declaration, sequential);
        return new Inlet(target, index);
    }

    private static void requireUniqueInlet(ModelStructure root, ModelStructure use, boolean sequential) {
        if (sequential) {
            // Conversion assigns the root a fresh publication alias; child anchors must still be unique.
            for (var child : root.children()) AuthoredModelEdit.requireUniqueAnchor(child, use);
        } else AuthoredModelEdit.requireUniqueAnchor(root, use);
    }

    static boolean canWireSequential(Model.Source source) {
        return source.structure().layer().kind().equals("Sequential") && source.outputNames().size() == 1;
    }

    static Model.Source wireForEdit(Model.Source source) {
        if (!canWireSequential(source)) {
            wired(source);
            return source;
        }
        // Keep the admitted computation and its anchored uses. Only add an independent public outlet.
        var graph = new Assembly(source);
        var publication = graph.alias(graph.published.getFirst());
        graph.published.set(0, publication);
        var root = source.structure();
        var layer = root.layer();
        var id = root.useId().or(() -> Optional.of(UUID.randomUUID()));
        var tree = new ModelStructure(new LayerInfo(layer.name(), "Wired", layer.inputs(), layer.outputs(), layer.stateNames()),
                root.children(), root.attributes(), id, root.stateUses(), Optional.of(new Anchor(List.of(), publication)));
        var computation = source.computation();
        return new Model.Source(graph.capture(computation.schema(), computation.bindings(), computation.forwardOutputCount()),
                tree, source.precision(), source.inputs(), source.outputNames(), source.modeInputIndex(), source.stateSlots());
    }

    private static ModelStructure wired(Model.Source source) {
        var root = source.structure();
        if (!root.layer().kind().equals("Wired")) throw new IllegalArgumentException("Native drafting requires an authored Wired root");
        return root;
    }

    private static ModelStructure marker(String name, String kind, TensorDescriptor descriptor, ValueId value) {
        return new ModelStructure(new LayerInfo(name, kind, List.of(descriptor), List.of(descriptor), List.of()),
                List.of(), Map.of(), Optional.of(UUID.randomUUID()), List.of(), Optional.of(new Anchor(List.of(), value)));
    }

    private static ModelStructure withLayer(ModelStructure original, LayerInfo layer, List<ModelStructure> children) {
        return new ModelStructure(layer, children, original.attributes(), original.useId(), original.stateUses(), original.anchor());
    }

    private static final class Assembly {
        final ArrayList<GraphValue> values;
        final ArrayList<GraphNode> nodes;
        final ArrayList<ValueId> inputs;
        final ArrayList<ValueId> published;

        Assembly() {
            values = new ArrayList<>();
            nodes = new ArrayList<>();
            inputs = new ArrayList<>();
            published = new ArrayList<>();
        }

        Assembly(Model.Source source) {
            var graph = source.graph();
            values = new ArrayList<>(graph.values());
            nodes = new ArrayList<>(graph.nodes());
            inputs = new ArrayList<>(graph.inputs());
            published = new ArrayList<>(source.computation().graph().forwardOutputs());
        }

        TensorDescriptor descriptor(ValueId id) { return values.get(id.value()).descriptor(); }

        ValueId input(TensorDescriptor descriptor) {
            var value = value(descriptor);
            inputs.add(value);
            return value;
        }

        ValueId alias(ValueId from) {
            var result = value(descriptor(from));
            nodes.add(new GraphNode(new NodeId(nodes.size()), new GraphOperation.Alias(), List.of(from), List.of(result)));
            return result;
        }

        private ValueId value(TensorDescriptor descriptor) {
            var id = new ValueId(values.size());
            values.add(new GraphValue(id, descriptor));
            return id;
        }

        StatefulGraph capture(StateSchema schema, List<StateBinding> bindings, int outputs) {
            var graph = new Graph(values, nodes, inputs, published.stream().distinct().toList());
            return new StatefulGraph(new CapturedGraph(graph, published, List.of()), schema, bindings, outputs);
        }
    }
}
