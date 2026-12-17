package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphBinding;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.internal.MergePlan;
import io.github.pho001.synaptik.nn.internal.RepeatPlan;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.UUID;
import java.util.function.Supplier;
import java.util.stream.IntStream;

/** Builder-local symbolic assembly. No part of this trace is retained by a built model. */
final class ModelAuthoring {
    private final Map<String, Tensor> state;
    private final Map<String, Tensor> updates = new LinkedHashMap<>();
    private final Map<String, Model.StateSlot> slots = new LinkedHashMap<>();
    private final Set<String> declaredSlots = new HashSet<>();
    private final Set<Tensor> aliases = Collections.newSetFromMap(new IdentityHashMap<>());
    private final Set<Tensor> closedIdentities = new LinkedHashSet<>();
    private Tensor mode;
    private boolean hasOpaqueCallbacks;

    ModelAuthoring(Map<String, Tensor> state) { this.state = state; }

    void retainClosed(List<Tensor> operands, List<Tensor> results) {
        CallbackExpressions.retainClosed(operands, results, closedIdentities);
    }

    record Use(LayerInfo layer, UUID id, Tensor result, List<ModelStructure.StateUse> stateUses,
               List<Use> children, Map<String, String> attributes) {
        Use(LayerInfo layer, UUID id, Tensor result, List<ModelStructure.StateUse> stateUses, List<Use> children) {
            this(layer, id, result, stateUses, children, Map.of());
        }
        static Use leaf(LayerInfo layer, Tensor result, List<ModelStructure.StateUse> stateUses) {
            return new Use(layer, UUID.randomUUID(), result, stateUses, List.of());
        }

        Use identified() {
            return id == null ? new Use(layer, UUID.randomUUID(), result, stateUses, children, attributes) : this;
        }

        boolean hasResult(Tensor value) {
            if (result == value) return true;
            for (Use child : children)
                if (child.hasResult(value)) return true;
            return false;
        }
    }

    record Applied(Tensor output, Use use) {}

    private record AppliedBlock(List<Tensor> outputs, Use use) {}

    Tensor state(String name) { return LayerState.current(name, state, updates); }

    Tensor mode() {
        if (mode == null) mode = Tensor.input(DataType.BOOL, Shape.scalar());
        return mode;
    }

    // Tensor has no Alias operation. Use a distinct, descriptor-preserving producer only during
    // capture, then replace exactly those marked producers by authored IR aliases.
    Tensor alias(Tensor operand) {
        Tensor marker = TensorProducer.replay(new IndexOperation.Contiguous(), List.of(operand),
                List.of(operand.descriptor())).output(0);
        aliases.add(marker);
        return marker;
    }

    Applied dropout(Tensor input, LayerInfo layer, String name, double probability, long seed) {
        Tensor rng = state(name);
        var yes = List.of(Tensor.input(input.descriptor()), Tensor.input(rng.descriptor()));
        var drawn = new TensorProducer(new StructuredOperation.Dropout(probability), yes).outputs();
        var no = List.of(Tensor.input(input.descriptor()), Tensor.input(rng.descriptor()));
        var result = If.apply(mode(), List.of(input, rng),
                FunctionBody.recomputing(yes, List.of(drawn.getFirst(), drawn.get(2))),
                FunctionBody.recomputing(no, no));
        updates.put(name, result.get(1));
        var rngUse = declare(UUID.randomUUID(), "rng", name, Optional.of(new Model.InitializationRecipe.Rng(seed)));
        return new Applied(result.getFirst(), Use.leaf(layer, result.getFirst(), List.of(rngUse)));
    }

    Use affineUse(LayerInfo layer, Tensor result, String weight, String bias, Map<String, String> attributes,
                  boolean ownsParameters) {
        UUID owner = UUID.randomUUID();
        var weightUse = stateUse(owner, "weight", weight, Optional.empty(), ownsParameters);
        var uses = bias == null ? List.of(weightUse)
                : List.of(weightUse, stateUse(owner, "bias", bias, Optional.empty(), ownsParameters));
        return new Use(layer, UUID.randomUUID(), result, uses, List.of(), attributes);
    }

    Use recurrentUse(LayerInfo layer, Map<String, String> options, List<Tensor> outputs) {
        UUID owner = UUID.randomUUID();
        var roles = layer.stateNames().stream().map(slot ->
                declare(owner, slot.substring(layer.name().length() + 1), slot, Optional.empty())).toList();
        var hidden = recurrentOutput(layer.name(), "finalHidden", outputs.get(1));
        var selected = outputs.size() == 3 ? List.of(hidden, recurrentOutput(layer.name(), "finalCell", outputs.get(2)))
                : List.of(hidden);
        var attributes = new LinkedHashMap<>(options);
        attributes.put("outputRole", "sequence");
        return new Use(layer, UUID.randomUUID(), outputs.getFirst(), roles, selected, attributes);
    }

    private static Use recurrentOutput(String name, String role, Tensor output) {
        var port = new LayerInfo(name + "/" + role, "RecurrentOutput", List.of(), List.of(output.descriptor()), List.of());
        return new Use(port, UUID.randomUUID(), output, List.of(), List.of(), Map.of("outputRole", role));
    }

    private ModelStructure.StateUse declare(UUID owner, String role, String slot,
                                            Optional<Model.InitializationRecipe> initialization) {
        return stateUse(owner, role, slot, initialization, true);
    }

    private ModelStructure.StateUse stateUse(UUID owner, String role, String slot,
                                             Optional<Model.InitializationRecipe> initialization, boolean declared) {
        // Caller-supplied leaves and opaque references have an identity, but must
        // not steal ownership or an initializer from the family that declares the slot.
        if (declared && declaredSlots.add(slot)) slots.put(slot, new Model.StateSlot(owner, role, false, initialization));
        else if (!slots.containsKey(slot)) slots.put(slot, new Model.StateSlot(owner, role, false, initialization));
        return new ModelStructure.StateUse(role, slot);
    }

    Use opaque(LayerInfo layer, Tensor result, Map<String, String> roles) {
        hasOpaqueCallbacks = true;
        UUID owner = UUID.randomUUID();
        var uses = new ArrayList<ModelStructure.StateUse>(roles.size());
        roles.forEach((role, name) -> uses.add(stateUse(owner, role, name, Optional.empty(), false)));
        return Use.leaf(new LayerInfo(layer.name(), "Opaque", layer.inputs(), layer.outputs(), layer.stateNames()),
                result, uses);
    }

    static Model captureEmptyRepeat(Model model, String name) {
        var author = new ModelAuthoring(model.stateInputs());
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var outputs = new ArrayList<Tensor>(inputs.size());
        var inlets = new ArrayList<Model.DataInput>(inputs.size());
        var children = new ArrayList<Use>(inputs.size());
        for (int i = 0; i < inputs.size(); i++) {
            var in = inputs.get(i);
            var result = author.alias(in);
            var descriptor = List.of(in.descriptor());
            var port = new LayerInfo(name + "/output/" + i, "RepeatPort", descriptor, descriptor, List.of());
            children.add(new Use(port, UUID.randomUUID(), result, List.of(), List.of(), Map.of("outputIndex", Integer.toString(i))));
            inlets.add(new Model.DataInput(i == 0 ? "input" : "input/" + i, i, Model.InputPolicy.EXACT));
            outputs.add(result);
        }
        var layer = new LayerInfo(name, "Repeat", model.inputDescriptors(), model.outputDescriptors(), List.of());
        var attributes = Map.of("count", "0", "sharing", "shared");
        var old = model.withInspection(List.of(layer), new ModelStructure(layer, List.of(), attributes));
        return author.capture(old, inputs, inlets, outputs, new Use(layer, UUID.randomUUID(), null, List.of(), children, attributes), Set.of());
    }

    static Model captureMerge(Model model, MergePlan plan) {
        var author = new ModelAuthoring(model.stateInputs());
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var hierarchy = model.structure();
        var operands = new Tensor[plan.branches().size()];
        var uses = new ArrayList<Use>(operands.length + 1);
        for (int i = 0; i < operands.length; i++) {
            Model child = plan.branches().get(i).model();
            var boundary = hierarchy.children().get(i);
            String scope = boundary.layer().name();
            var names = plan.state().names(child);
            var applied = author.child(child, boundary.layer(), inputs, inputs.getFirst(), names, scope + "/", 0);
            var use = applied.use();
            Tensor output = applied.output();
            if (use.layer().kind().equals("Sequential") && use.children().size() == 1
                    && use.children().getFirst().layer().name().equals(scope + "/layers/0")
                    && use.children().getFirst().result() == output
                    && use.stateUses().isEmpty() && !AuthoredLinear.hasSlotRecipes(use.attributes())) {
                var step = use.children().getFirst();
                var layer = step.layer();
                var renamed = new LayerInfo(scope, layer.kind(), layer.inputs(), layer.outputs(), layer.stateNames());
                use = new Use(renamed, step.id(), step.result(), step.stateUses(), step.children(), step.attributes());
            } else if (use.result() == null || use.layer().kind().equals("Sequential")) {
                Tensor anchor = null;
                if (use.result() != null || !use.hasResult(output)) {
                    anchor = author.alias(output);
                    output = anchor;
                }
                use = new Use(boundary.layer(), UUID.randomUUID(), anchor, List.of(), List.of(use), boundary.attributes());
            }
            uses.add(use);
            operands[i] = output;
        }
        Tensor output = plan.combine(operands);
        var merge = hierarchy.children().getLast();
        uses.add(new Use(merge.layer(), UUID.randomUUID(), output, List.of(), List.of(), merge.attributes()));
        var root = new Use(hierarchy.layer(), UUID.randomUUID(), null, List.of(), uses, hierarchy.attributes());
        return author.capture(model, inputs, exactPorts(inputs.size()), output, root, Set.of());
    }

    static Model captureRepeat(Model model, RepeatPlan plan) {
        var author = new ModelAuthoring(model.stateInputs());
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var hierarchy = model.structure();
        var blocks = plan.blocks();
        var uses = new ArrayList<Use>(blocks.size());
        var values = inputs;
        for (int i = 0; i < blocks.size(); i++) {
            var block = blocks.get(i);
            var layer = hierarchy.children().get(i).layer();
            var applied = author.childBlock(block, layer, values, values.getFirst(), plan.state().names(block),
                    plan.name() + "/" + i + "/", 0, values.size());
            values = applied.outputs();
            uses.add(applied.use().identified());
        }
        try {
            for (var name : author.updates.keySet()) LayerState.requireMutableControlState(model.schema().entry(name));
        } catch (IllegalArgumentException invalidTraining) {
            // Keep the original inference usable; RepeatPlan will reject the training write.
            throw new UnsupportedOperationException(invalidTraining.getMessage(), invalidTraining);
        }
        var root = new Use(hierarchy.layer(), UUID.randomUUID(), null, List.of(), uses, hierarchy.attributes());
        return author.capture(model, inputs, exactPorts(inputs.size()), values, root, Set.of());
    }

    private static List<Model.DataInput> exactPorts(int count) {
        var ports = new ArrayList<Model.DataInput>(count);
        for (int i = 0; i < count; i++)
            ports.add(new Model.DataInput(i == 0 ? "input" : "input/" + i, i, Model.InputPolicy.EXACT));
        return ports;
    }

    Applied child(Model child, LayerInfo layer, List<Tensor> data, Tensor prototypeActivation,
                  Map<String, String> names, String prefix, int outputIndex) {
        var block = childBlock(child, layer, data, prototypeActivation, names, prefix, outputIndex, outputIndex + 1);
        return new Applied(block.outputs().getFirst(), block.use());
    }

    private AppliedBlock childBlock(Model child, LayerInfo layer, List<Tensor> data, Tensor prototypeActivation,
                                    Map<String, String> names, String prefix, int firstOutput, int endOutput) {
        if (child.source().isPresent()) return embed(child, data, names, prefix, firstOutput, endOutput);
        if (!child.hasExplicitDefinition())
            throw new UnsupportedOperationException("Child does not provide an authored source: " + layer.name());
        try {
            return opaqueChild(child, layer, data, prototypeActivation, names, firstOutput, endOutput);
        } catch (IllegalArgumentException unsupported) {
            throw new UnsupportedOperationException("Cannot bind Java callback at " + layer.name(), unsupported);
        }
    }

    /** Embeds an authored child's root values, retaining alias and mode boundaries. */
    private AppliedBlock embed(Model child, List<Tensor> data, Map<String, String> names, String prefix,
                               int firstOutput, int endOutput) {
        var source = child.source().orElseThrow();
        Graph graph = source.graph();
        var structure = source.structure();
        boolean scoped = source.computation().forwardOutputCount() == 1 && structure.anchor().isEmpty()
                && structure.layer().kind().equals("Sequential");
        boolean trackInputs = scoped && containsEditableTuple(structure);
        var scopeInputs = trackInputs ? new ArrayList<Use>(data.size()) : null;
        var inputs = new Tensor[graph.inputs().size()];
        for (int i = 0; i < data.size(); i++) {
            var value = data.get(i);
            if (scopeInputs != null) {
                value = alias(value);
                var descriptor = List.of(value.descriptor());
                scopeInputs.add(Use.leaf(new LayerInfo(prefix + structure.layer().name() + "/input/" + i,
                        "ScopeInput", descriptor, descriptor, List.of()), value, List.of()));
            }
            inputs[source.inputs().get(i).graphInputIndex()] = value;
        }
        source.modeInputIndex().ifPresent(index -> inputs[index] = mode());
        var entries = source.computation().schema().entries();
        var owners = new LinkedHashMap<UUID, UUID>();
        for (int i = 0; i < entries.size(); i++) {
            String local = entries.get(i).name();
            String name = names.get(local);
            inputs[source.computation().bindings().get(i).inputIndex()] = state(name);
            var slot = source.stateSlots().get(local);
            var prior = slots.get(name);
            boolean declared = child.declaresAuthoredSlot(local);
            boolean newlyDeclared = declared && declaredSlots.add(name);
            if (prior == null || newlyDeclared) {
                // A reference does not establish ownership. Previously owned shared slots
                // keep their owners without making the child's fresh slots belong to them.
                UUID owner = owners.computeIfAbsent(slot.ownerId(), key -> UUID.randomUUID());
                slots.put(name, new Model.StateSlot(owner, slot.localName(), slot.trainable(), slot.initialization()));
            }
        }
        Tensor[] tensors = expressions(graph, List.of(inputs), true);
        var publications = source.computation().graph().forwardOutputs();
        AuthoredPorts producerIndex = null;
        for (int i = 0; i < entries.size(); i++) {
            var binding = source.computation().bindings().get(i);
            if (binding.updateIndex().isEmpty()) continue;
            var result = publications.get(binding.updateIndex().getAsInt());
            var updated = tensors[result.value()];
            var previous = inputs[binding.inputIndex()];
            if (updated != previous) {
                if (source.modeInputIndex().isPresent() && producerIndex == null) producerIndex = new AuthoredPorts(graph);
                if (producerIndex == null || !modeGated(source, producerIndex, result, binding.inputIndex()))
                    updated = trainingUpdate(updated, previous);
            }
            updates.put(names.get(entries.get(i).name()), updated);
        }
        var outputs = select(tensors, publications.subList(firstOutput, endOutput));
        var use = importUses(structure.rebase(prefix, names), tensors);
        if (scoped && (trackInputs || !endsAt(use, outputs.getFirst()))) {
            // Preserve the actual publication, which need not be the last declared operation.
            // Editable tuple projections also need exact formals to distinguish a changed
            // internal port from a change at the group's own boundary.
            var children = use.children();
            if (scopeInputs != null) {
                var boundary = new ArrayList<Use>(children.size() + scopeInputs.size());
                boundary.addAll(children);
                boundary.addAll(scopeInputs);
                children = boundary;
            }
            var output = alias(outputs.getFirst());
            use = new Use(use.layer(), use.id(), output, use.stateUses(), children, use.attributes()).identified();
            outputs = List.of(output);
        }
        return new AppliedBlock(outputs, use);
    }

    private Tensor trainingUpdate(Tensor updated, Tensor previous) {
        if (!updated.descriptor().equals(previous.descriptor()))
            throw new UnsupportedOperationException("Mode-dependent state needs identical descriptors");
        var yes = Tensor.input(updated.descriptor());
        var no = Tensor.input(previous.descriptor());
        return If.apply(mode(), List.of(updated, previous),
                FunctionBody.recomputing(List.of(yes, Tensor.input(previous.descriptor())), List.of(yes)),
                FunctionBody.recomputing(List.of(Tensor.input(updated.descriptor()), no), List.of(no))).getFirst();
    }

    private static boolean modeGated(Model.Source source, AuthoredPorts ports, ValueId result, int statePort) {
        var producer = ports.producer(result);
        var graph = source.graph();
        if (producer == null || !(producer.operation() instanceof GraphOperation.If branch)
                || !producer.inputs().getFirst().equals(graph.inputs().get(source.modeInputIndex().getAsInt())))
            return false;
        var fallback = branch.whenFalse();
        var local = fallback.results().get(producer.outputs().indexOf(result));
        int formal = fallback.graph().inputs().indexOf(local);
        return formal >= 0 && producer.inputs().get(formal + 1).equals(graph.inputs().get(statePort));
    }

    private static boolean containsEditableTuple(ModelStructure use) {
        var kind = use.layer().kind();
        if (kind.equals("Projection") || kind.equals("RepeatPort")) return true;
        for (var child : use.children()) if (containsEditableTuple(child)) return true;
        return false;
    }

    private static boolean endsAt(Use use, Tensor output) {
        while (use.result() == null && !use.children().isEmpty()) {
            switch (use.layer().kind()) {
                case "Sequential", "Branch", "Merging" -> use = use.children().getLast();
                default -> { return false; }
            }
        }
        return use.result() == output;
    }

    /** Traces both phases of an explicitly declared Java child in one opaque call. */
    private AppliedBlock opaqueChild(Model child, LayerInfo layer, List<Tensor> data, Tensor prototypeActivation,
                                     Map<String, String> names, int firstOutput, int endOutput) {
        var roles = new LinkedHashMap<String, String>();
        child.schema().entries().forEach(entry -> roles.put(entry.name(), names.get(entry.name())));
        var actuals = new ArrayList<>(data);
        roles.values().forEach(name -> actuals.add(state(name)));
        var prototypeData = new ArrayList<>(data);
        prototypeData.set(0, prototypeActivation);
        var prototypePorts = new ArrayList<>(prototypeData);
        prototypePorts.addAll(child.stateInputs().values());
        var prototypeInference = traceCallback(layer.name(), () -> child.forward(prototypeData, ForwardMode.INFERENCE));
        var prototypeTraining = traceCallback(layer.name(), () -> child.forward(prototypeData, ForwardMode.TRAINING));
        var inferenceFormals = actuals.stream().map(tensor -> Tensor.input(tensor.descriptor())).toList();
        var trainingFormals = actuals.stream().map(tensor -> Tensor.input(tensor.descriptor())).toList();
        var inference = traceCallback(layer.name(),
                () -> callChild(child, data.size(), inferenceFormals, ForwardMode.INFERENCE));
        var training = traceCallback(layer.name(),
                () -> callChild(child, data.size(), trainingFormals, ForwardMode.TRAINING));
        if (!prototypeTraining.updates().keySet().equals(training.updates().keySet()))
            throw new IllegalArgumentException("Opaque state publications change across the declared boundary: " + layer.name());
        var trainingResults = new ArrayList<>(training.outputs().subList(firstOutput, endOutput));
        var inferenceResults = new ArrayList<>(inference.outputs().subList(firstOutput, endOutput));
        var prototypeTrainingResults = new ArrayList<>(prototypeTraining.outputs().subList(firstOutput, endOutput));
        var prototypeInferenceResults = new ArrayList<>(prototypeInference.outputs().subList(firstOutput, endOutput));
        var updateNames = new ArrayList<String>();
        int port = data.size();
        for (String local : roles.keySet()) {
            Tensor update = training.updates().get(local);
            if (update != null) {
                trainingResults.add(update);
                inferenceResults.add(inferenceFormals.get(port));
                prototypeTrainingResults.add(prototypeTraining.updates().get(local));
                prototypeInferenceResults.add(prototypePorts.get(port));
                updateNames.add(roles.get(local));
            }
            port++;
        }
        retainClosed(prototypePorts, prototypeTrainingResults);
        retainClosed(prototypePorts, prototypeInferenceResults);
        verifyTrace(layer.name(), prototypePorts, prototypeTrainingResults, trainingFormals, trainingResults);
        verifyTrace(layer.name(), prototypePorts, prototypeInferenceResults, inferenceFormals, inferenceResults);
        probeChildAliases(child, layer.name(), data.size(), inferenceFormals, ForwardMode.INFERENCE);
        probeChildAliases(child, layer.name(), data.size(), trainingFormals, ForwardMode.TRAINING);
        var outputs = If.apply(mode(), actuals,
                FunctionBody.recomputing(trainingFormals, TensorExpressions.isolate(trainingResults)),
                FunctionBody.recomputing(inferenceFormals, TensorExpressions.isolate(inferenceResults)));
        int resultCount = endOutput - firstOutput;
        for (int i = 0; i < updateNames.size(); i++) updates.put(updateNames.get(i), outputs.get(resultCount + i));
        var results = outputs.subList(0, resultCount);
        if (resultCount == 1) return new AppliedBlock(results, opaque(layer, results.getFirst(), roles));
        var opaque = opaque(layer, null, roles);
        var ports = new ArrayList<Use>(resultCount);
        for (int i = 0; i < resultCount; i++) {
            var result = results.get(i);
            var boundary = new LayerInfo(layer.name() + "/output/" + (firstOutput + i), "OpaqueOutput",
                    layer.inputs(), List.of(result.descriptor()), List.of());
            ports.add(Use.leaf(boundary, result, List.of()));
        }
        return new AppliedBlock(results, new Use(opaque.layer(), opaque.id(), null, opaque.stateUses(), ports));
    }

    private static void probeChildAliases(Model child, String name, int dataCount, List<Tensor> formals, ForwardMode phase) {
        var states = formals.subList(dataCount, formals.size());
        CallbackAliases.verify(formals.subList(0, dataCount), states, aliased -> {
            var ports = new ArrayList<>(aliased);
            ports.addAll(states);
            traceCallback(name, () -> callChild(child, dataCount, ports, phase));
        });
    }

    private static ForwardResult callChild(Model child, int dataCount, List<Tensor> formals, ForwardMode phase) {
        var state = new LinkedHashMap<String, Tensor>();
        int port = dataCount;
        for (var entry : child.schema().entries()) state.put(entry.name(), formals.get(port++));
        return child.traceDefinition(formals.subList(0, dataCount), state, phase);
    }

    private static Use importUses(ModelStructure node, Tensor[] tensors) {
        Tensor result = node.anchor().map(anchor -> {
            if (!anchor.region().isEmpty()) throw new UnsupportedOperationException("Cannot import a region-local authored use");
            return tensors[anchor.result().value()];
        }).orElse(null);
        return new Use(node.layer(), node.useId().isPresent() ? UUID.randomUUID() : null, result,
                node.stateUses(), node.children().stream().map(child -> importUses(child, tensors)).toList(), node.attributes());
    }

    private Tensor[] expressions(Graph graph, List<Tensor> inputs, boolean preserveAliases) {
        var values = new Tensor[graph.values().size()];
        for (int i = 0; i < inputs.size(); i++) values[graph.inputs().get(i).value()] = inputs.get(i);
        for (var node : graph.nodes()) {
            var operands = select(values, node.inputs());
            var results = switch (node.operation()) {
                case GraphOperation.Alias ignored -> preserveAliases ? List.of(alias(operands.getFirst())) : operands;
                case GraphOperation.Primitive primitive -> TensorProducer.replay(primitive.operation(), operands,
                        node.outputs().stream().map(id -> graph.value(id).descriptor()).toList()).outputs();
                case GraphOperation.If branch -> If.apply(operands.getFirst(), operands.subList(1, operands.size()),
                        body(branch.whenTrue()), body(branch.whenFalse()));
                default -> throw new IllegalArgumentException("Cannot import authored operation: " + node.operation());
            };
            for (int i = 0; i < results.size(); i++) values[node.outputs().get(i).value()] = results.get(i);
        }
        return values;
    }

    private FunctionBody body(GraphRegion region) {
        var graph = region.graph();
        var formals = graph.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
        // Imported uses cannot anchor region-local values yet; a local alias needs no capture marker.
        return FunctionBody.recomputing(formals, select(expressions(graph, formals, false), region.results()));
    }

    private static List<Tensor> select(Tensor[] values, List<ValueId> ids) {
        return ids.stream().map(id -> values[id.value()]).toList();
    }

    Model capture(Model model, List<Tensor> inputs, List<Model.DataInput> ports, Tensor output, Use root,
                  Set<String> suppliedInitialization) {
        return capture(model, inputs, ports, List.of(output), root, suppliedInitialization);
    }

    private Model capture(Model model, List<Tensor> inputs, List<Model.DataInput> ports, List<Tensor> outputs, Use root,
                          Set<String> suppliedInitialization) {
        var declared = new ArrayList<>(inputs);
        OptionalInt modeIndex = OptionalInt.empty();
        if (mode != null) {
            modeIndex = OptionalInt.of(declared.size());
            declared.add(mode);
        }
        declared.addAll(state.values());
        var retained = new LinkedHashSet<Tensor>();
        retain(root, retained);
        retained.removeAll(outputs);
        var roots = new ArrayList<Tensor>(retained.size() + outputs.size());
        roots.addAll(outputs);
        roots.addAll(retained);
        var selected = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        selected.addAll(roots);
        selected.addAll(aliases);
        var mapped = StateCapture.captureForwardWithValues(CaptureRequest.forward(roots).withInputs(declared),
                model.schema(), state, updates, selected);
        var captured = mapped.graph();
        var graph = captured.graph().graph();
        var aliasValues = new HashSet<ValueId>();
        for (Tensor alias : aliases) {
            ValueId value = mapped.values().get(alias);
            if (value != null) aliasValues.add(value);
        }
        var nodes = graph.nodes().stream().map(node -> aliasValues.contains(node.outputs().getFirst())
                ? new GraphNode(node.id(), new GraphOperation.Alias(), node.inputs(), node.outputs()) : node).toList();
        var original = captured.graph().forwardOutputs();
        var publications = new ArrayList<ValueId>(original.size() - retained.size());
        publications.addAll(original.subList(0, outputs.size()));
        publications.addAll(original.subList(roots.size(), original.size()));
        var oldBindings = captured.bindings();
        var bindings = oldBindings.stream().map(binding -> new StateBinding(binding.inputIndex(),
                binding.updateIndex().isPresent() ? OptionalInt.of(binding.updateIndex().getAsInt() - retained.size())
                        : OptionalInt.empty())).toList();
        graph = new Graph(graph.values(), nodes, graph.inputs(), List.copyOf(new LinkedHashSet<>(publications)));
        var literals = new boolean[graph.values().size()];
        if (modeIndex.isPresent()) literals[graph.inputs().get(modeIndex.getAsInt()).value()] = true;
        checkBindable(graph, literals);
        var computation = new StatefulGraph(new CapturedGraph(graph, publications, List.of()), model.schema(), bindings, outputs.size());
        var trainable = new HashSet<>(model.trainableParameters());
        var stateSlots = new LinkedHashMap<String, Model.StateSlot>();
        for (var entry : model.schema().entries()) {
            String name = entry.name();
            var slot = slots.get(name);
            stateSlots.put(name, slot == null
                    ? new Model.StateSlot(UUID.randomUUID(), name, trainable.contains(name), Optional.empty())
                    : new Model.StateSlot(slot.ownerId(), slot.localName(), trainable.contains(name),
                            suppliedInitialization.contains(name) ? Optional.empty() : slot.initialization()));
        }
        var tree = Model.withTrainableOrder(structure(root, mapped.values(), suppliedInitialization),
                model.schema(), stateSlots, model.trainableParameters());
        var names = outputs.size() == 1 ? List.of("output")
                : IntStream.range(0, outputs.size()).mapToObj(index -> "output/" + index).toList();
        var source = new Model.Source(computation, tree, model.precision(), ports, names, modeIndex, stateSlots);
        var authored = model.withSource(source, declaredSlots);
        if (hasOpaqueCallbacks) {
            try {
                // Check both complete forward paths as well as local callback capture.
                verifyForwardModes(model, authored, inputs);
                // A caller can pass a canonical state leaf or an expression the callback
                // closed over. Tensor identities not present in the declared or captured
                // computation are not part of the authored contract.
                var fixed = new LinkedHashSet<>(model.stateInputs().values());
                fixed.addAll(closedIdentities);
                CallbackAliases.verify(inputs, fixed, aliased -> verifyForwardModes(model, authored, aliased));
            } catch (IllegalArgumentException unsupported) {
                throw new UnsupportedOperationException("Cannot bind the complete Java forward", unsupported);
            }
        }
        return authored;
    }

    private static void verifyForwardModes(Model original, Model authored, List<Tensor> inputs) {
        verifyForward(original, authored, inputs, ForwardMode.INFERENCE);
        verifyForward(original, authored, inputs, ForwardMode.TRAINING);
    }

    private static void verifyForward(Model original, Model authored, List<Tensor> inputs, ForwardMode mode) {
        String boundary = "model " + mode;
        var legacy = traceCallback(boundary, () -> original.forward(inputs, mode));
        var replay = authored.forward(inputs, mode);
        if (!legacy.updates().keySet().equals(replay.updates().keySet()))
            throw new IllegalArgumentException("Authored state publications differ from Java forward in " + mode);
        var ports = new ArrayList<Tensor>(inputs.size() + original.stateInputs().size());
        // A caller can differentiate with respect to the argument even when it has a producer.
        // Leave the boundary explicit to detect whether replay loses such an aliased edge.
        ports.addAll(inputs);
        ports.addAll(original.stateInputs().values());
        var legacyOutputs = new ArrayList<>(legacy.outputs());
        var replayOutputs = new ArrayList<>(replay.outputs());
        for (var entry : original.schema().entries()) {
            var name = entry.name();
            var update = legacy.updates().get(name);
            if (update != null) {
                legacyOutputs.add(update);
                replayOutputs.add(replay.updates().get(name));
            }
        }
        verifyTrace(boundary, ports, legacyOutputs, ports, replayOutputs, true);
    }

    private static void retain(Use use, Set<Tensor> retained) {
        if (use.result() != null) retained.add(use.result());
        for (var child : use.children()) retain(child, retained);
    }

    private static ModelStructure structure(Use use, Map<Tensor, ValueId> ids, Set<String> suppliedInitialization) {
        Optional<ModelStructure.Anchor> anchor = Optional.empty();
        if (use.result() != null) {
            var id = ids.get(use.result());
            if (id == null) throw new IllegalStateException("Missing authored anchor: " + use.layer().name());
            anchor = Optional.of(new ModelStructure.Anchor(List.of(), id));
        }
        return new ModelStructure(use.layer(),
                use.children().stream().map(child -> structure(child, ids, suppliedInitialization)).toList(),
                AuthoredLinear.withoutRecipes(use.attributes(), use.stateUses(), suppliedInitialization),
                Optional.ofNullable(use.id()), use.stateUses(), anchor);
    }

    // GraphBinding can replay only primitives, aliases and Ifs that will have literal predicates.
    private static void checkBindable(Graph graph, boolean[] literal) {
        for (var node : graph.nodes()) {
            switch (node.operation()) {
                case GraphOperation.Primitive primitive -> {
                    if (primitive.operation() instanceof Operation.Full)
                        literal[node.outputs().getFirst().value()] = true;
                }
                case GraphOperation.Alias ignored ->
                        literal[node.outputs().getFirst().value()] = literal[node.inputs().getFirst().value()];
                case GraphOperation.If branch -> {
                    if (!literal[node.inputs().getFirst().value()] || !branch.whenTrue().residuals().isEmpty()
                            || !branch.whenFalse().residuals().isEmpty())
                        throw new UnsupportedOperationException("Authored If requires a literal mode or constant predicate");
                    var yes = checkBranch(branch.whenTrue(), node, literal);
                    var no = checkBranch(branch.whenFalse(), node, literal);
                    for (int i = 0; i < node.outputs().size(); i++)
                        literal[node.outputs().get(i).value()] = yes[branch.whenTrue().results().get(i).value()]
                                && no[branch.whenFalse().results().get(i).value()];
                }
                default -> throw new UnsupportedOperationException("Cannot bind authored operation: " + node.operation());
            }
        }
    }

    private static boolean[] checkBranch(GraphRegion region, GraphNode call, boolean[] enclosing) {
        var graph = region.graph();
        var literal = new boolean[graph.values().size()];
        for (int i = 0; i < graph.inputs().size(); i++)
            literal[graph.inputs().get(i).value()] = enclosing[call.inputs().get(i + 1).value()];
        checkBindable(graph, literal);
        return literal;
    }

    static <T> T traceCallback(String name, Supplier<T> trace) {
        try {
            return Objects.requireNonNull(trace.get(), "traced callback result");
        } catch (RuntimeException failure) {
            // The original Java inference path has already succeeded. An attempt to trace
            // this same callback with independent formals does not invalidate that path.
            throw new UnsupportedOperationException("Cannot capture Java callback at " + name, failure);
        }
    }

    /** Compare closed graphs at one boundary, preserving any aliases observed by the original call. */
    static void verifyTrace(String name, List<Tensor> prototypeInputs, List<Tensor> prototypeOutputs,
                            List<Tensor> trialInputs, List<Tensor> trialOutputs) {
        verifyTrace(name, prototypeInputs, prototypeOutputs, trialInputs, trialOutputs, false);
    }

    private static void verifyTrace(String name, List<Tensor> prototypeInputs, List<Tensor> prototypeOutputs,
                                    List<Tensor> trialInputs, List<Tensor> trialOutputs, boolean boundForward) {
        var boundary = new ArrayList<Tensor>(prototypeInputs.size());
        var prototypeBindings = new IdentityHashMap<Tensor, Tensor>();
        var trialBindings = new IdentityHashMap<Tensor, Tensor>();
        for (int i = 0; i < prototypeInputs.size(); i++) {
            var port = prototypeBindings.computeIfAbsent(prototypeInputs.get(i), input -> {
                var formal = Tensor.input(input.descriptor());
                boundary.add(formal);
                return formal;
            });
            trialBindings.put(trialInputs.get(i), port);
        }
        var original = TensorExpressions.substitute(prototypeOutputs, prototypeBindings);
        var trial = TensorExpressions.substitute(trialOutputs, trialBindings);
        var expected = GraphCapture.capture(CaptureRequest.forward(original).withInputs(boundary));
        if (original.equals(trial)) return;
        var observed = GraphCapture.capture(CaptureRequest.forward(trial).withInputs(boundary));
        if (expected.equals(observed)) return;
        // Bound forward eliminates literal conditionals; ordinary Java construction does not.
        if (boundForward) {
            var boundExpected = bindLiteralConditionals(expected, boundary);
            var boundObserved = bindLiteralConditionals(observed, boundary);
            if (boundExpected.equals(boundObserved)) return;
        }
        throw new IllegalArgumentException("Opaque computation changes across the declared boundary: " + name);
    }

    private static CapturedGraph bindLiteralConditionals(CapturedGraph captured, List<Tensor> inputs) {
        if (captured.graph().nodes().stream().noneMatch(node -> node.operation() instanceof GraphOperation.If))
            return captured;
        var program = new StatefulGraph(captured, new StateSchema(List.of()), List.of(), captured.forwardOutputs().size());
        var bound = GraphBinding.bind(program, inputs);
        return GraphCapture.capture(CaptureRequest.forward(bound.outputs()).withInputs(inputs));
    }
}
