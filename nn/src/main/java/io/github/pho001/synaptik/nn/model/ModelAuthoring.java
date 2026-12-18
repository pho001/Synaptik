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
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.ActivationStep;
import io.github.pho001.synaptik.nn.internal.NormalizationState;
import io.github.pho001.synaptik.nn.internal.ConditionalPlan;
import io.github.pho001.synaptik.nn.internal.InitializerAttributes;
import io.github.pho001.synaptik.nn.internal.LayerBlockPlan;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.internal.LegacyModelTrace;
import io.github.pho001.synaptik.nn.internal.MergePlan;
import io.github.pho001.synaptik.nn.internal.RepeatPlan;
import io.github.pho001.synaptik.nn.internal.ScanPlan;
import io.github.pho001.synaptik.nn.internal.WhilePlan;
import io.github.pho001.synaptik.nn.internal.WiredPlan;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.internal.CallbackProvenance;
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
import java.util.function.Consumer;
import java.util.function.Supplier;
import java.util.function.UnaryOperator;
import java.util.stream.IntStream;

/** Builder-local symbolic assembly. No part of this trace is retained by a built model. */
final class ModelAuthoring {
    private final Map<String, Tensor> state;
    private final Map<String, Tensor> updates = new LinkedHashMap<>();
    private final Map<String, Model.StateSlot> slots;
    private final Set<String> declaredSlots;
    private final Map<Tensor, GraphOperation> regionCalls = new IdentityHashMap<>();
    private final Map<Use, LocalAnchor> localAnchors = new IdentityHashMap<>();
    private final Set<Tensor> aliases = Collections.newSetFromMap(new IdentityHashMap<>());
    private final Set<Tensor> closedIdentities = new LinkedHashSet<>();
    private Tensor mode;
    private boolean hasOpaqueCallbacks;

    ModelAuthoring(Map<String, Tensor> state) {
        this(state, new LinkedHashMap<>(), new HashSet<>());
    }

    private ModelAuthoring(Map<String, Tensor> state, Map<String, Model.StateSlot> slots, Set<String> declaredSlots) {
        this.state = state;
        this.slots = slots;
        this.declaredSlots = declaredSlots;
    }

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

    private record LocalAnchor(Tensor call, String region, List<ModelStructure.RegionStep> suffix, ValueId result) {}

    private record BranchTrace(ModelAuthoring author, List<Tensor> formals, AppliedBlock block) {
        BranchTrace withBoundary() {
            var next = author.withBoundary(block, formals);
            return next == block ? this : new BranchTrace(author, formals, next);
        }
    }

    private record RegionTrace(GraphRegion region, FunctionBody body, ModelStructure use) {}

    private record RegionSource(GraphRegion region, ModelStructure use) {}

    Tensor state(String name) { return LayerState.current(name, state, updates); }

    Tensor mode() {
        if (mode == null) mode = Tensor.input(DataType.BOOL, Shape.scalar());
        return mode;
    }

    // Tensor has no Alias operation. Use a distinct, descriptor-preserving producer only during
    // capture, then replace exactly those marked producers by authored IR aliases.
    Tensor alias(Tensor operand) {
        Tensor marker = aliasMarker(operand);
        aliases.add(marker);
        return marker;
    }

    private static Tensor aliasMarker(Tensor operand) {
        return TensorProducer.replay(new IndexOperation.Contiguous(), List.of(operand),
                List.of(operand.descriptor())).output(0);
    }

    Applied activation(LayerInfo layer, Tensor input, ActivationStep activation, String option,
                       PrecisionPolicy precision, UnaryOperator<Tensor> operation) {
        Use inlet = activation.hasInlet() ? scopePort(layer.name() + "/input/0", "ScopeInput", input) : null;
        Tensor output = operation.apply(inlet == null ? input : inlet.result());
        var attributes = new LinkedHashMap<String, String>();
        attributes.put("activationPrecision", precision.name());
        attributes.put("input/0", "previous");
        if (activation.option() != null) attributes.put(activation.option(), option);
        return new Applied(output, new Use(layer, UUID.randomUUID(), output, List.of(),
                inlet == null ? List.of() : List.of(inlet), attributes));
    }

    Applied transform(LayerInfo layer, Tensor input, Tensor prototypeInput, Tensor prototypeOutput,
                      Map<String, String> options, PrecisionPolicy precision, boolean hasReference) {
        var inlet = hasReference ? scopePort(layer.name() + "/input/0", "ScopeInput", input) : null;
        boolean data = hasReference && !layer.kind().equals("zerosLike") && !layer.kind().equals("onesLike");
        // Preserve the fresh symbolic dimensions already inferred for this exact declaration.
        var output = data ? rebindUnary(inlet, prototypeInput, prototypeOutput) : prototypeOutput;
        var attributes = new LinkedHashMap<>(options);
        attributes.put("transformPrecision", precision.name());
        if (data) attributes.put("input/0", "previous");
        var ports = hasReference ? layer
                : new LayerInfo(layer.name(), layer.kind(), List.of(), layer.outputs(), layer.stateNames());
        return new Applied(output, new Use(ports, UUID.randomUUID(), output, List.of(),
                inlet == null ? List.of() : List.of(inlet), attributes));
    }

    Applied pooling(LayerInfo layer, Tensor input, Tensor prototypeInput, Tensor prototypeOutput,
                    Map<String, String> options, PrecisionPolicy precision) {
        var inlet = scopePort(layer.name() + "/input/0", "ScopeInput", input);
        var output = rebindUnary(inlet, prototypeInput, prototypeOutput);
        var attributes = new LinkedHashMap<>(options);
        attributes.put("poolingPrecision", precision.name());
        return new Applied(output, new Use(layer, UUID.randomUUID(), output, List.of(), List.of(inlet), attributes));
    }

    private Tensor rebindUnary(Use inlet, Tensor input, Tensor output) {
        return alias(TensorExpressions.substitute(List.of(output), Map.of(input, inlet.result())).getFirst());
    }

    Applied topKProjection(LayerInfo layer, Tensor input, Tensor prototypeInput, Tensor prototypeOutput,
                            Map<String, String> options, PrecisionPolicy precision, String role, int outputIndex) {
        var inlet = scopePort(layer.name() + "/input/0", "ScopeInput", input);
        var result = TensorExpressions.substitute(List.of(prototypeOutput), Map.of(prototypeInput, inlet.result())).getFirst();
        var attributes = new LinkedHashMap<>(options);
        attributes.put("selectionPrecision", precision.name());
        attributes.put("outputRole", role);
        attributes.put("outputIndex", Integer.toString(outputIndex));
        return new Applied(result, new Use(layer, UUID.randomUUID(), result, List.of(), List.of(inlet), attributes));
    }

    Applied axisReduction(LayerInfo layer, Tensor input, Map<String, String> options,
                          PrecisionPolicy precision, UnaryOperator<Tensor> operation) {
        var inlet = scopePort(layer.name() + "/input/0", "ScopeInput", input);
        var output = alias(operation.apply(inlet.result()));
        var attributes = new LinkedHashMap<>(options);
        attributes.put("reductionPrecision", precision.name());
        attributes.put("input/0", "previous");
        return new Applied(output, new Use(layer, UUID.randomUUID(), output, List.of(), List.of(inlet), attributes));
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

    Applied batchNorm(LayerInfo layer, Tensor input, String prefix, Map<String, String> options,
                      PrecisionPolicy precision, NormalizationState.BatchOptions batch) {
        var inlet = dataInlet(layer, input);
        var operands = List.of(inlet.result(), state(prefix + "/scale"), state(prefix + "/bias"),
                state(prefix + "/runningMean"), state(prefix + "/runningVariance"));
        var trueInputs = operands.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var falseInputs = operands.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var values = If.apply(mode(), operands,
                FunctionBody.recomputing(trueInputs, batch.apply(trueInputs, true)),
                FunctionBody.recomputing(falseInputs, batch.apply(falseInputs, false)));
        updates.put(prefix + "/runningMean", values.get(1));
        updates.put(prefix + "/runningVariance", values.get(2));
        return new Applied(values.getFirst(), normalizationUse(layer, inlet, values.getFirst(), prefix, false, true, options, precision));
    }

    Use normalizationUse(LayerInfo layer, Use inlet, Tensor output, String prefix, boolean rms, boolean batch,
                         Map<String, String> options, PrecisionPolicy precision) {
        var owner = UUID.randomUUID();
        var roles = new ArrayList<ModelStructure.StateUse>(batch ? 4 : rms ? 1 : 2);
        roles.add(declare(owner, "scale", prefix + "/scale", Optional.empty()));
        if (!rms) roles.add(declare(owner, "bias", prefix + "/bias", Optional.empty()));
        if (batch) {
            roles.add(declare(owner, "runningMean", prefix + "/runningMean", Optional.empty()));
            roles.add(declare(owner, "runningVariance", prefix + "/runningVariance", Optional.empty()));
        }
        var attributes = new LinkedHashMap<>(options);
        attributes.put("normalizationPrecision", precision.name());
        return new Use(layer, UUID.randomUUID(), output, roles, List.of(inlet), attributes);
    }

    Use dataInlet(LayerInfo layer, Tensor input) {
        return scopePort(layer.name() + "/input/0", "ScopeInput", input);
    }

    Use parameterUse(LayerInfo layer, Tensor result, String weight, String bias, Map<String, String> attributes,
                     boolean ownsParameters, Use inlet) {
        UUID owner = UUID.randomUUID();
        var weightUse = stateUse(owner, "weight", weight, Optional.empty(), ownsParameters);
        var uses = bias == null ? List.of(weightUse)
                : List.of(weightUse, stateUse(owner, "bias", bias, Optional.empty(), ownsParameters));
        return new Use(layer, UUID.randomUUID(), result, uses, inlet == null ? List.of() : List.of(inlet), attributes);
    }

    Use recurrentUse(LayerInfo layer, Map<String, String> options, List<Tensor> outputs) {
        UUID owner = UUID.randomUUID();
        var roles = layer.stateNames().stream().map(slot ->
                declare(owner, slot.substring(layer.name().length() + 1), slot, Optional.empty())).toList();
        var hidden = blockOutput(layer.name(), "finalHidden", outputs.get(1), "RecurrentOutput");
        var selected = outputs.size() == 3 ? List.of(hidden, blockOutput(layer.name(), "finalCell", outputs.get(2), "RecurrentOutput"))
                : List.of(hidden);
        var attributes = new LinkedHashMap<>(options);
        attributes.put("outputRole", "sequence");
        return new Use(layer, UUID.randomUUID(), outputs.getFirst(), roles, selected, attributes);
    }

    private static Use blockOutput(String name, String role, Tensor output, String kind) {
        var port = new LayerInfo(name + "/" + role, kind, List.of(), List.of(output.descriptor()), List.of());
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

    static Model capturePositions(Model model, List<String> names, Map<String, String> recipes) {
        var author = new ModelAuthoring(model.stateInputs());
        var declaration = model.structure();
        var layer = declaration.layer();
        var attributes = new LinkedHashMap<>(declaration.attributes());
        attributes.putAll(recipes);
        attributes.put("positionPrecision", model.precision().name());
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var ports = new ArrayList<Model.DataInput>(inputs.size());
        var markers = new ArrayList<Use>(inputs.size());
        for (int i = 0; i < inputs.size(); i++) {
            ports.add(new Model.DataInput(names.get(i), i, Model.InputPolicy.EXACT));
            markers.add(author.scopePort(layer.name() + "/input/" + i, "ScopeInput", inputs.get(i)));
        }
        var actuals = markers.stream().map(Use::result).toList();
        var output = model.forward(actuals, ForwardMode.INFERENCE).output();
        var id = UUID.randomUUID();
        var roles = layer.stateNames().isEmpty() ? List.<ModelStructure.StateUse>of()
                : List.of(author.declare(id, "weight", layer.stateNames().getFirst(), Optional.empty()));
        return author.capture(model, inputs, ports, output, new Use(layer, id, output, roles, markers, attributes), Set.of());
    }

    static Model capturePrimitive(Model model) {
        var author = new ModelAuthoring(model.stateInputs());
        var declaration = model.structure();
        var layer = declaration.layer();
        var attributes = new LinkedHashMap<>(declaration.attributes());
        attributes.remove("blockBoundary");
        attributes.put("primitiveBoundary", "true");
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var markers = new ArrayList<Use>(inputs.size());
        for (int i = 0; i < inputs.size(); i++)
            markers.add(author.scopePort(layer.name() + "/input/" + i, "ScopeInput", inputs.get(i)));
        var actuals = markers.stream().map(Use::result).toList();
        var output = author.alias(model.forward(actuals, ForwardMode.INFERENCE).output());
        var leaf = new Use(layer, UUID.randomUUID(), output, List.of(), markers, attributes);
        return author.capture(model, inputs, exactPorts(inputs.size()), output, leaf, Set.of());
    }

    static Model captureBlock(Model model, LayerBlockPlan plan) {
        var author = new ModelAuthoring(model.stateInputs());
        var layer = model.structure().layer();
        var attributes = new LinkedHashMap<>(plan.options());
        attributes.put("blockBoundary", "true");
        var inherited = new LinkedHashMap<String, Model.StateSlot>();
        plan.state().authoredChildren().forEach((child, mapped) -> child.source().ifPresent(source -> {
            AuthoredLinear.exportSlotRecipes(source, mapped, attributes);
            mapped.forEach((local, canonical) -> {
                if (child.declaresAuthoredSlot(local)) inherited.putIfAbsent(canonical, source.stateSlots().get(local));
            });
        }));

        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var ports = new ArrayList<Model.DataInput>(inputs.size());
        var markers = new ArrayList<Use>(inputs.size());
        var actuals = new ArrayList<Tensor>(inputs.size() + model.schema().entries().size());
        for (int i = 0; i < inputs.size(); i++) {
            var role = plan.inputs().get(i);
            ports.add(new Model.DataInput(role, i, Model.InputPolicy.EXACT));
            var marker = author.scopePort(plan.name() + "/input/" + role, "ScopeInput", inputs.get(i));
            markers.add(new Use(marker.layer(), marker.id(), marker.result(), marker.stateUses(), marker.children(), Map.of("role", role)));
            actuals.add(marker.result());
        }
        var stateRoles = new ArrayList<ModelStructure.StateUse>(model.schema().entries().size());
        var defaultOwner = UUID.randomUUID();
        boolean trainingState = false;
        for (var entry : model.schema().entries()) {
            var name = entry.name();
            var role = name.startsWith(plan.name() + "/") ? name.substring(plan.name().length() + 1) : name;
            var childSlot = inherited.get(name);
            if (childSlot == null) {
                var initialization = model.initializations().get(name);
                var initializer = Optional.<Model.InitializationRecipe>empty();
                if (initialization != null) {
                    if (entry.role() == StateRole.RNG) initializer = Optional.of(new Model.InitializationRecipe.Rng(initialization.seed()));
                    else AuthoredLinear.exportDirectSlotRecipe(entry, initialization, attributes);
                }
                stateRoles.add(author.declare(plan.state().parameterOwner(name, defaultOwner), role, name, initializer));
            } else {
                author.declaredSlots.add(name);
                author.slots.put(name, childSlot);
                stateRoles.add(new ModelStructure.StateUse(role, name));
            }
            actuals.add(author.state(name));
            trainingState |= entry.role() != StateRole.PARAMETER;
        }
        // Legacy block composition carried the mode through enclosing regions even without dropout.
        author.mode();
        var output = trainingState ? author.blockModes(model, inputs.size(), actuals)
                : callChild(model, inputs.size(), actuals, ForwardMode.INFERENCE).outputs();
        var publicResults = output.stream().map(author::alias).toList();
        Use root;
        if (output.size() == 1) {
            attributes.put("outputRole", plan.outputs().getFirst());
            root = new Use(layer, UUID.randomUUID(), publicResults.getFirst(), stateRoles, markers, attributes);
        } else {
            var projections = new ArrayList<Use>(output.size());
            var selected = new LayerInfo(layer.name(), layer.kind(), layer.inputs(), List.of(layer.outputs().getFirst()), layer.stateNames());
            projections.add(new Use(selected, UUID.randomUUID(), publicResults.getFirst(), stateRoles, markers,
                    Map.of("blockBoundary", "true", "outputRole", plan.outputs().getFirst())));
            for (int i = 1; i < publicResults.size(); i++)
                projections.add(blockOutput(layer.name(), plan.outputs().get(i), publicResults.get(i), "BlockOutput"));
            root = new Use(layer, UUID.randomUUID(), null, List.of(), projections, attributes);
        }
        return author.capture(model, inputs, ports, publicResults, root, Set.of(), false, plan.outputs());
    }

    private List<Tensor> blockModes(Model model, int inputCount, List<Tensor> actuals) {
        var trainingFormals = actuals.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var training = callChild(model, inputCount, trainingFormals, ForwardMode.TRAINING);
        if (training.updates().isEmpty()) return callChild(model, inputCount, actuals, ForwardMode.INFERENCE).outputs();
        var inferenceFormals = actuals.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var evaluation = callChild(model, inputCount, inferenceFormals, ForwardMode.INFERENCE);
        var trained = new ArrayList<>(training.outputs());
        var evaluated = new ArrayList<>(evaluation.outputs());
        var updateNames = new ArrayList<String>(training.updates().size());
        var entries = model.schema().entries();
        for (int i = 0; i < entries.size(); i++) {
            var name = entries.get(i).name();
            var next = training.updates().get(name);
            if (next != null) {
                trained.add(next);
                evaluated.add(inferenceFormals.get(inputCount + i));
                updateNames.add(name);
            }
        }
        var values = If.apply(mode(), actuals, FunctionBody.recomputing(trainingFormals, TensorExpressions.isolate(trained)),
                FunctionBody.recomputing(inferenceFormals, TensorExpressions.isolate(evaluated)));
        int count = training.outputs().size();
        for (int i = 0; i < updateNames.size(); i++) updates.put(updateNames.get(i), values.get(count + i));
        return values.subList(0, count);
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
                    && use.stateUses().isEmpty() && !AuthoredLinear.hasSlotRecipes(use.attributes())
                    && !InitializerAttributes.hasSettings(use.attributes())) {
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

    static Model captureWired(Model model, WiredPlan plan) {
        var author = new ModelAuthoring(model.stateInputs());
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var formals = new ArrayList<Tensor>(inputs.size());
        var inlets = new ArrayList<Use>(inputs.size());
        for (int i = 0; i < inputs.size(); i++) {
            var inlet = author.scopePort(plan.name() + "/input/" + i, "ScopeInput", inputs.get(i));
            inlets.add(inlet);
            formals.add(inlet.result());
        }
        var hierarchy = model.structure();
        var values = new ArrayList<List<Tensor>>(plan.blocks().size());
        var uses = new ArrayList<Use>(plan.blocks().size() + inlets.size());
        for (int i = 0; i < plan.blocks().size(); i++) {
            var block = plan.blocks().get(i);
            var child = block.model();
            var data = plan.operands(block, formals, values);
            var layer = hierarchy.children().get(i).layer();
            var applied = author.childBlock(child, layer, data, data.getFirst(), plan.state().names(child),
                    "", 0, child.outputDescriptors().size(), block::scope);
            values.add(applied.outputs());
            uses.add(applied.use());
        }

        // Keep the blocks first in the hierarchy. Their graph operands already go through the scoped inlets.
        uses.addAll(inlets);
        var outputs = plan.publications(formals, values);
        Tensor anchor = null;
        if (outputs.size() == 1) {
            anchor = author.alias(outputs.getFirst());
            outputs = List.of(anchor);
        } else {
            for (int i = 0; i < outputs.size(); i++) {
                var publication = author.scopePort(plan.name() + "/publication/" + i, "ScopeOutput", outputs.get(i));
                uses.add(publication);
                outputs.set(i, publication.result());
            }
        }
        var root = new Use(hierarchy.layer(), UUID.randomUUID(), anchor, List.of(), uses, hierarchy.attributes());
        return author.capture(model, inputs, exactPorts(inputs.size()), outputs, root, Set.of());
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

    static Model captureConditional(Model model, ConditionalPlan plan) {
        var author = new ModelAuthoring(model.stateInputs());
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var hierarchy = model.structure();
        var predicate = author.child(plan.predicate(), hierarchy.children().getFirst().layer(), inputs, inputs.getFirst(),
                plan.state().names(plan.predicate()), plan.name() + "/predicate/", 0);
        if (!author.updates.isEmpty()) throw new UnsupportedOperationException("Conditional predicate cannot publish state updates");
        var yes = author.stage(plan.whenTrue(), hierarchy.children().get(1).layer(), plan.state().names(plan.whenTrue()),
                plan.name() + "/true/");
        var no = author.stage(plan.whenFalse(), hierarchy.children().get(2).layer(), plan.state().names(plan.whenFalse()),
                plan.name() + "/false/");
        var updated = changedState(model.schema(), yes.author().updates.keySet(), no.author().updates.keySet());
        var actuals = new ArrayList<>(inputs);
        actuals.addAll(model.stateInputs().values());
        if (yes.author().mode != null || no.author().mode != null) {
            actuals.add(author.mode());
            yes.author().mode();
            no.author().mode();
        }
        var trueRegion = finishBranch(yes, updated);
        var falseRegion = finishBranch(no, updated);
        var tuple = If.apply(predicate.output(), actuals, trueRegion.body(), falseRegion.body());
        var call = tuple.getFirst();
        author.regionCalls.put(call, new GraphOperation.If(trueRegion.region(), falseRegion.region()));
        int outputCount = model.outputDescriptors().size();
        for (int i = 0; i < updated.size(); i++) author.updates.put(updated.get(i), tuple.get(outputCount + i));
        var children = List.of(predicate.use().identified(),
                author.mountRegion(trueRegion.use(), call, "whenTrue"), author.mountRegion(falseRegion.use(), call, "whenFalse"));
        Tensor result = outputCount == 1 ? call : null;
        var root = new Use(hierarchy.layer(), UUID.randomUUID(), result, List.of(), children, hierarchy.attributes());
        // Each closed callback was verified at its own boundary. Comparing the complete graph
        // to legacy tracing would instead compare different (but equivalent) region signatures.
        return author.capture(model, inputs, exactPorts(inputs.size()), tuple.subList(0, outputCount), root, Set.of(), false);
    }

    static Model captureWhile(Model model, WhilePlan plan) {
        var author = new ModelAuthoring(model.stateInputs());
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var hierarchy = model.structure();
        var body = author.stage(plan.body(), hierarchy.children().getLast().layer(),
                plan.state().names(plan.body()), plan.name() + "/body/").withBoundary();
        var condition = author.stage(plan.condition(), hierarchy.children().getFirst().layer(),
                plan.state().names(plan.condition()), plan.name() + "/condition/").withBoundary();
        if (!condition.author().updates.isEmpty())
            throw new UnsupportedOperationException("whileLoop condition must not publish state updates");
        var updated = changedState(model.schema(), body.author().updates.keySet(), Set.of());
        var invariants = model.schema().entries().stream().map(entry -> entry.name())
                .filter(name -> !body.author().updates.containsKey(name)).toList();
        int publicCarry = plan.carryCount();
        int allCarry = publicCarry + updated.size();
        if (condition.author().mode != null || body.author().mode != null) {
            author.mode();
            condition.author().mode();
            body.author().mode();
        }
        var predicate = finishRegion(condition, orderedLoopInputs(condition.formals(), condition.author().state,
                publicCarry, updated, invariants, condition.author().mode), condition.block().outputs());
        var bodyOutputs = new ArrayList<>(body.block().outputs());
        appendUpdated(bodyOutputs, body.author(), updated, "While");
        var update = finishRegion(body, orderedLoopInputs(body.formals(), body.author().state,
                publicCarry, updated, invariants, body.author().mode), bodyOutputs);
        var actuals = orderedLoopInputs(inputs, model.stateInputs(), publicCarry, updated, invariants, author.mode);
        var result = While.apply(actuals.subList(0, allCarry), actuals.subList(allCarry, actuals.size()),
                predicate.body(), update.body());
        var call = result.getFirst();
        author.regionCalls.put(call, new GraphOperation.While(predicate.region(), update.region(), allCarry));
        for (int i = 0; i < updated.size(); i++) author.updates.put(updated.get(i), result.get(publicCarry + i));
        var children = List.of(author.mountRegion(predicate.use(), call, "condition"),
                author.mountRegion(update.use(), call, "body"));
        var root = new Use(hierarchy.layer(), UUID.randomUUID(), publicCarry == 1 ? call : null, List.of(),
                children, hierarchy.attributes());
        var publicResult = author.withBoundary(new AppliedBlock(result.subList(0, publicCarry), root), inputs);
        return author.capture(model, inputs, exactPorts(inputs.size()), publicResult.outputs(), publicResult.use(), Set.of(), false);
    }

    static Model captureScan(Model model, ScanPlan plan) {
        var author = new ModelAuthoring(model.stateInputs());
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var hierarchy = model.structure();
        var step = author.stage(plan.step(), hierarchy.children().getFirst().layer(), plan.state().names(plan.step()),
                plan.name() + "/step/").withBoundary();
        var stepAuthor = step.author();
        var updated = changedState(model.schema(), stepAuthor.updates.keySet(), Set.of());
        var invariants = model.schema().entries().stream().map(entry -> entry.name())
                .filter(name -> !stepAuthor.updates.containsKey(name)).toList();
        int userCarry = plan.carryCount();
        int carry = userCarry + updated.size();
        int endSlices = carry + plan.sequenceCount();
        if (stepAuthor.mode != null) author.mode();
        var formals = orderedLoopInputs(step.formals(), stepAuthor.state, userCarry, updated, invariants, stepAuthor.mode);
        var publicResults = step.block().outputs();
        var next = new ArrayList<>(publicResults.subList(0, userCarry));
        appendUpdated(next, stepAuthor, updated, "Scan");
        var emissions = publicResults.subList(userCarry, publicResults.size());
        ScanBody body;
        try {
            body = new ScanBody(formals.subList(0, carry), formals.subList(carry, endSlices),
                    formals.subList(endSlices, formals.size()), next, emissions);
        } catch (IllegalArgumentException notRepresentable) {
            // The original definition already validated its inference step. The merged
            // training/inference expression need not be representable as a plain scan body.
            throw new UnsupportedOperationException("Cannot author combined Scan step", notRepresentable);
        }
        var region = captureRegion(step, formals, joined(next, emissions), body.retainedValues());
        var actuals = orderedLoopInputs(inputs, model.stateInputs(), userCarry, updated, invariants, author.mode);
        var result = Scan.apply(actuals.subList(0, carry), ScanPlan.timeMajor(inputs, userCarry, plan.permutations()),
                actuals.subList(endSlices, actuals.size()), body, plan.reverse());
        var call = carry != 0 ? result.finalCarry().getFirst() : result.outputs().getFirst();
        author.regionCalls.put(call, new GraphOperation.Scan(region.region(), carry, plan.sequenceCount(),
                actuals.size() - endSlices, emissions.size(), plan.reverse(), false, 0, List.of(), Optional.empty()));
        for (int i = 0; i < updated.size(); i++) author.updates.put(updated.get(i), result.finalCarry().get(userCarry + i));
        var outputs = joined(result.finalCarry().subList(0, userCarry), result.outputs());
        var root = new Use(hierarchy.layer(), UUID.randomUUID(), outputs.size() == 1 ? outputs.getFirst() : null, List.of(),
                List.of(author.mountRegion(region.use(), call, "body")), hierarchy.attributes());
        var block = author.withBoundary(new AppliedBlock(outputs, root), inputs);
        return author.capture(model, inputs, exactPorts(inputs.size()), block.outputs(), block.use(), Set.of(), false);
    }

    private static <T> List<T> joined(List<T> first, List<T> last) {
        if (first.isEmpty()) return last;
        if (last.isEmpty()) return first;
        var values = new ArrayList<T>(first.size() + last.size());
        values.addAll(first);
        values.addAll(last);
        return values;
    }

    private AppliedBlock withBoundary(AppliedBlock block, List<Tensor> formals) {
        var use = block.use();
        if (use.result() != null || localAnchors.containsKey(use)
                || (use.layer().kind().equals("Repeat") && "0".equals(use.attributes().get("count")))
                || use.children().stream().anyMatch(child -> child.layer().kind().equals("ScopeOutput"))) return block;
        var children = new ArrayList<Use>(use.children().size() + formals.size() + block.outputs().size());
        children.addAll(use.children());
        for (int i = 0; i < formals.size(); i++)
            children.add(scopePort(use.layer().name() + "/input/" + i, "ScopeInput", formals.get(i)));
        var outputs = new ArrayList<Tensor>(block.outputs().size());
        for (int i = 0; i < block.outputs().size(); i++) {
            var out = scopePort(use.layer().name() + "/output/" + i, "ScopeOutput", block.outputs().get(i));
            children.add(out);
            outputs.add(out.result());
        }
        return new AppliedBlock(outputs, new Use(use.layer(), use.id(), null, use.stateUses(), children, use.attributes()));
    }

    private Use scopePort(String name, String kind, Tensor value) {
        var descriptor = List.of(value.descriptor());
        return Use.leaf(new LayerInfo(name, kind, descriptor, descriptor, List.of()), alias(value), List.of());
    }

    private static List<String> changedState(StateSchema schema, Set<String> first, Set<String> second) {
        var updated = new ArrayList<String>();
        for (var entry : schema.entries()) {
            String name = entry.name();
            if (!first.contains(name) && !second.contains(name)) continue;
            try {
                LayerState.requireMutableControlState(entry);
            } catch (IllegalArgumentException invalidTraining) {
                throw new UnsupportedOperationException(invalidTraining.getMessage(), invalidTraining);
            }
            updated.add(name);
        }
        return updated;
    }

    private static List<Tensor> orderedLoopInputs(List<Tensor> data, Map<String, Tensor> state, int carry,
                                                  List<String> updated, List<String> invariants, Tensor mode) {
        var inputs = new ArrayList<Tensor>(data.size() + state.size() + (mode == null ? 0 : 1));
        inputs.addAll(data.subList(0, carry));
        for (var slot : updated) inputs.add(state.get(slot));
        inputs.addAll(data.subList(carry, data.size()));
        for (var slot : invariants) inputs.add(state.get(slot));
        if (mode != null) inputs.add(mode);
        return inputs;
    }

    private BranchTrace stage(Model child, LayerInfo layer, Map<String, String> names, String prefix) {
        var formals = child.inputDescriptors().stream().map(Tensor::input).toList();
        var branchState = new LinkedHashMap<String, Tensor>();
        state.forEach((slot, value) -> branchState.put(slot, Tensor.input(value.descriptor())));
        var author = new ModelAuthoring(branchState, slots, declaredSlots);
        var block = author.childBlock(child, layer, formals, formals.getFirst(), names,
                prefix, 0, child.outputDescriptors().size());
        return new BranchTrace(author, formals, block);
    }

    private static RegionTrace finishBranch(BranchTrace branch, List<String> updated) {
        var author = branch.author();
        var formals = new ArrayList<>(branch.formals());
        formals.addAll(author.state.values());
        if (author.mode != null) formals.add(author.mode);
        var outputs = new ArrayList<>(branch.block().outputs());
        appendUpdated(outputs, author, updated, "Conditional");
        return finishRegion(branch, formals, outputs);
    }

    private static void appendUpdated(List<Tensor> outputs, ModelAuthoring author, List<String> updated, String family) {
        for (String name : updated) {
            var state = author.state.get(name);
            var next = author.updates.getOrDefault(name, state);
            if (!state.descriptor().equals(next.descriptor()))
                throw new UnsupportedOperationException(family + " state needs identical descriptors: " + name);
            outputs.add(next);
        }
    }

    private static RegionTrace finishRegion(BranchTrace branch, List<Tensor> formals, List<Tensor> outputs) {
        var built = captureRegion(branch, formals, outputs, List.of());
        return new RegionTrace(built.region(), FunctionBody.recomputing(formals, outputs), built.use());
    }

    private static RegionSource captureRegion(BranchTrace branch, List<Tensor> formals, List<Tensor> outputs, List<Tensor> residuals) {
        var author = branch.author();
        var use = branch.block().use().identified();
        var captured = author.captureGraph(formals, joined(outputs, residuals), use, new StateSchema(List.of()), Map.of(), Map.of());
        var computation = captured.computation().graph();
        var graph = computation.graph();
        var roles = computation.forwardOutputs();
        return new RegionSource(new GraphRegion(graph, roles.subList(0, outputs.size()), roles.subList(outputs.size(), roles.size())),
                author.structure(use, captured.values(), graph, Set.of()));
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
        return childBlock(child, layer, data, prototypeActivation, names, prefix, firstOutput, endOutput,
                UnaryOperator.identity());
    }

    private AppliedBlock childBlock(Model child, LayerInfo layer, List<Tensor> data, Tensor prototypeActivation,
                                    Map<String, String> names, String prefix, int firstOutput, int endOutput,
                                    UnaryOperator<ModelStructure> scope) {
        if (child.source().isPresent()) return embed(child, data, names, prefix, firstOutput, endOutput, scope);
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
                               int firstOutput, int endOutput, UnaryOperator<ModelStructure> scope) {
        var source = child.source().orElseThrow();
        Graph graph = source.graph();
        var inputs = new Tensor[graph.inputs().size()];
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
        var piece = InitializerAttributes.rebaseSeeds(source.structure(), source.stateSlots(), owners, names);
        var structure = scope.apply(piece.rebase(prefix, names));
        boolean scoped = source.computation().forwardOutputCount() == 1 && structure.anchor().isEmpty()
                && structure.layer().kind().equals("Sequential");
        boolean trackInputs = scoped && containsEditableBoundary(structure);
        var scopeInputs = trackInputs ? new ArrayList<Use>(data.size()) : null;
        for (int i = 0; i < data.size(); i++) {
            var value = data.get(i);
            if (scopeInputs != null) {
                value = alias(value);
                var descriptor = List.of(value.descriptor());
                scopeInputs.add(Use.leaf(new LayerInfo(structure.layer().name() + "/input/" + i,
                        "ScopeInput", descriptor, descriptor, List.of()), value, List.of()));
            }
            inputs[source.inputs().get(i).graphInputIndex()] = value;
        }
        source.modeInputIndex().ifPresent(index -> inputs[index] = mode());
        Tensor[] tensors = expressions(graph, List.of(inputs), Replay.ROOT, this);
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
        var use = importUses(structure, graph, tensors);
        if (scoped && (trackInputs || !endsAt(use, outputs.getFirst()))) {
            // Preserve the actual publication, which need not be the last declared operation.
            // Shape-changing uses need exact formals to distinguish an internal port from
            // a change at the group's own boundary.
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

    private static boolean containsEditableBoundary(ModelStructure use) {
        var kind = use.layer().kind();
        if (kind.equals("Projection") || kind.equals("RepeatPort") || kind.equals("topK")
                || AuthoredPorts.inputRole(use, 1).equals("indices") || AuthoredPorts.hasScopedParameters(use)
                || use.attributes().containsKey("reductionPrecision") || use.attributes().containsKey("transformPrecision")
                || use.attributes().containsKey("selectionPrecision") || use.attributes().containsKey("poolingPrecision")
                || use.attributes().containsKey("normalizationPrecision") || use.attributes().containsKey("blockBoundary")
                || use.attributes().containsKey("primitiveBoundary") || use.attributes().containsKey("positionPrecision")) return true;
        for (var child : use.children()) if (containsEditableBoundary(child)) return true;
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
        verifyChildAliases(child, layer.name(), data.size(), inferenceFormals, ForwardMode.INFERENCE,
                inference, firstOutput, endOutput);
        verifyChildAliases(child, layer.name(), data.size(), trainingFormals, ForwardMode.TRAINING,
                training, firstOutput, endOutput);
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

    private void verifyChildAliases(Model child, String name, int dataCount, List<Tensor> formals, ForwardMode phase,
                                    ForwardResult reference, int firstOutput, int endOutput) {
        var state = formals.subList(dataCount, formals.size());
        var data = formals.subList(0, dataCount);
        var names = reference.updates().keySet();
        var outputs = callbackPublications(reference, names, firstOutput, endOutput);
        var closed = new LinkedHashSet<Tensor>();
        CallbackExpressions.retainClosed(formals, outputs, closed);
        var fixed = new LinkedHashSet<>(closed);
        fixed.addAll(state);
        CallbackAliases.verify(data, fixed, aliased -> {
            var ports = new ArrayList<>(aliased);
            ports.addAll(state);
            var traced = traceCallback(name, () -> callChild(child, dataCount, ports, phase));
            verifyAliasedTrace(name, ports, formals, traced, names, outputs, firstOutput, endOutput);
        });
        if (state.isEmpty() && this.state.isEmpty()) return;
        // A public call may pass a canonical leaf from this child or a sibling as data.
        // Observe only our fresh data formals, never caller-owned canonical or closed tensors.
        var canonical = child.schema().entries().stream().map(entry -> child.stateInputs().get(entry.name())).toList();
        closed.addAll(canonical);
        closed.addAll(this.state.values());
        Consumer<List<Tensor>> canonicalForward = aliased -> {
            var ports = new ArrayList<>(aliased);
            ports.addAll(canonical);
            var captureOwned = aliased.stream().filter(data::contains).toList();
            var traced = traceCallback(name, () -> CallbackProvenance.requireUnobserved(captureOwned, List.of(),
                    () -> child.forward(aliased, phase)));
            verifyAliasedTrace(name, ports, formals, traced, names, outputs, firstOutput, endOutput);
        };
        canonicalForward.accept(data);
        CallbackAliases.verify(data, closed, canonicalForward);
    }

    private static void verifyAliasedTrace(String name, List<Tensor> ports, List<Tensor> formals, ForwardResult traced,
                                           Set<String> names, List<Tensor> outputs, int firstOutput, int endOutput) {
        if (!names.equals(traced.updates().keySet()))
            throw new IllegalArgumentException("Opaque state publications change across the declared boundary: " + name);
        verifyTrace(name, ports, callbackPublications(traced, names, firstOutput, endOutput), formals, outputs);
    }

    private static List<Tensor> callbackPublications(ForwardResult result, Set<String> updates, int first, int end) {
        var outputs = new ArrayList<>(result.outputs().subList(first, end));
        for (String name : updates) outputs.add(result.updates().get(name));
        return outputs;
    }

    private static ForwardResult callChild(Model child, int dataCount, List<Tensor> formals, ForwardMode phase) {
        var state = new LinkedHashMap<String, Tensor>();
        int port = dataCount;
        for (var entry : child.schema().entries()) state.put(entry.name(), formals.get(port++));
        return child.traceDefinition(formals.subList(0, dataCount), state, phase);
    }

    private Use importUses(ModelStructure node, Graph graph, Tensor[] tensors) {
        var anchor = node.anchor().orElse(null);
        boolean root = anchor != null && anchor.region().isEmpty();
        var use = new Use(node.layer(), node.useId().isPresent() ? UUID.randomUUID() : null,
                root ? tensors[anchor.result().value()] : null, node.stateUses(),
                node.children().stream().map(child -> importUses(child, graph, tensors)).toList(), node.attributes());
        if (anchor != null && !root) {
            var step = anchor.region().getFirst();
            var enclosing = graph.nodes().get(step.enclosingNode().value());
            var call = tensors[enclosing.outputs().getFirst().value()];
            localAnchors.put(use, new LocalAnchor(call, step.regionName(), anchor.region().subList(1, anchor.region().size()),
                    anchor.result()));
        }
        return use;
    }

    private Use mountRegion(ModelStructure node, Tensor call, String region) {
        var use = new Use(node.layer(), node.useId().orElse(null), null, node.stateUses(),
                node.children().stream().map(child -> mountRegion(child, call, region)).toList(), node.attributes());
        node.anchor().ifPresent(anchor -> localAnchors.put(use, new LocalAnchor(call, region, anchor.region(), anchor.result())));
        return use;
    }

    private enum Replay { ROOT, BODY, SCAN_HISTORY }

    private static Tensor[] expressions(Graph graph, List<Tensor> inputs, Replay replay, ModelAuthoring author) {
        var values = new Tensor[graph.values().size()];
        for (int i = 0; i < inputs.size(); i++) values[graph.inputs().get(i).value()] = inputs.get(i);
        for (var node : graph.nodes()) {
            var operands = select(values, node.inputs());
            var results = switch (node.operation()) {
                case GraphOperation.Alias ignored -> switch (replay) {
                    case ROOT -> List.of(author.alias(operands.getFirst()));
                    case BODY -> operands;
                    case SCAN_HISTORY -> List.of(aliasMarker(operands.getFirst()));
                };
                case GraphOperation.Primitive primitive -> TensorProducer.replay(primitive.operation(), operands,
                        node.outputs().stream().map(id -> graph.value(id).descriptor()).toList()).outputs();
                case GraphOperation.If branch -> {
                    var bound = If.apply(operands.getFirst(), operands.subList(1, operands.size()),
                            body(branch.whenTrue()), body(branch.whenFalse()));
                    if (author != null) author.regionCalls.put(bound.getFirst(), branch);
                    yield bound;
                }
                case GraphOperation.While loop -> {
                    int carry = loop.carryCount();
                    var bound = While.apply(operands.subList(0, carry), operands.subList(carry, operands.size()),
                            body(loop.condition()), body(loop.body()));
                    if (author != null) author.regionCalls.put(bound.getFirst(), loop);
                    yield bound;
                }
                case GraphOperation.Scan scan -> {
                    var bound = replayScan(scan, operands);
                    if (author != null) author.regionCalls.put(bound.getFirst(), scan);
                    yield bound;
                }
                default -> throw new IllegalArgumentException("Cannot import authored operation: " + node.operation());
            };
            for (int i = 0; i < results.size(); i++) values[node.outputs().get(i).value()] = results.get(i);
        }
        return values;
    }

    private static List<Tensor> replayScan(GraphOperation.Scan scan, List<Tensor> operands) {
        int carry = scan.carryCount();
        int endSlices = carry + scan.sequenceCount();
        var result = Scan.apply(operands.subList(0, carry), operands.subList(carry, endSlices),
                operands.subList(endSlices, operands.size()), scanBody(scan), scan.reverse());
        return joined(joined(result.finalCarry(), result.outputs()), result.residuals());
    }

    static ScanBody scanBody(GraphOperation.Scan scan) {
        var region = scan.body();
        var graph = region.graph();
        var formals = graph.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
        // Keep local aliases distinct: unlike an If or While, Scan can publish a history of each one.
        var values = expressions(graph, formals, Replay.SCAN_HISTORY, null);
        int carry = scan.carryCount();
        int endSlices = carry + scan.sequenceCount();
        var outputs = select(values, region.results());
        return ScanBody.replay(formals.subList(0, carry), formals.subList(carry, endSlices),
                formals.subList(endSlices, formals.size()), outputs.subList(0, carry), outputs.subList(carry, outputs.size()),
                select(values, region.residuals()));
    }

    private static FunctionBody body(GraphRegion region) {
        var graph = region.graph();
        var formals = graph.inputs().stream().map(id -> Tensor.input(graph.value(id).descriptor())).toList();
        // Only the executable replay needs tensors here. The original region preserves its own anchor IDs and aliases.
        return FunctionBody.recomputing(formals, select(expressions(graph, formals, Replay.BODY, null), region.results()));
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
        return capture(model, inputs, ports, outputs, root, suppliedInitialization, true);
    }

    private Model capture(Model model, List<Tensor> inputs, List<Model.DataInput> ports, List<Tensor> outputs, Use root,
                          Set<String> suppliedInitialization, boolean compareCompleteJavaForward) {
        var names = outputs.size() == 1 ? List.of("output")
                : IntStream.range(0, outputs.size()).mapToObj(index -> "output/" + index).toList();
        return capture(model, inputs, ports, outputs, root, suppliedInitialization, compareCompleteJavaForward, names);
    }

    private Model capture(Model model, List<Tensor> inputs, List<Model.DataInput> ports, List<Tensor> outputs, Use root,
                          Set<String> suppliedInitialization, boolean compareCompleteJavaForward, List<String> names) {
        var declared = new ArrayList<>(inputs);
        OptionalInt modeIndex = OptionalInt.empty();
        if (mode != null) {
            modeIndex = OptionalInt.of(declared.size());
            declared.add(mode);
        }
        declared.addAll(state.values());
        var captured = captureGraph(declared, outputs, root, model.schema(), state, updates);
        var computation = captured.computation();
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
        var tree = Model.withTrainableOrder(structure(root, captured.values(), computation.graph().graph(), suppliedInitialization),
                model.schema(), stateSlots, model.trainableParameters());
        var source = new Model.Source(computation, tree, model.precision(), ports, names, modeIndex, stateSlots);
        var authored = model.withSource(source, declaredSlots);
        if (hasOpaqueCallbacks && compareCompleteJavaForward) {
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

    private record AuthoredCapture(StatefulGraph computation, Map<Tensor, ValueId> values) {}

    private AuthoredCapture captureGraph(List<Tensor> declared, List<Tensor> outputs, Use root,
                                         StateSchema schema, Map<String, Tensor> stateInputs, Map<String, Tensor> updates) {
        var retained = new LinkedHashSet<Tensor>();
        retain(root, retained);
        retained.removeAll(outputs);
        var roots = new ArrayList<Tensor>(retained.size() + outputs.size());
        roots.addAll(outputs);
        roots.addAll(retained);
        var selected = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        selected.addAll(roots);
        selected.addAll(aliases);
        selected.addAll(regionCalls.keySet());
        var mapped = StateCapture.captureForwardWithValues(CaptureRequest.forward(roots).withInputs(declared),
                schema, stateInputs, updates, selected);
        var captured = mapped.graph();
        var graph = captured.graph().graph();

        // Tensor replay constructs executable bodies. Restore the authored regions here, whose
        // original locals include alias and disconnected use IDs that replay alone cannot retain.
        var replacements = new LinkedHashMap<ValueId, GraphOperation>();
        for (Tensor alias : aliases) {
            var value = mapped.values().get(alias);
            if (value != null) replacements.put(value, new GraphOperation.Alias());
        }
        regionCalls.forEach((result, operation) -> {
            var value = mapped.values().get(result);
            if (value != null) replacements.put(value, operation);
        });
        var nodes = replacements.isEmpty() ? graph.nodes() : graph.nodes().stream().map(node -> {
            var operation = replacements.get(node.outputs().getFirst());
            return operation == null ? node : new GraphNode(node.id(), operation, node.inputs(), node.outputs());
        }).toList();

        var original = captured.graph().forwardOutputs();
        var publications = new ArrayList<ValueId>(original.size() - retained.size());
        publications.addAll(original.subList(0, outputs.size()));
        publications.addAll(original.subList(roots.size(), original.size()));
        var bindings = captured.bindings().stream().map(binding -> new StateBinding(binding.inputIndex(),
                binding.updateIndex().isPresent() ? OptionalInt.of(binding.updateIndex().getAsInt() - retained.size())
                        : OptionalInt.empty())).toList();
        graph = new Graph(graph.values(), nodes, graph.inputs(), List.copyOf(new LinkedHashSet<>(publications)));
        checkBindable(graph);
        return new AuthoredCapture(new StatefulGraph(new CapturedGraph(graph, publications, List.of()),
                schema, bindings, outputs.size()), mapped.values());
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

    private void retain(Use use, Set<Tensor> retained) {
        if (use.result() != null) retained.add(use.result());
        var local = localAnchors.get(use);
        if (local != null) retained.add(local.call());
        for (var child : use.children()) retain(child, retained);
    }

    private ModelStructure structure(Use use, Map<Tensor, ValueId> ids, Graph graph, Set<String> suppliedInitialization) {
        return structure(use, ids, localAnchors.isEmpty() ? null : new AuthoredPorts(graph), suppliedInitialization);
    }

    private ModelStructure structure(Use use, Map<Tensor, ValueId> ids, AuthoredPorts producers, Set<String> suppliedInitialization) {
        Optional<ModelStructure.Anchor> anchor = Optional.empty();
        if (use.result() != null) {
            var id = ids.get(use.result());
            if (id == null) throw new IllegalStateException("Missing authored anchor: " + use.layer().name());
            anchor = Optional.of(new ModelStructure.Anchor(List.of(), id));
        } else {
            var local = localAnchors.get(use);
            if (local != null) {
                var call = producers.producer(ids.get(local.call()));
                var path = new ArrayList<ModelStructure.RegionStep>(local.suffix().size() + 1);
                path.add(new ModelStructure.RegionStep(call.id(), local.region()));
                path.addAll(local.suffix());
                anchor = Optional.of(new ModelStructure.Anchor(path, local.result()));
            }
        }
        return new ModelStructure(use.layer(),
                use.children().stream().map(child -> structure(child, ids, producers, suppliedInitialization)).toList(),
                AuthoredLinear.withoutRecipes(use.attributes(), use.stateUses(), suppliedInitialization),
                Optional.ofNullable(use.id()), use.stateUses(), anchor);
    }

    private static void checkBindable(Graph graph) {
        for (var node : graph.nodes()) {
            switch (node.operation()) {
                case GraphOperation.Primitive ignored -> {}
                case GraphOperation.Alias ignored -> {}
                case GraphOperation.If branch -> {
                    if (!branch.whenTrue().residuals().isEmpty() || !branch.whenFalse().residuals().isEmpty())
                        throw new UnsupportedOperationException("Authored If cannot retain residuals");
                    checkBindable(branch.whenTrue().graph());
                    checkBindable(branch.whenFalse().graph());
                }
                case GraphOperation.While loop -> {
                    checkBindable(loop.condition().graph());
                    checkBindable(loop.body().graph());
                }
                case GraphOperation.Scan scan -> {
                    if (LegacyModelTrace.legacyScan() || scan.lengthAware() || scan.activity().isPresent())
                        throw new UnsupportedOperationException("Authored Scan requires a plain step");
                    checkBindable(scan.body().graph());
                }
                default -> throw new UnsupportedOperationException("Cannot bind authored operation: " + node.operation());
            }
        }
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
