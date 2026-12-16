package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TrainingInfoProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** Emits a stateful program as ordinary ONNX graphs and ordered TrainingInfo bindings. */
final class OnnxTrainingExport {
    private final ModelArtifact artifact;
    private final Map<String, OnnxStructuredExport.Slot> states = new LinkedHashMap<>();
    private final Set<String> mutable = new HashSet<>();
    private final Set<String> initialized = new HashSet<>();
    private final Set<String> updateTargets = new HashSet<>();
    private final List<String> resetBindings;
    private final Set<String> earlierWrites = new HashSet<>();
    private final Map<String, Integer> localSlots = new HashMap<>();
    private final OnnxValueTrainingExport values;
    private final Set<String> occupied = new HashSet<>();
    private final List<OnnxExport.Initializer> weights = new ArrayList<>();
    private final GraphProto.Builder root;
    private final Set<String> rootInputs;
    private final Map<String, ValueInfoProto> rootInputInfo = new HashMap<>();
    private final Set<String> rootOutputs;
    private final Set<String> rootNames;
    private final int opset;
    private long hostBytes;
    private long wireBytes;
    private int serial;

    private OnnxTrainingExport(ModelArtifact artifact, GraphProto.Builder root, int opset,
                               Map<String, OnnxStructuredExport.Slot> states,
                               List<OnnxExport.Initializer> weights, Set<String> reserved) {
        this.artifact = artifact;
        this.root = root;
        this.opset = opset;
        this.values = new OnnxValueTrainingExport(artifact, opset, reserved);
        this.states.putAll(states);
        weights.forEach(this::weight);
        rootInputs = Set.copyOf(artifact.program().inputNames());
        rootOutputs = Set.copyOf(artifact.program().outputNames());
        root.getInputList().forEach(p -> {
            occupied.add(p.getName());
            rootInputInfo.put(p.getName(), p);
        });
        root.getOutputList().forEach(p -> occupied.add(p.getName()));
        root.getInitializerList().forEach(p -> occupied.add(p.getName()));
        root.getNodeList().forEach(n -> occupied.addAll(n.getOutputList()));
        root.getSparseInitializerList().forEach(p -> occupied.add(p.getValues().getName()));
        rootNames = Set.copyOf(occupied);
        reserved.addAll(rootNames);
        this.occupied.addAll(reserved);
        var training = artifact.program().statefulTraining().orElseThrow();
        mutable.addAll(training.resetSources().keySet());
        for (var algorithm : training.algorithms()) algorithm.initialization().ifPresent(phase -> {
            for (var change : updates(phase)) initialized.add(change.name());
        });
        for (int index = 0; index < training.algorithms().size(); index++) {
            var algorithm = training.algorithms().get(index);
            if (algorithm.update().isEmpty()) continue;
            var phase = algorithm.update().orElseThrow();
            for (var change : updates(phase)) {
                String slot = change.name();
                require(training.initialValues().containsKey(slot) || training.resetSources().containsKey(slot)
                                || initialized.contains(slot),
                        "ONNX cannot preserve initialization of " + algorithm.name() + " update slot " + slot
                                + " without a reset source or an initialization write");
                mutable.add(slot);
                updateTargets.add(slot);
            }
            if (phase instanceof StatefulTraining.ValueStep step) {
                for (var bound : OnnxValueTrainingExport.bindings(step.graph().root())) {
                    if (bound.position() < 0 || states.containsKey(bound.slot())) continue;
                    var previous = localSlots.putIfAbsent(bound.slot(), index);
                    require(previous == null || previous == index,
                            "ONNX cannot share an algorithm-local default for slot " + bound.slot()
                                    + " in " + algorithm.name());
                }
            }
        }
        mutable.addAll(initialized);
        resetBindings = resets(training);
        for (var entry : training.schema().entries()) if (entry.role() == StateRole.RNG) {
            String saved = training.resetSources().get(entry.name());
            require(saved != null && !differs(entry.name(), saved),
                    "ONNX cannot preserve the current checkpoint of private training RNG slot " + entry.name());
        }
    }

    static OnnxExport.Prepared prepare(ModelArtifact artifact) {
        var program = artifact.program();
        var training = program.statefulTraining().orElseThrow();
        require(!training.algorithms().isEmpty(), "ONNX cannot preserve a training definition without an algorithm");
        var structured = program.structuredInference().orElse(null);
        int opset = structured == null
                ? OnnxExport.minimumOpset(program.annotations().flatMap(GraphAnnotations::exportGraph)
                        .orElse(program.inference().graph().graph()))
                : OnnxStructuredExport.minimumOpset(structured.root());
        var reserved = new HashSet<String>();
        for (var algorithm : training.algorithms()) {
            if (algorithm.initialization().isPresent()) opset = Math.max(opset, required(algorithm.initialization().orElseThrow()));
            if (algorithm.update().isPresent()) {
                var phase = algorithm.update().orElseThrow();
                opset = Math.max(opset, required(phase));
                reserved.addAll(phase.inputs());
                reserved.addAll(phase.outputs());
                if (phase instanceof StatefulTraining.ValueStep value) {
                    for (var bound : OnnxValueTrainingExport.bindings(value.graph().root())) reserved.add(bound.port().name());
                }
            }
        }
        ModelProto.Builder model;
        var states = new LinkedHashMap<String, OnnxStructuredExport.Slot>();
        List<OnnxExport.Initializer> weights;
        if (structured == null) {
            var stateNames = new LinkedHashMap<String, String>();
            var inference = OnnxExport.prepareWithStateNames(program, artifact.state()::data, opset, stateNames);
            model = inference.metadata().toBuilder();
            weights = inference.initializers();
            stateNames.forEach((slot, wire) -> states.put(slot,
                    new OnnxStructuredExport.Slot(wire, new ValueType.Tensor(training.schema().entry(slot).descriptor()))));
        } else {
            var deployment = OnnxStructuredExport.emitRoot(artifact, OnnxStructuredExport.name(program), structured.root(),
                    opset, reserved, program.inputNames(), program.outputNames(), Set.of(), Set.of());
            model = OnnxStructuredExport.model(program, deployment, opset);
            weights = deployment.weights();
            states.putAll(deployment.slots());
        }
        model.setIrVersion(Math.max(7, model.getIrVersion()));
        var writer = new OnnxTrainingExport(artifact, model.getGraphBuilder(), opset, states, weights, reserved);
        if (structured != null) writer.checkStructuredStorage(structured.root(), "inference");
        for (int i = 0; i < training.algorithms().size(); i++)
            model.addTrainingInfo(writer.emit(training.algorithms().get(i), i, training));
        var domains = model.getOpsetImportList().stream().map(OperatorSetIdProto::getDomain).toList();
        if (writer.values.ml() && !domains.contains("ai.onnx.ml"))
            model.addOpsetImport(OperatorSetIdProto.newBuilder().setDomain("ai.onnx.ml").setVersion(4));
        if (writer.values.synaptikOps() && !domains.contains(OnnxMapAdjointOps.DOMAIN))
            model.addOpsetImport(OperatorSetIdProto.newBuilder()
                    .setDomain(OnnxMapAdjointOps.DOMAIN).setVersion(OnnxMapAdjointOps.VERSION));
        var metadata = model.build();
        require(metadata.getSerializedSize() <= Onnx.MAX_BYTES, "ONNX training graph exceeds the 16 MiB limit");
        return new OnnxExport.Prepared(metadata, List.copyOf(writer.weights), writer.wireBytes,
                OnnxExport.fitsEmbedded(metadata, writer.weights, writer.wireBytes));
    }

    private static int required(StatefulTraining.Phase phase) {
        return switch (phase) {
            case StatefulTraining.Step step -> OnnxExport.minimumOpset(
                    step.annotations().flatMap(GraphAnnotations::exportGraph).orElse(step.graph().graph().graph()));
            case StatefulTraining.ValueStep step -> OnnxStructuredExport.minimumOpset(step.graph().root());
        };
    }

    private record Update(String name, int index) {}

    private record Body(GraphProto.Builder graph, Map<Integer, String> publications,
                        Map<String, OnnxStructuredExport.Slot> localStates) {}

    private TrainingInfoProto.Builder emit(StatefulTraining.Algorithm algorithm, int index, StatefulTraining training) {
        String name = algorithm.name();
        var info = TrainingInfoProto.newBuilder();
        var update = algorithm.update().orElse(null);
        var body = update == null ? new Body(GraphProto.newBuilder().setName(name), Map.of(), Map.of())
                : updateBody(update, name, index);
        if (update != null) bindUpdate(update, body, info, index);
        info.setAlgorithm(body.graph());
        var phase = algorithm.initialization().orElse(null);
        Body initialization = phase == null ? null : body(phase, name + " initialization", true, index);
        if (initialization != null) for (var change : updates(phase)) {
            var slot = target(body, change.name(), resultType(phase, change.index()), index, name + " initialization");
            info.addInitializationBinding(binding(slot.name(), initialization.publications().get(change.index())));
            earlierWrites.add(change.name());
        }
        for (var slotName : resetBindings) {
            if (localSlots.getOrDefault(slotName, 0) != index) continue;
            if (initialization == null)
                initialization = new Body(GraphProto.newBuilder().setName(name + "_init"), Map.of(), Map.of());
            var slot = target(body, slotName, null, index, name + " initialization");
            var graph = initialization.graph();
            String value = fresh("reset");
            var baseline = training.initialValues().get(slotName);
            if (baseline != null) storedInitializer(graph, value, baseline, index);
            else initializer(graph, value, training.resetSources().get(slotName), index, slot.type());
            graph.addOutput(OnnxValueTypes.port(value, slot.type()));
            info.addInitializationBinding(binding(slot.name(), value));
        }
        if (initialization != null) info.setInitialization(initialization.graph());
        return info;
    }

    private List<String> resets(StatefulTraining training) {
        var result = new ArrayList<String>();
        training.resetSources().forEach((slot, baseline) -> {
            if (!initialized.contains(slot) && training.schema().entry(slot).role() != StateRole.RNG
                    && (!updateTargets.contains(slot) || differs(slot, baseline))) result.add(slot);
        });
        training.initialValues().forEach((slot, baseline) -> {
            if (!initialized.contains(slot) && !baseline.equals(artifact.storedValues().get(slot))) result.add(slot);
        });
        return result;
    }

    private boolean differs(String slot, String baseline) {
        return artifact.state().data(baseline).mismatch(artifact.state().data(slot)) >= 0;
    }

    private String initializationRead(String slot, String where) {
        require(!earlierWrites.contains(slot), "ONNX " + where + " cannot read previously initialized slot " + slot
                + " from its isolated initialization graph");
        var training = artifact.program().statefulTraining().orElseThrow();
        var saved = training.resetSources().get(slot);
        if (saved != null) return saved;
        require(!mutable.contains(slot) || training.initialValues().containsKey(slot),
                "ONNX " + where + " cannot read live checkpoint slot " + slot + " in an isolated initialization graph");
        return slot;
    }

    private Body updateBody(StatefulTraining.Phase phase, String name, int index) {
        var required = artifact.program().inputNames();
        var supplied = phase.inputs();
        require(supplied.size() >= required.size() && supplied.subList(0, required.size()).equals(required),
                "ONNX " + name + " update must inherit inference inputs in order: " + required);
        for (int i = required.size(); i < supplied.size(); i++)
            require(!rootNames.contains(supplied.get(i)),
                    "ONNX " + name + " update input collides with an inference value: " + supplied.get(i));
        for (String nameOut : phase.outputs())
            require(!rootNames.contains(nameOut),
                    "ONNX " + name + " update output collides with an inference value: " + nameOut);
        var program = artifact.program();
        var bound = phase instanceof StatefulTraining.ValueStep step
                ? OnnxValueTrainingExport.bindings(step.graph().root()) : List.<OnnxValueTrainingExport.Bound>of();
        for (var input : root.getInputList()) if (!rootInputs.contains(input.getName())) {
            var shared = bound.stream().filter(port -> port.position() >= 0 && port.port().name().equals(input.getName()))
                    .findFirst().orElse(null);
            require(shared != null && states.containsKey(shared.slot()) && states.get(shared.slot()).name().equals(input.getName()),
                    "ONNX " + name + " update cannot inherit inference default " + input.getName());
        }
        var emitted = body(phase, name, false, index);
        // A default on an inference initializer is permitted only at its native position in
        // the phase. A default that already belongs to inference must not be redeclared.
        if (phase instanceof StatefulTraining.ValueStep) {
            var full = new ArrayList<String>();
            root.getInputList().forEach(port -> full.add(port.getName()));
            for (var input : emitted.graph().getInputList()) {
                if (!rootInputInfo.containsKey(input.getName())) full.add(input.getName());
            }
            for (var port : bound) if (port.position() >= 0)
                require(port.position() < full.size() && full.get(port.position()).equals(port.port().name()),
                        "ONNX " + name + " update cannot preserve the position of default " + port.port().name());
            var declarations = emitted.graph().getInputList().stream().toList();
            emitted.graph().clearInput();
            for (var port : declarations) {
                if (rootInputInfo.containsKey(port.getName())) declareInput(emitted.graph(), Set.of(), port);
                else emitted.graph().addInput(port);
            }
        }
        return emitted;
    }

    private Body body(StatefulTraining.Phase phase, String name, boolean initialization, int index) {
        if (phase instanceof StatefulTraining.Step step) return tensorBody(step, name, initialization, index);
        var value = (StatefulTraining.ValueStep) phase;
        checkStructuredStorage(value.graph().root(), name);
        var inherited = new HashSet<String>();
        var aliases = new HashMap<String, String>();
        var initialValues = artifact.program().statefulTraining().orElseThrow().initialValues();
        var baselineReads = new LinkedHashMap<OnnxValueTrainingExport.Bound, String>();
        for (var bound : OnnxValueTrainingExport.bindings(value.graph().root())) {
            String slot = bound.slot();
            String wire = bound.port().name();
            if (initialization) {
                String saved = initializationRead(slot, name);
                var baseline = initialValues.get(slot);
                if (!saved.equals(slot) && differs(slot, saved) || baseline != null && !baseline.equals(artifact.storedValues().get(slot))) {
                    inherited.add(wire);
                    baselineReads.put(bound, saved);
                }
                continue;
            }
            if (bound.position() >= 0 && localSlots.containsKey(slot)) {
                require(!rootNames.contains(wire), "ONNX " + name + " default collides with an inference value: " + wire);
                continue;
            }
            var rootSlot = rootSlot(slot, bound.type(), index, name);
            boolean rootDefault = rootInputInfo.containsKey(rootSlot.name());
            require(!rootDefault || bound.position() >= 0,
                    "ONNX " + name + " reads inference default " + rootSlot.name() + " as private slot " + slot);
            if (!rootSlot.name().equals(wire)) {
                require(bound.position() < 0,
                        "ONNX " + name + " cannot rename default " + wire + " of slot " + slot + " to " + rootSlot.name());
                aliases.put(wire, rootSlot.name());
            }
            inherited.add(rootSlot.name());
        }
        var emitted = values.body(value, name, inherited, aliases);
        int dense = 0;
        for (var payload : emitted.weights()) {
            weight(payload.phase(index, !initialization, dense));
            if (payload.rootDense()) dense++;
        }
        baselineReads.forEach((bound, source) -> {
            var baseline = initialValues.get(bound.slot());
            if (baseline == null) initializer(emitted.graph(), bound.port().name(), source, index, bound.type());
            else storedInitializer(emitted.graph(), bound.port().name(), baseline, index);
        });
        var publications = new LinkedHashMap<Integer, String>();
        for (int i = 0; i < emitted.graph().getOutputCount(); i++)
            publications.put(i, emitted.graph().getOutput(i).getName());
        return new Body(emitted.graph(), publications, emitted.slots());
    }

    private void checkStructuredStorage(StructuredGraph.Block block, String where) {
        var mutableBindings = new HashSet<String>();
        for (var read : OnnxValueTrainingExport.bindings(block)) {
            require(!mutable.contains(read.slot()) || mutableBindings.add(read.slot()),
                    "ONNX " + where + " has multiple bindings for the same mutable slot " + read.slot());
        }
        var bound = new HashSet<String>();
        for (var step : block.steps()) if (step instanceof StructuredGraph.Builtin read && OnnxStructuredExport.bound(read))
            bound.add(read.inputs().getFirst());
        for (var declaration : block.steps()) {
            var step = declaration instanceof StructuredGraph.Annotated a ? a.operation() : declaration;
            switch (step) {
                case StructuredGraph.Kernel kernel -> {
                    for (var slot : kernel.stateNames().values()) require(!mutable.contains(slot)
                                    || artifact.state().schema().entry(slot).role() == StateRole.RNG,
                            "ONNX " + where + " would freeze mutable kernel state " + slot
                                    + "; pass it as a named structured state input");
                }
                case StructuredGraph.ValueConstant literal -> {
                    if (!bound.contains(literal.output().name()))
                        for (var slot : literal.stateNames()) require(!mutable.contains(slot),
                                "ONNX " + where + " would freeze mutable literal state " + slot);
                }
                case StructuredGraph.If branch -> {
                    checkStructuredStorage(branch.whenTrue(), where);
                    checkStructuredStorage(branch.whenFalse(), where);
                }
                case StructuredGraph.Loop loop -> checkStructuredStorage(loop.body(), where);
                case StructuredGraph.Scan scan -> checkStructuredStorage(scan.body(), where);
                case StructuredGraph.SequenceMap map -> checkStructuredStorage(map.body(), where);
                default -> { }
            }
        }
    }

    private static ValueType resultType(StatefulTraining.Phase phase, int index) {
        return switch (phase) {
            case StatefulTraining.ValueStep value -> value.graph().root().outputs().get(index).type();
            case StatefulTraining.Step tensor -> {
                var captured = tensor.graph().graph();
                yield new ValueType.Tensor(captured.graph().value(captured.forwardOutputs().get(index)).descriptor());
            }
        };
    }

    private void bindUpdate(StatefulTraining.Phase phase, Body body, TrainingInfoProto.Builder info, int index) {
        var graph = body.graph();
        PublicationEquivalence equivalence = null;
        var retained = new HashSet<>(phase.outputs());
        var privateTypes = new HashMap<String, ValueInfoProto>();
        for (var change : updates(phase)) {
            int result = change.index();
            String name = body.publications().get(result);
            if (result >= phase.outputs().size()) {
                if (equivalence == null) {
                    equivalence = new PublicationEquivalence(root, graph);
                    for (var output : root.getOutputList()) privateTypes.put(output.getName(), output);
                    for (var output : graph.getOutputList()) privateTypes.put(output.getName(), output);
                }
                String hint = phase.inferenceOutputs().get(result);
                String publication = null;
                if (hint != null && rootOutputs.contains(hint) && sameType(privateTypes, name, hint)
                        && equivalence.matches(name, hint)) publication = hint;
                if (publication == null) for (String output : phase.outputs()) {
                    if (sameType(privateTypes, name, output) && equivalence.matches(name, output)) {
                        publication = output;
                        break;
                    }
                }
                if (publication == null) for (var output : root.getOutputList()) {
                    if (sameType(privateTypes, name, output.getName()) && equivalence.matches(name, output.getName())) {
                        publication = output.getName();
                        break;
                    }
                }
                require(publication != null, "ONNX " + graph.getName() + " update slot " + change.name()
                        + " has no equivalent public publication" + (hint == null ? "" : ": inference " + hint)
                        + "; adding an algorithm output would change the phase signature");
                name = publication;
            }
            var target = target(body, change.name(), resultType(phase, result), index, graph.getName() + " update");
            info.addUpdateBinding(binding(target.name(), name));
        }
        var typed = new HashSet<String>();
        graph.getValueInfoList().forEach(port -> typed.add(port.getName()));
        for (int i = graph.getOutputCount() - 1; i >= 0; i--) {
            var port = graph.getOutput(i);
            if (retained.contains(port.getName())) continue;
            if (typed.add(port.getName())) graph.addValueInfo(port);
            graph.removeOutput(i);
        }
        if (!OnnxTrainingImport.hasPayload(graph.build())) {
            // Distinguish a present no-op phase from the default absent algorithm body.
            graph.addValueInfo(root.getOutput(0));
        }
    }

    private static boolean sameType(Map<String, ValueInfoProto> ports, String left, String right) {
        return ports.get(left).getType().equals(ports.get(right).getType());
    }

    private record Producer(NodeProto node, int output) {}
    private record Pair(String left, String right) {}

    private static void addProducers(GraphProto.Builder graph, Map<String, Producer> definitions) {
        for (var node : graph.getNodeList()) for (int i = 0; i < node.getOutputCount(); i++)
            if (!node.getOutput(i).isEmpty()) definitions.put(node.getOutput(i), new Producer(node, i));
    }

    /** Proves lexical identity or a bisimulation of pure ONNX value definitions. */
    private class PublicationEquivalence {
        private final Map<String, Producer> definitions = new HashMap<>();
        private final Map<String, String> immutableInputs = new HashMap<>();

        PublicationEquivalence(GraphProto.Builder inference, GraphProto.Builder algorithm) {
            addProducers(inference, definitions);
            addProducers(algorithm, definitions);
            states.forEach((slot, wire) -> {
                if (!mutable.contains(slot) && !rootInputInfo.containsKey(wire.name())
                        && wire.type() instanceof ValueType.Tensor) immutableInputs.put(wire.name(), slot);
            });
        }

        boolean matches(String left, String right) {
            var pending = new ArrayList<Pair>();
            var visited = new HashSet<Pair>();
            pending.add(new Pair(left, right));
            while (!pending.isEmpty()) {
                var pair = pending.removeLast();
                String a = unalias(pair.left());
                String b = unalias(pair.right());
                if (a.equals(b) || !visited.add(new Pair(a, b))) continue;
                var x = definitions.get(a);
                var y = definitions.get(b);
                if (x == null || y == null) {
                    if (x != y || !sameImmutableInput(a, b)) return false;
                    continue;
                }
                var first = x.node();
                var second = y.node();
                if (x.output() != y.output() || !pure(first) || !pure(second)
                        || !first.getOpType().equals(second.getOpType())
                        || !first.getAttributeList().equals(second.getAttributeList())
                        || first.getInputCount() != second.getInputCount()
                        || first.getOutputCount() != second.getOutputCount()) return false;
                for (int i = 0; i < first.getInputCount(); i++)
                    pending.add(new Pair(first.getInput(i), second.getInput(i)));
            }
            return true;
        }

        private boolean sameImmutableInput(String left, String right) {
            var a = immutableInputs.get(left);
            var b = immutableInputs.get(right);
            return a != null && b != null && states.get(a).type().equals(states.get(b).type()) && !differs(a, b);
        }

        private String unalias(String name) {
            for (var source = definitions.get(name); source != null; source = definitions.get(name)) {
                var node = source.node();
                if (!node.getDomain().isEmpty() || !node.getOpType().equals("Identity") || node.getInputCount() != 1) break;
                name = node.getInput(0);
            }
            return name;
        }
    }

    private static boolean pure(NodeProto node) {
        if (!node.getDomain().isEmpty() || node.getAttributeList().stream().anyMatch(attr -> attr.hasG()
                || attr.getGraphsCount() != 0 || attr.getType() == AttributeProto.AttributeType.GRAPH)) return false;
        return switch (node.getOpType()) {
            case "RandomNormal", "RandomUniform", "RandomNormalLike", "RandomUniformLike",
                    "Dropout", "Bernoulli", "Multinomial" -> false;
            default -> true;
        };
    }

    private static boolean reads(Graph graph, ValueId input) {
        if (graph.outputs().contains(input)) return true;
        for (var node : graph.nodes()) if (node.inputs().contains(input)) return true;
        return false;
    }

    private static List<Update> updates(StatefulTraining.Phase phase) {
        if (phase instanceof StatefulTraining.ValueStep step)
            return step.updates().entrySet().stream().map(e -> new Update(e.getKey(), e.getValue())).toList();
        var graph = ((StatefulTraining.Step) phase).graph();
        var result = new ArrayList<Update>();
        for (int i = 0; i < graph.bindings().size(); i++) {
            var binding = graph.bindings().get(i);
            var entry = graph.schema().entries().get(i);
            if (binding.updateIndex().isPresent() && entry.role() != StateRole.RNG)
                result.add(new Update(entry.name(), binding.updateIndex().getAsInt()));
        }
        return result;
    }

    private Body tensorBody(StatefulTraining.Step step, String name, boolean initialization, int algorithm) {
        var stored = step.graph();
        var graph = stored.graph().graph();
        var shell = GraphProto.newBuilder().setName(name);
        step.description().ifPresent(description -> OnnxGraphAnnotations.describeRegion(shell, description));
        var publications = new LinkedHashMap<Integer, String>();
        if (!initialization) for (int i = 0; i < step.outputs().size(); i++)
            publications.put(i, step.outputs().get(i));
        for (var change : updates(step)) publications.computeIfAbsent(change.index(), unused -> fresh("update"));
        if (initialization) {
            var rng = new HashSet<Integer>();
            for (int i = 0; i < stored.bindings().size(); i++)
                if (stored.schema().entries().get(i).role() == StateRole.RNG)
                    stored.bindings().get(i).updateIndex().ifPresent(rng::add);
            for (int i = 0; i < stored.graph().forwardOutputs().size(); i++)
                if (!rng.contains(i)) publications.computeIfAbsent(i, unused -> fresh("initial_output"));
        }
        var dimensions = step.dimensions().orElse(artifact.program().dimensions());
        var annotations = step.annotations().orElse(null);
        boolean hiddenPublication = publications.isEmpty()
                && (annotations != null || step.dimensions().isPresent() && !dimensions.isEmpty());
        if (hiddenPublication) publications.put(0, fresh("shape_check"));
        var byInput = new StateEntry[graph.inputs().size()];
        var rngEntries = new ArrayList<StateEntry>();
        var rngBindings = new ArrayList<StateBinding>();
        var outputs = new ArrayList<ValueId>();
        for (var index : publications.keySet()) outputs.add(stored.graph().forwardOutputs().get(index));
        int publicCount = outputs.size();
        for (int i = 0; i < stored.bindings().size(); i++) {
            var binding = stored.bindings().get(i);
            var entry = stored.schema().entries().get(i);
            byInput[binding.inputIndex()] = entry;
            if (entry.role() == StateRole.RNG) {
                require(binding.updateIndex().isPresent(), "A training RNG needs a private update");
                rngEntries.add(entry);
                rngBindings.add(new StateBinding(binding.inputIndex(), OptionalInt.of(outputs.size())));
                outputs.add(stored.graph().forwardOutputs().get(binding.updateIndex().getAsInt()));
            }
        }
        int argument = 0;
        var inputNames = new ArrayList<String>();
        var definitions = new HashSet<String>();
        for (int i = 0; i < byInput.length; i++) {
            var id = graph.inputs().get(i);
            var entry = byInput[i];
            if (entry == null) {
                var original = step.inputs().get(argument++);
                if (!rootInputs.contains(original)) definitions.add(original);
                inputNames.add(original);
            } else if (entry.role() != StateRole.RNG) {
                if (!initialization) inputNames.add(rootSlot(entry.name(), new ValueType.Tensor(entry.descriptor()), algorithm, name).name());
                else if (reads(step.annotations().flatMap(GraphAnnotations::exportGraph).orElse(graph), id)) {
                    var local = fresh("init_weight");
                    initializer(shell, local, initializationRead(entry.name(), name), algorithm);
                    inputNames.add(local);
                } else {
                    // Unused destination formals are not reads of the slot.
                    inputNames.add(fresh("unused_state"));
                }
            }
        }
        if (publications.isEmpty()) {
            // No public results or bound writes; retain ordinary input declarations.
            for (int i = 0, at = 0; i < byInput.length; i++) {
                if (byInput[i] != null && byInput[i].role() == StateRole.RNG) continue;
                var input = inputNames.get(at++);
                declareInput(shell, definitions, OnnxExport.valueInfo(input, graph.value(graph.inputs().get(i)).descriptor()).build());
            }
            return new Body(shell, Map.of(), Map.of());
        }
        var physical = outputs.stream().distinct().toList();
        var captured = new CapturedGraph(new Graph(graph.values(), graph.nodes(), graph.inputs(), physical), outputs, List.of());
        var pure = new StatefulGraph(captured, new StateSchema(rngEntries), rngBindings, publicCount);
        // Compile/export against disjoint scratch names first, then substitute the lexical root references.
        var locals = new ArrayList<String>(inputNames.size());
        for (int i = 0; i < inputNames.size(); i++) locals.add("train_arg_" + i);
        var results = new ArrayList<String>(publicCount);
        for (int i = 0; i < publicCount; i++) results.add("train_result_" + i);
        var program = new ModelProgram(pure, Optional.empty(), dimensions).withPortNames(locals, results);
        if (annotations != null) {
            var retained = annotations.exportGraph().map(exportGraph ->
                    new Graph(exportGraph.values(), exportGraph.nodes(), exportGraph.inputs(), physical));
            program = program.withAnnotations(new GraphAnnotations(annotations.nodes(), annotations.configurations(), retained));
        }
        var emitted = OnnxExport.prepareKernel(program, artifact.state()::data, opset).metadata().getGraph();
        var replacements = new HashMap<String, String>();
        for (int i = 0; i < inputNames.size(); i++) replacements.put(locals.get(i), inputNames.get(i));
        int index = 0;
        for (var output : publications.values()) replacements.put(results.get(index++), output);
        rewrite(emitted, shell, replacements, definitions);
        if (hiddenPublication) {
            shell.addValueInfo(shell.getOutput(0));
            shell.clearOutput();
        }
        return new Body(shell, publications, Map.of());
    }

    private void declareInput(GraphProto.Builder target, Set<String> definitions, ValueInfoProto declaration) {
        String name = declaration.getName();
        if (definitions == null || definitions.contains(name)) target.addInput(declaration);
        else {
            var rootDeclaration = rootInputInfo.get(name);
            if (rootDeclaration != null && !rootDeclaration.getType().equals(declaration.getType())) {
                var deployment = OnnxValueTypes.read(rootDeclaration.getType());
                var algorithm = OnnxValueTypes.read(declaration.getType());
                require(deployment.accepts(algorithm), "ONNX " + target.getName() + " cannot inherit inference input " + name
                        + " with phase type " + algorithm + " from " + deployment);
                target.addValueInfo(declaration);
            }
        }
    }

    private void rewrite(GraphProto source, GraphProto.Builder target, Map<String, String> captures, Set<String> definitions) {
        var names = new HashMap<>(captures);
        for (var input : source.getInputList()) {
            String at = names.computeIfAbsent(input.getName(), unused -> fresh("formal"));
            declareInput(target, definitions, input.toBuilder().setName(at).build());
        }
        for (var initializer : source.getInitializerList()) names.put(initializer.getName(), fresh("constant"));
        for (var node : source.getNodeList()) for (var value : node.getOutputList())
            if (!value.isEmpty()) names.computeIfAbsent(value, unused -> fresh("value"));
        for (var initializer : source.getInitializerList()) target.addInitializer(initializer.toBuilder().setName(names.get(initializer.getName())));
        for (var info : source.getValueInfoList()) target.addValueInfo(info.toBuilder().setName(rename(names, info.getName())));
        for (var output : source.getOutputList()) target.addOutput(output.toBuilder().setName(rename(names, output.getName())));
        for (var node : source.getNodeList()) {
            var next = node.toBuilder().clearInput().clearOutput();
            node.getInputList().forEach(n -> next.addInput(rename(names, n)));
            node.getOutputList().forEach(n -> next.addOutput(rename(names, n)));
            OnnxGraphAnnotations.renamePlacements(next, name -> rename(names, name));
            for (int i = 0; i < node.getAttributeCount(); i++) {
                var attr = node.getAttribute(i);
                if (attr.hasG()) {
                    var region = GraphProto.newBuilder().setName(fresh("region"));
                    var lexical = new HashMap<>(names);
                    for (var input : attr.getG().getInputList()) lexical.remove(input.getName());
                    for (var child : attr.getG().getNodeList()) child.getOutputList().forEach(lexical::remove);
                    rewrite(attr.getG(), region, lexical, null);
                    next.setAttribute(i, attr.toBuilder().setG(region));
                }
            }
            target.addNode(next);
        }
    }

    private static String rename(Map<String, String> names, String name) {
        if (name.isEmpty()) return name;
        String renamed = names.get(name);
        require(renamed != null, "Training export has an unbound tensor: " + name);
        return renamed;
    }

    private OnnxStructuredExport.Slot target(Body body, String name, ValueType result, int index, String where) {
        var slot = body.localStates().get(name);
        if (slot == null) {
            var logical = result instanceof ValueType.Complex complex && complex.shape().isFullyStatic() && !states.containsKey(name)
                    ? result : null;
            slot = rootSlot(name, logical, index, where);
        }
        require(result == null || result.accepts(slot.type()),
                "ONNX " + where + " cannot bind result " + result + " to slot " + name + " of type " + slot.type());
        return slot;
    }

    private OnnxStructuredExport.Slot rootSlot(String name, ValueType requested, int index, String where) {
        var slot = states.get(name);
        if (slot != null) {
            require(requested == null || slot.type().equals(requested), "ONNX " + where + " views slot " + name
                    + " as " + requested + ", but the inference initializer is " + slot.type());
            return slot;
        }
        require(!localSlots.containsKey(name), "ONNX " + where + " cannot access algorithm-local default slot " + name
                + " owned by algorithm " + localSlots.get(name) + " from algorithm " + index);
        var stored = artifact.storedValues().get(name);
        ValueType type = stored != null ? stored.type() : requested != null ? requested
                : new ValueType.Tensor(artifact.state().schema().entry(name).descriptor());
        var wire = fresh("state");
        if (stored != null) storedInitializer(root, wire, stored, -1);
        else initializer(root, wire, name, -1, type);
        slot = new OnnxStructuredExport.Slot(wire, type);
        states.put(name, slot);
        return slot;
    }

    private void storedInitializer(GraphProto.Builder graph, String name, StoredValue value, int algorithm) {
        switch (value) {
            case StoredValue.Text text -> graph.addInitializer(OnnxStoredValueExport.text(name, text));
            case StoredValue.Sparse sparse -> {
                OnnxStoredValueExport.sparse(graph, name, sparse,
                        payload -> weight(algorithm < 0 ? payload : payload.phase(algorithm, false, 0)));
                graph.addValueInfo(OnnxValueTypes.port(name, sparse.type()));
            }
        }
    }

    private void initializer(GraphProto.Builder graph, String name, String state, int algorithm) {
        initializer(graph, name, state, algorithm, new ValueType.Tensor(artifact.state().schema().entry(state).descriptor()));
    }

    private void initializer(GraphProto.Builder graph, String name, String state, int algorithm, ValueType type) {
        var descriptor = artifact.state().schema().entry(state).descriptor();
        var format = OnnxTensor.of(descriptor);
        require(Onnx.tensorBytes(descriptor) <= Onnx.MAX_WEIGHT_BYTES && graph.getInitializerCount() < Onnx.MAX_NODES,
                "Training initializer exceeds ONNX storage limits: " + state);
        var tensor = TensorProto.newBuilder().setName(name).setDataType(OnnxValueTypes.dtype(type));
        for (long extent : OnnxValueTypes.shape(type).toLongArray()) tensor.addDims(extent);
        var data = artifact.state().data(state);
        weight(algorithm < 0 ? OnnxExport.Initializer.appended(format, data, graph.getInitializerCount())
                : OnnxExport.Initializer.initialization(format, data, algorithm, graph.getInitializerCount()));
        graph.addInitializer(tensor);
    }

    private void weight(OnnxExport.Initializer weight) {
        weights.add(weight);
        wireBytes = Math.addExact(wireBytes, weight.wireLength());
        hostBytes = Math.addExact(hostBytes, weight.data().byteSize());
        require(wireBytes <= Onnx.MAX_TOTAL_WEIGHT_BYTES && hostBytes <= Onnx.MAX_TOTAL_WEIGHT_BYTES,
                "ONNX training initializers exceed the aggregate weight limit");
    }

    private String fresh(String stem) {
        String name;
        do name = "synaptik_training_" + stem + "_" + serial++; while (!occupied.add(name));
        return name;
    }

    private static StringStringEntryProto.Builder binding(String name, String value) {
        return StringStringEntryProto.newBuilder().setKey(name).setValue(value);
    }
}
