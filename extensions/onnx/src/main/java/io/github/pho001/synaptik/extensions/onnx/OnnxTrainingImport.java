package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.StringStringEntryProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.lang.foreign.MemorySegment;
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

final class OnnxTrainingImport {
    private OnnxTrainingImport() {}

    static ModelArtifact read(ModelProto model, OnnxExternalData external) {
        require(model.getIrVersion() >= 7, "ONNX TrainingInfo requires IR 7 or later");
        require(model.hasGraph(), "ONNX TrainingInfo requires an inference graph");
        require(model.getTrainingInfoCount() <= Onnx.MAX_NODES, "Too many ONNX training algorithms");
        var inference = model.getGraph();
        checkGraph(inference, "inference graph");
        var inferenceInitializers = initializerNames(inference);
        var inferenceInputs = new HashSet<String>();
        for (var input : inference.getInputList()) inferenceInputs.add(input.getName());
        var inferenceOutputs = outputIndices(inference).keySet();
        var inferenceTargets = new HashSet<String>();
        var updateTargets = new HashSet<String>();
        var guardedRoot = new HashSet<String>();
        boolean structured = structured(inference);
        var sources = new ArrayList<Source>(model.getTrainingInfoCount());
        for (var info : model.getTrainingInfoList()) {
            require(info.getUnknownFields().asMap().isEmpty(), "Unsupported ONNX TrainingInfo fields");
            var initialization = info.getInitialization();
            var algorithm = info.getAlgorithm();
            var name = algorithm.getName().isEmpty() ? "training_" + sources.size() : algorithm.getName();
            checkGraph(initialization, name + " initialization");
            checkGraph(algorithm, name + " update");
            structured |= structured(initialization) || structured(algorithm);
            require(initialization.getInputCount() == 0, "ONNX training initialization has inputs: " + name);
            var local = initializerNames(algorithm);
            for (var initializer : local) {
                require(!inferenceInputs.contains(initializer),
                        "ONNX training initializer cannot default an inference input: " + initializer);
            }
            for (var input : algorithm.getInputList()) {
                if (local.contains(input.getName()) || inferenceInitializers.contains(input.getName())) structured = true;
                if (inferenceInitializers.contains(input.getName())) guardedRoot.add(input.getName());
            }
            var updateOutputs = outputIndices(algorithm);
            for (String output : updateOutputs.keySet()) {
                require(!inferenceOutputs.contains(output), "Duplicate ONNX training output: " + output);
            }
            var initBindings = bindings(info.getInitializationBindingList(), inferenceInitializers, local,
                    outputIndices(initialization).keySet(), Set.of(), name + " initialization");
            var updateBindings = bindings(info.getUpdateBindingList(), inferenceInitializers, local,
                    updateOutputs.keySet(), inferenceOutputs, name + " update");
            for (String target : updateBindings.keySet()) {
                require(updateTargets.add(target), "Duplicate ONNX update_binding target across algorithms: " + target);
            }
            var localTargets = new HashSet<String>();
            classifyTargets(initBindings, inferenceInitializers, inferenceTargets, localTargets);
            classifyTargets(updateBindings, inferenceInitializers, inferenceTargets, localTargets);
            sources.add(new Source(name, initialization, algorithm, initBindings, updateBindings, localTargets));
        }

        var scratch = model.toBuilder().clearTrainingInfo().build();
        structured |= hasStoredTarget(inference, inferenceTargets);
        for (var source : sources) structured |= hasStoredTarget(source.update(), source.localTargets());
        if (!structured && model.getFunctionsCount() != 0) {
            structured = structured(OnnxImport.expand(scratch).graph());
            for (var source : sources) {
                if (structured) break;
                if (hasPayload(source.initialization()))
                    structured = structured(OnnxImport.expand(scratch.toBuilder().setGraph(source.initialization()).build()).graph());
                if (!structured && hasPayload(source.update()))
                    structured = structured(OnnxImport.expand(scratch.toBuilder()
                            .setGraph(combine(inference, source.update(), source.name()).addAllOutput(inference.getOutputList())).build()).graph());
            }
        }
        if (structured) return OnnxValueTrainingImport.read(scratch, sources, inferenceTargets, guardedRoot, external);
        var promotedInference = promote(inference, inferenceTargets);
        var baseline = capture(scratch, promotedInference, "inference graph", external);
        var program = baseline.program();
        var inferenceSlots = defaultSlots(baseline);
        var state = new State();
        for (var entry : baseline.state().schema().entries()) {
            state.copy(entry, entry.name(), baseline.state());
            if (entry.role() == StateRole.RNG) state.reset(entry.name());
        }
        for (var initializer : inference.getInitializerList()) {
            var name = initializer.getName();
            if (inferenceTargets.contains(name)) state.reset(inferenceSlots.get(name));
        }
        // Promotion is a capture detail; only original graph inputs are public defaults.
        program = program.withInputDefaults(program.inputDefaults().stream()
                .filter(input -> input.position() < inference.getInputCount()).toList());
        var algorithms = new ArrayList<StatefulTraining.Algorithm>(sources.size());
        for (int i = 0; i < sources.size(); i++) {
            var source = sources.get(i);
            var scope = "onnx/training_" + i;
            var slots = new HashMap<>(inferenceSlots);
            var update = update(source, scratch, promotedInference, scope + "/update", slots, state,
                    program.dimensions(), external);
            var initialization = initialize(source, scratch, scope + "/initialization", slots, state, program.dimensions(), external);
            algorithms.add(new StatefulTraining.Algorithm(source.name(), initialization, update));
        }
        var schema = new StateSchema(List.copyOf(state.entries.values()));
        var training = new StatefulTraining(schema, state.resetSources, algorithms);
        var snapshot = schema.equals(baseline.state().schema()) ? baseline.state() : StateSnapshot.copyOf(schema, state.payloads);
        return new ModelArtifact(program.withStatefulTraining(training), snapshot);
    }

    record Source(String name, GraphProto initialization, GraphProto update,
                  Map<String, String> initBindings, Map<String, String> updateBindings, Set<String> localTargets) {}

    private static void checkGraph(GraphProto graph, String where) {
        require(graph.getUnknownFields().asMap().isEmpty(),
                "Unsupported ONNX graph fields in " + where);
    }

    private static boolean structured(GraphProto graph) {
        return OnnxStructuredImport.usesStructuredValues(graph) || OnnxGraphAnnotations.regionsAnnotated(graph);
    }

    private static Set<String> initializerNames(GraphProto graph) {
        var entries = new HashSet<String>();
        for (var initializer : graph.getInitializerList()) {
            var name = initializer.getName();
            require(!name.isEmpty() && entries.add(name),
                    "Empty or duplicate ONNX initializer: " + name);
        }
        for (var initializer : graph.getSparseInitializerList()) {
            String name = initializer.getValues().getName();
            require(!name.isEmpty() && entries.add(name), "Empty or duplicate ONNX initializer: " + name);
        }
        return entries;
    }

    private static boolean hasStoredTarget(GraphProto graph, Set<String> targets) {
        return graph.getInitializerList().stream().anyMatch(initializer -> initializer.getDataType() == OnnxValueTypes.STRING
                && targets.contains(initializer.getName()))
                || graph.getSparseInitializerList().stream().anyMatch(initializer -> targets.contains(initializer.getValues().getName()));
    }

    private static Map<String, Integer> outputIndices(GraphProto graph) {
        var outputs = new HashMap<String, Integer>();
        for (int i = 0; i < graph.getOutputCount(); i++) {
            var name = graph.getOutput(i).getName();
            require(!name.isEmpty() && outputs.putIfAbsent(name, i) == null, "Empty or duplicate ONNX graph output: " + name);
        }
        return outputs;
    }

    private static Map<String, String> bindings(List<StringStringEntryProto> entries, Set<String> inference,
                                                 Set<String> local, Set<String> outputs, Set<String> otherOutputs,
                                                 String where) {
        var bindings = new LinkedHashMap<String, String>();
        for (var entry : entries) {
            String target = entry.getKey(), output = entry.getValue();
            require(entry.hasKey() && entry.hasValue() && !target.isEmpty() && !output.isEmpty()
                    && entry.getUnknownFields().asMap().isEmpty(), "Malformed ONNX training binding in " + where);
            require(inference.contains(target) ^ local.contains(target), "ONNX training target must name an "
                    + "initializer of inference or its own algorithm: " + target + " in " + where);
            require(outputs.contains(output) || otherOutputs.contains(output),
                    "ONNX training binding must name a declared output: " + output + " in " + where);
            require(bindings.putIfAbsent(target, output) == null, "Duplicate ONNX training target: " + target + " in " + where);
        }
        return bindings;
    }

    private static void classifyTargets(Map<String, String> bindings, Set<String> inference,
                                        Set<String> inferenceTargets, Set<String> localTargets) {
        for (String target : bindings.keySet()) {
            (inference.contains(target) ? inferenceTargets : localTargets).add(target);
        }
    }

    private static GraphProto promote(GraphProto graph, Set<String> targets) {
        if (targets.isEmpty()) return graph;
        var existingInputs = new HashSet<String>();
        for (var input : graph.getInputList()) existingInputs.add(input.getName());
        var promoted = graph.toBuilder();
        for (var initializer : graph.getInitializerList()) {
            String name = initializer.getName();
            if (!targets.contains(name) || existingInputs.contains(name)) continue;
            require(initializer.getDimsCount() <= 32, "Initializer rank exceeds 32: " + name);
            var descriptor = OnnxTensor.of(initializer.getDataType()).descriptor(
                    Shape.of(initializer.getDimsList().stream().mapToLong(Long::longValue).toArray()));
            promoted.addInput(OnnxExport.valueInfo(name, descriptor));
        }
        return promoted.build();
    }

    private static ModelArtifact capture(ModelProto model, GraphProto graph, String where, OnnxExternalData external) {
        var artifact = OnnxImport.convert(model.toBuilder().setGraph(graph).build(), external, null, false);
        require(artifact.program().tensorInference().isPresent(), "Structured values in ONNX TrainingInfo are unsupported: " + where);
        return artifact;
    }

    private static Map<String, String> defaultSlots(ModelArtifact artifact) {
        var slots = new HashMap<String, String>();
        for (var input : artifact.program().inputDefaults()) slots.put(input.name(), input.stateName());
        return slots;
    }

    private static Optional<StatefulTraining.Phase> update(Source source, ModelProto scratch, GraphProto inference,
                                                          String scope, Map<String, String> slots, State state,
                                                          Map<Dimension, Long> inferenceDimensions, OnnxExternalData external) {
        var algorithm = promote(source.update(), source.localTargets());
        boolean described = !algorithm.getDocString().isEmpty() || algorithm.getMetadataPropsCount() != 0
                || algorithm.getNodeList().stream().anyMatch(OnnxGraphAnnotations::annotated);
        if (!hasPayload(algorithm) && source.updateBindings().isEmpty() && !described) return Optional.empty();
        var combined = combine(inference, algorithm, source.name());
        var inferenceOutputs = new LinkedHashMap<Integer, String>();
        var retainedOutputs = new HashSet<>(source.updateBindings().values());
        boolean hasStep = combined.getOutputCount() != 0 || !retainedOutputs.isEmpty();
        for (var output : inference.getOutputList()) {
            if (retainedOutputs.contains(output.getName())) {
                inferenceOutputs.put(combined.getOutputCount(), output.getName());
                combined.addOutput(output);
            } else if (!hasStep) combined.addOutput(output);
            else combined.addValueInfo(output);
        }
        var combinedGraph = combined.build();
        var artifact = capture(scratch, combinedGraph, source.name() + " update", external);
        var aliases = new HashMap<String, String>();
        for (var input : artifact.program().inputDefaults()) {
            String raw = input.stateName();
            if (source.localTargets().contains(input.name())) {
                String name = scope + "/" + raw;
                slots.put(input.name(), name);
                state.copy(artifact.state().schema().entry(raw), name, artifact.state());
                state.reset(name);
            } else {
                String existing = slots.get(input.name());
                if (existing != null) aliases.put(raw, existing);
            }
        }
        if (!hasStep && !described) return Optional.empty();
        var indices = outputIndices(combinedGraph);
        var writes = new HashMap<String, OptionalInt>();
        source.updateBindings().forEach((target, output) -> writes.put(slots.get(target), OptionalInt.of(indices.get(output))));
        var captured = freeze(artifact, scope, aliases, writes, algorithm.getOutputCount(), state);
        return Optional.of(new StatefulTraining.Step(captured, artifact.program().inputNames(),
                algorithm.getOutputList().stream().map(ValueInfoProto::getName).toList(), inferenceOutputs,
                phaseDimensions(artifact, inferenceDimensions), OnnxGraphAnnotations.regionDescription(algorithm),
                phaseAnnotations(artifact)));
    }

    private static Optional<StatefulTraining.Phase> initialize(Source source, ModelProto scratch, String scope,
                                                              Map<String, String> slots, State state,
                                                              Map<Dimension, Long> inferenceDimensions, OnnxExternalData external) {
        var initialization = source.initialization();
        if (!hasPayload(initialization)) return Optional.empty();
        require(initialization.getOutputCount() > 0,
                "Nonempty ONNX training initialization must declare an output: " + source.name());
        if (initialization.getName().isEmpty()) initialization = initialization.toBuilder().setName(source.name() + "_init").build();
        var artifact = capture(scratch, initialization, source.name() + " initialization", external);
        var annotations = phaseAnnotations(artifact);
        var dimensions = phaseDimensions(artifact, inferenceDimensions);
        var captured = freeze(artifact, scope, Map.of(), Map.of(), 0, state);
        if (!source.initBindings().isEmpty()) {
            // Append unused destination inputs only after capture. They must not become visible
            // to the original isolated ONNX initialization graph or any of its lexical regions.
            var graph = captured.graph().graph();
            var values = new ArrayList<>(graph.values());
            var inputs = new ArrayList<>(graph.inputs());
            var outputs = outputIndices(initialization);
            var byName = new LinkedHashMap<String, StateBinding>();
            var schema = new ArrayList<>(captured.schema().entries());
            for (int i = 0; i < schema.size(); i++) byName.put(schema.get(i).name(), captured.bindings().get(i));
            source.initBindings().forEach((target, output) -> {
                var entry = state.entries.get(slots.get(target));
                var id = new ValueId(values.size());
                values.add(new GraphValue(id, entry.descriptor()));
                byName.put(entry.name(), new StateBinding(inputs.size(), OptionalInt.of(outputs.get(output))));
                inputs.add(id);
                schema.add(entry);
            });
            var logical = new Graph(values, graph.nodes(), inputs, graph.outputs());
            if (annotations.isPresent() && annotations.orElseThrow().exportGraph().isPresent())
                annotations = Optional.of(OnnxGraphAnnotations.appendInputs(annotations.orElseThrow(), graph, logical));
            var withDestinations = new CapturedGraph(logical, captured.graph().forwardOutputs(), captured.graph().gradients());
            captured = bound(withDestinations, schema, byName, 0);
        }
        return Optional.of(new StatefulTraining.Step(captured, List.of(), List.of(), Map.of(), dimensions,
                OnnxGraphAnnotations.regionDescription(source.initialization()), annotations));
    }

    private static Optional<Map<Dimension, Long>> phaseDimensions(ModelArtifact phase, Map<Dimension, Long> inference) {
        var captured = phase.program().dimensions();
        return captured.equals(inference) ? Optional.empty() : Optional.of(captured);
    }

    private static Optional<GraphAnnotations> phaseAnnotations(ModelArtifact phase) {
        return phase.program().annotations().filter(annotations -> !annotations.nodes().isEmpty());
    }

    static GraphProto.Builder combine(GraphProto inference, GraphProto algorithm, String name) {
        var combined = inference.toBuilder().setName(name).clearOutput().clearDocString().clearMetadataProps()
                .clearQuantizationAnnotation().addAllQuantizationAnnotation(algorithm.getQuantizationAnnotationList())
                .addAllMetadataProps(algorithm.getMetadataPropsList());
        if (algorithm.hasDocString()) combined.setDocString(algorithm.getDocString());
        return combined
                .addAllInput(algorithm.getInputList()).addAllInitializer(algorithm.getInitializerList())
                .addAllSparseInitializer(algorithm.getSparseInitializerList()).addAllNode(algorithm.getNodeList())
                .addAllValueInfo(algorithm.getValueInfoList()).addAllOutput(algorithm.getOutputList());
    }

    static boolean hasPayload(GraphProto graph) {
        return graph.getNodeCount() != 0 || graph.getInputCount() != 0 || graph.getOutputCount() != 0
                || graph.getInitializerCount() != 0 || graph.getSparseInitializerCount() != 0 || graph.getValueInfoCount() != 0
                || graph.getQuantizationAnnotationCount() != 0;
    }

    private static StatefulGraph freeze(ModelArtifact artifact, String scope, Map<String, String> aliases,
                                        Map<String, OptionalInt> writes, int publicOutputs, State state) {
        var source = artifact.program().inference();
        var entries = new ArrayList<StateEntry>();
        var bindings = new HashMap<String, StateBinding>();
        for (int i = 0; i < source.bindings().size(); i++) {
            var raw = source.schema().entries().get(i);
            String name = aliases.get(raw.name());
            if (name == null) name = scope + "/" + raw.name();
            var entry = state.copy(raw, name, artifact.state());
            if (entry.role() == StateRole.RNG) state.reset(name);
            entries.add(entry);
            var binding = source.bindings().get(i);
            bindings.put(name, new StateBinding(binding.inputIndex(), writes.getOrDefault(name, binding.updateIndex())));
        }
        return bound(source.graph(), entries, bindings, publicOutputs);
    }

    private static StatefulGraph bound(CapturedGraph graph, List<StateEntry> entries,
                                       Map<String, StateBinding> bindings, int publicOutputs) {
        var schema = new StateSchema(entries);
        return new StatefulGraph(graph, schema, schema.entries().stream().map(e -> bindings.get(e.name())).toList(), publicOutputs);
    }

    static final class State {
        final Map<String, StateEntry> entries = new HashMap<>();
        final Map<String, String> resetSources = new LinkedHashMap<>();
        final Map<String, MemorySegment> payloads = new HashMap<>();
        final Map<String, StoredValue> storedValues = new LinkedHashMap<>();
        long bytes;

        StateEntry copy(StateEntry raw, String name, StateSnapshot snapshot) {
            var entry = raw.name().equals(name) ? raw : new StateEntry(name, raw.role(), raw.descriptor());
            var existing = entries.get(name);
            if (existing == null) {
                add(entry, snapshot.data(raw.name()));
                return entry;
            }
            require(existing.equals(entry), "Incompatible ONNX training state declaration: " + name);
            return existing;
        }

        void reset(String name) {
            if (storedValues.containsKey(name)) return;
            var entry = entries.get(name);
            String source = "onnx/reset/" + resetSources.size();
            if (resetSources.putIfAbsent(name, source) == null) {
                add(new StateEntry(source, StateRole.BUFFER, entry.descriptor()), payloads.get(name));
            }
        }

        void add(StateEntry entry, MemorySegment payload) {
            charge(entry.byteSize());
            entries.put(entry.name(), entry);
            payloads.put(entry.name(), payload);
        }

        void addStored(String name, StoredValue value) {
            if (value instanceof StoredValue.Sparse sparse) charge(Math.addExact(sparse.indices().size(), sparse.data().size()));
            require(storedValues.putIfAbsent(name, value) == null, "Duplicate ONNX training stored value: " + name);
        }

        private void charge(long size) {
            require(size <= Onnx.MAX_TOTAL_WEIGHT_BYTES - bytes, "ONNX training state exceeds the weight byte limit");
            bytes += size;
        }
    }
}
