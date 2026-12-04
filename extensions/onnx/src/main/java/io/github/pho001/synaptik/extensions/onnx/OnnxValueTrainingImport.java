package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.extensions.onnx.OnnxStructuredImport.Capture;
import io.github.pho001.synaptik.extensions.onnx.OnnxStructuredImport.StateLink;
import io.github.pho001.synaptik.extensions.onnx.OnnxTrainingImport.Source;
import io.github.pho001.synaptik.extensions.onnx.OnnxTrainingImport.State;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxTrainingImport.combine;
import static io.github.pho001.synaptik.extensions.onnx.OnnxTrainingImport.hasPayload;

final class OnnxValueTrainingImport {
    private OnnxValueTrainingImport() {}

    static ModelArtifact read(ModelProto model, List<Source> sources, Set<String> inferenceTargets,
                              Set<String> guardedRoot, OnnxExternalData external) {
        var inference = model.getGraph();
        require(!inference.getName().isEmpty() && inference.getOutputCount() > 0, "Graph needs a name and at least one output");
        var ir = model.getIrVersion();
        var configurations = OnnxGraphAnnotations.readConfigurations(model.getConfigurationList(), ir);
        var state = new State();
        var capturedRootState = new HashSet<>(inferenceTargets);
        // An initializer guarded only by an algorithm remains private to inference.
        // Keep its name so ONNX export can reuse the declaration from the root graph.
        capturedRootState.addAll(guardedRoot);
        for (var input : inference.getInputList()) capturedRootState.add(input.getName());
        // Expand inference independently so algorithm declarations cannot satisfy its references.
        var baseline = OnnxStructuredImport.capture(OnnxImport.expand(model), ir, configurations, external,
                capturedRootState, Map.of(), "");
        include(state, baseline);
        var shared = baseline.links();
        for (String target : inferenceTargets) state.reset(baseline.links().get(target).name());
        var program = OnnxStructuredImport.program(baseline.graph(), OnnxImport.metadata(model, inference), configurations);

        var algorithms = new ArrayList<StatefulTraining.Algorithm>(sources.size());
        for (int index = 0; index < sources.size(); index++) {
            var source = sources.get(index);
            var scope = "onnx/training_" + index;
            var links = new HashMap<>(baseline.links());
            Optional<StatefulTraining.Phase> update = Optional.empty();
            Optional<StatefulTraining.Phase> initialization = Optional.empty();
            var algorithm = source.update();
            if (hasPayload(algorithm) || !source.updateBindings().isEmpty()) {
                var combined = combine(inference, algorithm, source.name()).addAllOutput(inference.getOutputList()).build();
                var retained = new LinkedHashMap<Integer, String>();
                var bindingResults = new HashSet<>(source.updateBindings().values());
                for (int i = 0; i < inference.getOutputCount(); i++) {
                    String name = inference.getOutput(i).getName();
                    if (bindingResults.contains(name)) retained.put(algorithm.getOutputCount() + i, name);
                }
                var privateState = new HashSet<>(capturedRootState);
                privateState.addAll(source.localTargets());
                var captured = OnnxStructuredImport.capture(OnnxImport.expand(model.toBuilder().setGraph(combined).build()),
                        ir, configurations, external, privateState, shared, scope + "/update/");
                include(state, captured);
                links.putAll(captured.links());
                for (String target : source.localTargets()) state.reset(links.get(target).name());
                update = Optional.of(phase(captured, algorithm.getOutputCount(), retained, links, source.updateBindings()));
            }
            var init = source.initialization();
            if (hasPayload(init)) {
                if (init.getName().isEmpty()) init = init.toBuilder().setName(source.name() + "_init").build();
                var captured = OnnxStructuredImport.capture(OnnxImport.expand(model.toBuilder().setGraph(init).build()),
                        ir, configurations, external, Set.of(), Map.of(), scope + "/initialization/");
                include(state, captured);
                initialization = Optional.of(phase(captured, 0, Map.of(), links, source.initBindings()));
            }
            algorithms.add(new StatefulTraining.Algorithm(source.name(), initialization, update));
        }
        var schema = new StateSchema(List.copyOf(state.entries.values()));
        var training = new StatefulTraining(schema, state.resetSources, algorithms, state.storedValues);
        return new ModelArtifact(program.withStatefulTraining(training), StateSnapshot.copyOf(schema, state.payloads), state.storedValues);
    }

    private static void include(State state, Capture capture) {
        capture.storedValues().forEach(state::addStored);
        for (var entry : capture.graph().schema().entries()) {
            var payload = capture.payloads().get(entry.name());
            if (payload != null) {
                state.add(entry, payload);
                if (entry.role() == StateRole.RNG) state.reset(entry.name());
            }
        }
    }

    private static StatefulTraining.ValueStep phase(Capture captured, int publicOutputs, Map<Integer, String> inferenceOutputs,
                                                     Map<String, StateLink> links, Map<String, String> bindings) {
        if (bindings.isEmpty())
            return new StatefulTraining.ValueStep(captured.graph(), publicOutputs, inferenceOutputs, Map.of());
        var graph = captured.graph();
        var root = graph.root();
        List<StructuredGraph.Port> outputs = root.outputs();
        var indices = new HashMap<String, Integer>();
        for (int i = 0; i < outputs.size(); i++) indices.put(outputs.get(i).name(), i);
        var updates = new LinkedHashMap<String, Integer>();
        for (var binding : bindings.entrySet()) {
            String target = binding.getKey(), output = binding.getValue();
            var link = links.get(target);
            require(link != null, "ONNX training initializer has no writable state: " + target);
            int index = indices.get(output);
            var type = outputs.get(index).type();
            require(type.accepts(link.type()),
                    "ONNX training output type or shape differs from initializer " + target + ": " + type + " vs " + link.type());
            // The mutable ABI is the initializer's exact logical type. In particular, two
            // complex shapes can share the same physical interleaved-vector descriptor.
            if (!type.equals(link.type())) {
                if (outputs == root.outputs()) outputs = new ArrayList<>(outputs);
                outputs.set(index, new StructuredGraph.Port(output, link.type()));
            }
            updates.put(link.name(), index);
        }
        if (outputs != root.outputs())
            graph = new StructuredGraph(new StructuredGraph.Block(root.inputs(), root.steps(), outputs,
                    root.description(), root.quantization()), graph.schema());
        return new StatefulTraining.ValueStep(graph, publicOutputs, inferenceOutputs, updates);
    }
}
