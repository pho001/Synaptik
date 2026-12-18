package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.internal.CapturedPrecision;
import io.github.pho001.synaptik.artifact.internal.PackagedSource;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Optional;
import java.util.OptionalInt;

/** A view over stored tensor publications, independent of NN reconstruction. */
final class CapturedProjection {
    private static final String OUTPUT = "output/";

    private CapturedProjection() {}

    static void requireDestinations(ModelStructure draft) {
        int count = draft.layer().outputs().size();
        for (var key : draft.attributes().keySet()) {
            if (!key.startsWith(OUTPUT)) continue;
            try {
                int slot = Integer.parseInt(key, OUTPUT.length(), key.length(), 10);
                if (slot >= 0 && slot < count && key.equals(OUTPUT + slot)) continue;
            } catch (NumberFormatException invalid) {
                // All malformed or out-of-range keys use the same destination diagnostic below.
            }
            throw new IllegalArgumentException("Invalid captured output destination " + key + " for " + count + " output slots.");
        }
    }

    static ModelStructure definition(StatefulGraph inference, Optional<PrecisionPolicy> declaredPrecision) {
        var graph = inference.graph().graph();
        var bound = new HashSet<Integer>();
        inference.bindings().forEach(binding -> bound.add(binding.inputIndex()));
        var inputs = new ArrayList<TensorDescriptor>();
        for (int i = 0; i < graph.inputs().size(); i++)
            if (!bound.contains(i)) inputs.add(graph.value(graph.inputs().get(i)).descriptor());
        var outputs = inference.graph().forwardOutputs().subList(0, inference.forwardOutputCount()).stream()
                .map(id -> graph.value(id).descriptor()).toList();
        var attributes = new LinkedHashMap<String, String>();
        var precision = declaredPrecision.orElseGet(() -> defaultPrecision(graph));
        attributes.put("precision", precision.name());
        for (int i = 0; i < outputs.size(); i++) attributes.put(OUTPUT + i, "captured:" + i);
        var state = inference.schema().entries().stream().map(StateEntry::name).toList();
        return new ModelStructure(new LayerInfo("captured", "Captured", inputs, outputs, state), List.of(), attributes);
    }

    static ModelArtifact project(ModelArtifact source, ModelStructure draft, Optional<PrecisionPolicy> declaredPrecision) {
        var inference = source.program().inference();
        var graph = inference.graph().graph();
        var projected = new ArrayList<ValueId>();
        for (int i = 0; i < draft.layer().outputs().size(); i++) {
            String ref = draft.attributes().getOrDefault(OUTPUT + i, "");
            ValueId value;
            if (ref.startsWith("captured:")) {
                int index = Integer.parseInt(ref.substring("captured:".length()));
                if (index < 0 || index >= inference.forwardOutputCount())
                    throw new IllegalArgumentException("Unknown captured output " + index);
                value = inference.graph().forwardOutputs().get(index);
            } else if (ref.startsWith("value:")) {
                value = new ValueId(Integer.parseInt(ref.substring("value:".length())));
                graph.value(value);
            } else throw new IllegalArgumentException("Connect captured output " + i);
            projected.add(value);
        }
        int publicCount = projected.size();
        var original = inference.graph().forwardOutputs();
        if (projected.equals(original.subList(0, inference.forwardOutputCount()))) return source.inferenceOnly();
        projected.addAll(original.subList(inference.forwardOutputCount(), original.size()));
        int offset = publicCount - inference.forwardOutputCount();
        var bindings = offset == 0 ? inference.bindings() : inference.bindings().stream().map(binding ->
                binding.updateIndex().isPresent() ? new StateBinding(binding.inputIndex(),
                        OptionalInt.of(binding.updateIndex().getAsInt() + offset)) : binding).toList();
        var copied = new Graph(graph.values(), graph.nodes(), graph.inputs(), projected.stream().distinct().toList());
        var captured = new CapturedGraph(copied, projected, List.of());
        var forward = new StatefulGraph(captured, inference.schema(), bindings, publicCount);
        var originalProgram = source.program();
        var program = new ModelProgram(forward, Optional.empty(), originalProgram.dimensions(),
                Optional.empty(), originalProgram.portNames().map(names -> projectNames(names, publicCount)),
                PackagedSource.without(originalProgram.metadata()));
        CapturedPrecision.retain(program, declaredPrecision);
        return new ModelArtifact(program, source.state().project(inference.schema()));
    }

    private static PrecisionPolicy defaultPrecision(Graph graph) {
        return graph.values().stream().anyMatch(value -> value.descriptor().dataType() == DataType.FLOAT64)
                ? PrecisionPolicy.FLOAT64 : PrecisionPolicy.FLOAT32;
    }

    private static ModelProgram.PortNames projectNames(ModelProgram.PortNames existing, int count) {
        var old = existing.outputs();
        if (count == old.size()) return existing;
        if (count < old.size()) return new ModelProgram.PortNames(existing.inputs(), old.subList(0, count));
        // Reconnecting a captured result keeps the destination slot's name. Appended slots get unused ABI names.
        var outputs = new ArrayList<>(old);
        var used = new HashSet<>(old);
        for (int suffix = old.size(); outputs.size() < count; suffix++) {
            var name = "output_" + suffix;
            if (used.add(name)) outputs.add(name);
        }
        return new ModelProgram.PortNames(existing.inputs(), outputs);
    }
}
