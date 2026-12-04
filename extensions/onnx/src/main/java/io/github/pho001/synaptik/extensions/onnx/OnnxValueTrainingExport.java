package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** Emits the normalized combined update graphs as ONNX algorithms with lexical inference captures. */
final class OnnxValueTrainingExport {
    private final ModelArtifact artifact;
    private final int opset;
    private final Set<String> reserved;
    private boolean ml;
    private boolean synaptikOps;
    private int serial;
    OnnxValueTrainingExport(ModelArtifact artifact, int opset, Set<String> reserved) {
        this.artifact = artifact;
        this.opset = opset;
        this.reserved = reserved;
    }

    record Bound(String slot, ValueType type, StructuredGraph.Port port, int position) {}

    static List<Bound> bindings(StructuredGraph.Block block) {
        var literals = new HashMap<String, StructuredGraph.ValueConstant>();
        var bound = new ArrayList<Bound>();
        for (var step : block.steps()) {
            if (step instanceof StructuredGraph.ValueConstant literal) literals.put(literal.output().name(), literal);
            else if (step instanceof StructuredGraph.StoredInput stored)
                bound.add(new Bound(stored.stateName(), stored.storageType(), stored.output(), stored.position()));
            else if (step instanceof StructuredGraph.Builtin read && OnnxStructuredExport.bound(read)) {
                var literal = literals.get(read.inputs().getFirst());
                var type = literal.output().type();
                if (type instanceof ValueType.Tensor || type instanceof ValueType.Complex)
                    bound.add(new Bound(literal.stateNames().getFirst(), type, read.outputs().getFirst(),
                            read.kind() == StructuredGraph.Kind.DEFAULT_INPUT ? read.axis() : -1));
            }
        }
        return bound;
    }

    private static StructuredGraph.Block rebind(StructuredGraph.Block root, Map<String, String> aliases) {
        if (aliases.isEmpty()) return root;
        var steps = new ArrayList<StructuredGraph.Step>(root.steps().size() + aliases.size());
        var names = new HashSet<String>();
        for (var port : root.inputs()) names.add(port.name());
        for (var step : root.steps()) for (var port : step.outputs()) names.add(port.name());
        for (var step : root.steps()) {
            var original = step.outputs().size() == 1 ? step.outputs().getFirst() : null;
            var alias = original == null ? null : aliases.get(original.name());
            if (alias == null) {
                steps.add(step);
                continue;
            }
            require(names.add(alias), "ONNX training state alias collides with phase value " + alias);
            var replacement = new StructuredGraph.Port(alias, original.type());
            switch (step) {
                case StructuredGraph.StoredInput stored ->
                    steps.add(new StructuredGraph.StoredInput(replacement, stored.stateName(), stored.storageType(), stored.position()));
                case StructuredGraph.Builtin read ->
                    steps.add(new StructuredGraph.Builtin(read.kind(), read.inputs(), List.of(replacement), read.axis(), read.flag()));
                default -> throw new AssertionError("Expected a bound structured input");
            }
            steps.add(new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(alias), List.of(original), 0, false));
        }
        return new StructuredGraph.Block(root.inputs(), steps, root.outputs(), root.description(), root.quantization());
    }

    OnnxStructuredExport.Emission body(StatefulTraining.ValueStep phase, String name,
                                     Set<String> inheritedState, Map<String, String> aliases) {
        var block = rebind(phase.graph().root(), aliases);
        var outputs = new ArrayList<>(phase.outputs());
        while (outputs.size() < block.outputs().size()) outputs.add(fresh());
        var emission = OnnxStructuredExport.emitRoot(artifact, name, block, opset, reserved,
                phase.inputs(), outputs, inheritedState, Set.of());
        ml |= emission.ml();
        synaptikOps |= emission.synaptikOps();
        return emission;
    }

    boolean ml() { return ml; }
    boolean synaptikOps() { return synaptikOps; }

    private String fresh() {
        String name;
        do name = "synaptik_training_result_" + serial++; while (!reserved.add(name));
        return name;
    }

}
