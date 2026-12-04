package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueOrderOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueTypes;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalLong;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** ONNX Unique for dense string and complex values. */
final class OnnxNativeUnique {
    private OnnxNativeUnique() {}

    static boolean possible(NodeProto node) {
        return node.getOpType().equals("Unique") && (node.getDomain().isEmpty() || node.getDomain().equals("ai.onnx"));
    }

    static boolean matches(NodeProto node, long opset, List<ValueType> inputs) {
        return possible(node) && !inputs.isEmpty()
                && (inputs.getFirst() instanceof ValueType.Text || inputs.getFirst() instanceof ValueType.Complex);
    }

    static ValueOperation read(NodeProto node, long opset, List<ValueType> inputs, Map<String, ValueType> annotations) {
        require(opset >= 11, "Unique requires opset 11");
        require(matches(node, opset, inputs) && inputs.size() == 1 && node.getInputCount() == 1 && !node.getInput(0).isEmpty(),
                "Native Unique requires one string or complex input");
        require(node.getOutputCount() >= 1 && node.getOutputCount() <= 4 && !node.getOutput(0).isEmpty(),
                "Unique needs Y and up to three optional outputs");
        var attrs = new OnnxComplexOps.Attributes(node);
        long sorted = attrs.integer("sorted", 1L);
        require(sorted == 0 || sorted == 1, "Unique sorted must be 0 or 1");
        var axis = node.getAttributeList().stream().anyMatch(attr -> attr.getName().equals("axis"))
                ? OptionalLong.of(attrs.integer("axis", null)) : OptionalLong.empty();
        attrs.done();

        var input = new Port(node.getInput(0), inputs.getFirst());
        var unique = ValueOrderOps.unique(input, axis, sorted == 1, node.getOutput(0),
                output(node, 1), output(node, 2), output(node, 3));
        List<Port> ports = null;
        for (int i = 0; i < unique.outputs().size(); i++) {
            var inferred = unique.outputs().get(i);
            var declared = annotations.get(inferred.name());
            if (declared == null) continue;
            require(inferred.type().accepts(declared), "Unique output annotation differs from inferred type for " + inferred.name());
            if (!ValueTypes.shape(declared).isRanked()) continue;
            if (ports == null) ports = new ArrayList<>(unique.outputs());
            ports.set(i, new Port(inferred.name(), declared));
        }
        return ports == null ? unique : new ValueOperation(unique.kind(), unique.inputs(), ports, unique.integers(), unique.text());
    }

    static NodeProto.Builder write(ValueOperation step, List<String> inputs, List<String> outputs) {
        var node = NodeProto.newBuilder().setOpType("Unique").addAllInput(inputs);
        var parameters = step.integers();
        int mask = Math.toIntExact(parameters.getFirst());
        for (int slot = 0, named = 0; mask != 0; slot++) {
            var bit = 1 << slot;
            boolean present = (mask & bit) != 0;
            node.addOutput(present ? outputs.get(named++) : "");
            mask &= ~bit;
        }
        if (parameters.get(1) == 0) node.addAttribute(OnnxExport.integer("sorted", 0));
        if (parameters.size() == 3) node.addAttribute(OnnxExport.integer("axis", parameters.get(2)));
        return node;
    }

    private static Optional<String> output(NodeProto node, int i) {
        return i < node.getOutputCount() && !node.getOutput(i).isEmpty() ? Optional.of(node.getOutput(i)) : Optional.empty();
    }
}
