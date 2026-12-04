package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueImageOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueTypes;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;

import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** ONNX Resize for host-only STRING and complex tensors. */
final class OnnxNativeResize {
    private static final int ROI = 1, SCALES = 2, SIZES = 4;

    private OnnxNativeResize() {}

    static boolean possible(NodeProto node) {
        return (node.getDomain().isEmpty() || node.getDomain().equals("ai.onnx")) && node.getOpType().equals("Resize");
    }

    static boolean matches(NodeProto node, long opset, List<ValueType> inputs) {
        return possible(node) && !inputs.isEmpty()
                && (inputs.getFirst() instanceof ValueType.Text || inputs.getFirst() instanceof ValueType.Complex);
    }

    static ValueOperation read(NodeProto node, long opset, List<ValueType> inputs, Map<String, ValueType> annotations) {
        require(matches(node, opset, inputs) && opset >= 10, "Native Resize requires STRING or complex data and opset 10 or later");
        boolean legacy = opset == 10;
        require(legacy ? inputs.size() == 2 && present(inputs, 1) : inputs.size() >= 2 && inputs.size() <= 4,
                "Invalid Resize input arity");
        require(legacy || opset >= 13 || present(inputs, 1) && present(inputs, 2),
                "Resize-11/12 requires roi and scales inputs (possibly empty tensors)");
        require(node.getOutputCount() == 1 && !node.getOutput(0).isEmpty(), "Resize requires one named output");

        var schema = new HashMap<String, AttributeType>();
        schema.put("mode", AttributeType.STRING);
        if (!legacy) schema.putAll(Map.of("coordinate_transformation_mode", AttributeType.STRING,
                "nearest_mode", AttributeType.STRING, "cubic_coeff_a", AttributeType.FLOAT,
                "extrapolation_value", AttributeType.FLOAT, "exclude_outside", AttributeType.INT));
        if (opset >= 18) schema.putAll(Map.of("axes", AttributeType.INTS, "antialias", AttributeType.INT,
                "keep_aspect_ratio_policy", AttributeType.STRING));
        var attrs = OnnxMl.attributes("Resize", node, schema);
        var data = new Port(node.getInput(0), inputs.getFirst());
        var roi = legacy ? Optional.<Port>empty() : optionalInput(node, inputs, 1);
        var scales = optionalInput(node, inputs, legacy ? 1 : 2);
        var sizes = legacy ? Optional.<Port>empty() : optionalInput(node, inputs, 3);
        var axesAttribute = attrs.get("axes");
        var axes = axesAttribute == null ? Optional.<List<Integer>>empty()
                : Optional.of(axesAttribute.getIntsList().stream().map(Math::toIntExact).toList());
        var name = node.getOutput(0);
        var resize = ValueImageOps.resize(data, roi, scales, sizes, axes,
                OnnxResize.options(attrs, false, !legacy, opset), name);
        if (opset < 13 && sizes.isPresent()) {
            var source = ValueTypes.shape(data.type());
            var control = ValueTypes.shape(sizes.get().type());
            require(!source.isRanked() || source.rank() == 0 || !control.isRanked() || control.dimension(0).staticSize().orElse(-1) != 0,
                    "Invalid Resize sizes length before opset 13");
        }
        var inferred = resize.outputs().getFirst();
        var declared = annotations.get(name);
        require(declared == null || inferred.type().accepts(declared), "Resize output annotation differs from inferred type: " + name);
        return declared == null || !ValueTypes.shape(declared).isRanked() ? resize
                : new ValueOperation(resize.kind(), resize.inputs(), List.of(new Port(name, declared)), resize.integers(), resize.text());
    }

    static int minimumOpset(ValueOperation step) {
        var coordinate = step.text().get(1);
        if (coordinate.equals("half_pixel_symmetric")) return 19;
        return step.integers().get(1) != 0 || step.integers().get(5) != 0 || !step.text().get(3).equals("stretch") ? 18 : 13;
    }

    static boolean requiresLegacyDecomposition(ValueOperation operation) {
        return operation.text().get(1).equals("tf_half_pixel_for_nn");
    }

    static NodeProto.Builder write(ValueOperation step, List<String> inputs, List<String> outputs) {
        var node = NodeProto.newBuilder().setOpType("Resize").addInput(inputs.getFirst()).addAllOutput(outputs);
        var integers = step.integers();
        long mask = integers.getFirst();
        int compact = 1;
        for (int bit = ROI; bit <= SIZES && bit <= mask; bit <<= 1)
            node.addInput((mask & bit) != 0 ? inputs.get(compact++) : "");
        var text = step.text();
        node.addAttribute(string("mode", text.getFirst())).addAttribute(string("coordinate_transformation_mode", text.get(1)))
                .addAttribute(string("nearest_mode", text.get(2)));
        if (!text.get(3).equals("stretch")) node.addAttribute(string("keep_aspect_ratio_policy", text.get(3)));
        if (integers.get(1) != 0) node.addAttribute(OnnxExport.integer("antialias", 1));
        if (integers.get(2) != 0) node.addAttribute(OnnxExport.integer("exclude_outside", 1));
        if (integers.get(5) != 0) node.addAttribute(AttributeProto.newBuilder().setName("axes").setType(AttributeType.INTS)
                .addAllInts(integers.subList(6, integers.size())));
        node.addAttribute(real("cubic_coeff_a", integers.get(3))).addAttribute(real("extrapolation_value", integers.get(4)));
        return node;
    }

    private static boolean present(List<ValueType> inputs, int i) { return i < inputs.size() && inputs.get(i) != null; }

    private static Optional<Port> optionalInput(NodeProto node, List<ValueType> inputs, int i) {
        return present(inputs, i) ? Optional.of(new Port(node.getInput(i), inputs.get(i))) : Optional.empty();
    }

    private static AttributeProto.Builder string(String name, String value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.STRING).setS(ByteString.copyFromUtf8(value));
    }

    private static AttributeProto.Builder real(String name, long bits) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.FLOAT).setF(Float.intBitsToFloat((int) bits));
    }
}
