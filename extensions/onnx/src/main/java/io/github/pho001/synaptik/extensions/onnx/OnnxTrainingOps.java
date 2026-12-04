package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.training.FunctionalOptimizers;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/** Decodes preview optimizer tuples and publishes their results in ONNX wire order. */
final class OnnxTrainingOps {
    private OnnxTrainingOps() {}

    static OnnxGradientRouting.NativePlan decode(NodeProto node, long opset) {
        require(opset == 1, "Unsupported ai.onnx.preview.training opset: " + opset);
        String kind = node.getOpType();
        var names = switch (kind) {
            case "Adagrad" -> Set.of("decay_factor", "epsilon", "norm_coefficient");
            case "Adam" -> Set.of("alpha", "beta", "epsilon", "norm_coefficient", "norm_coefficient_post");
            case "Momentum" -> Set.of("alpha", "beta", "mode", "norm_coefficient");
            default -> throw new IllegalArgumentException("Unsupported ai.onnx.preview.training operator: " + kind);
        };
        var attributes = attributes(node, names);
        if (kind.equals("Momentum")) require(attributes.keySet().equals(names), "Missing required Momentum attributes");
        int groups = kind.equals("Adam") ? 4 : 3;
        int operands = node.getInputCount();
        require(operands >= 2 + groups && (operands - 2) % groups == 0
                        && node.getInputList().stream().noneMatch(String::isEmpty),
                "Expected [R, T, parameters..., gradients..., accumulators...] for " + kind);
        int count = (operands - 2) / groups;
        int outputCount = count * (groups - 1);
        require(node.getOutputCount() == outputCount, "Incorrect output count for " + kind);
        if (kind.equals("Adam")) {
            var law = new FunctionalOptimizers.Adam(value(attributes, "alpha", 0.9f), value(attributes, "beta", 0.999f),
                    value(attributes, "epsilon", 1e-6f), value(attributes, "norm_coefficient", 0f),
                    value(attributes, "norm_coefficient_post", 0f));
            return (inputs, _) -> adam(inputs, count, law);
        }
        HistoryUpdate law;
        if (kind.equals("Adagrad")) {
            law = new FunctionalOptimizers.Adagrad(value(attributes, "decay_factor", 0f),
                    value(attributes, "epsilon", 1e-6f), value(attributes, "norm_coefficient", 0f))::apply;
        } else {
            law = new FunctionalOptimizers.Momentum(attributes.get("alpha").getF(), attributes.get("beta").getF(),
                    attributes.get("norm_coefficient").getF(), mode(attributes.get("mode")))::apply;
        }
        return (inputs, _) -> history(inputs, count, law);
    }

    private static List<Tensor> adam(List<Tensor> inputs, int count, FunctionalOptimizers.Adam law) {
        var tuples = new ArrayList<FunctionalOptimizers.AdamInput>(count);
        for (int i = 0; i < count; i++) {
            tuples.add(new FunctionalOptimizers.AdamInput(inputs.get(2 + i), inputs.get(2 + count + i),
                    inputs.get(2 + 2 * count + i), inputs.get(2 + 3 * count + i)));
        }
        var updates = law.apply(inputs.getFirst(), inputs.get(1), tuples);
        var result = new Tensor[3 * count];
        for (int i = 0; i < count; i++) {
            var update = updates.get(i);
            result[i] = update.parameter();
            result[count + i] = update.firstMoment();
            result[2 * count + i] = update.secondMoment();
        }
        return Arrays.asList(result);
    }

    @FunctionalInterface
    private interface HistoryUpdate {
        List<FunctionalOptimizers.Update> apply(Tensor rate, Tensor iteration, List<FunctionalOptimizers.Input> inputs);
    }

    private static List<Tensor> history(List<Tensor> inputs, int count, HistoryUpdate law) {
        var tuples = new ArrayList<FunctionalOptimizers.Input>(count);
        for (int i = 0; i < count; i++) {
            tuples.add(new FunctionalOptimizers.Input(inputs.get(2 + i), inputs.get(2 + count + i),
                    inputs.get(2 + 2 * count + i)));
        }
        var updates = law.apply(inputs.getFirst(), inputs.get(1), tuples);
        var result = new Tensor[2 * count];
        for (int i = 0; i < count; i++) {
            var update = updates.get(i);
            result[i] = update.parameter();
            result[count + i] = update.history();
        }
        return Arrays.asList(result);
    }

    private static FunctionalOptimizers.MomentumMode mode(AttributeProto attribute) {
        String mode = OnnxImport.stringAttribute(attribute, "standard");
        return switch (mode) {
            case "standard" -> FunctionalOptimizers.MomentumMode.STANDARD;
            case "nesterov" -> FunctionalOptimizers.MomentumMode.NESTEROV;
            default -> throw new IllegalArgumentException("Invalid Momentum mode: " + mode);
        };
    }

    private static float value(Map<String, AttributeProto> attributes, String name, float fallback) {
        var attr = attributes.get(name);
        return attr == null ? fallback : attr.getF();
    }

    private static Map<String, AttributeProto> attributes(NodeProto node, Set<String> supported) {
        var attributes = new HashMap<String, AttributeProto>();
        for (var attr : node.getAttributeList()) {
            String name = attr.getName();
            require(supported.contains(name) && attributes.putIfAbsent(name, attr) == null,
                    "Unknown or duplicate optimizer attribute: " + name);
            boolean mode = name.equals("mode");
            int payload = mode ? AttributeProto.S_FIELD_NUMBER : AttributeProto.F_FIELD_NUMBER;
            require((mode ? attr.getType() == AttributeType.STRING && attr.hasS() : attr.getType() == AttributeType.FLOAT && attr.hasF())
                            && attr.getUnknownFields().asMap().isEmpty() && attr.getAllFields().keySet().stream().allMatch(field ->
                            field.getNumber() == payload || field.getNumber() == AttributeProto.TYPE_FIELD_NUMBER
                                    || field.getNumber() == AttributeProto.NAME_FIELD_NUMBER || field.getNumber() == AttributeProto.DOC_STRING_FIELD_NUMBER),
                    "Invalid optimizer attribute: " + name);
        }
        return attributes;
    }
}
