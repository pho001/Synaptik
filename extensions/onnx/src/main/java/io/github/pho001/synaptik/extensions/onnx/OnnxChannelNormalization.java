package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.ChannelNormalizationOps;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.floatAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;

final class OnnxChannelNormalization {
    private OnnxChannelNormalization() {}

    static OnnxGradientRouting.NativePlan decode(String op, List<String> outputs, Map<String, AttributeProto> attrs, long opset) {
        require(outputs.size() == 1 && !outputs.getFirst().isEmpty(), op + " requires one named output");
        float epsilon = floatAttribute(attrs.get("epsilon"), 1e-5f);
        if (op.equals("InstanceNormalization")) return new InstancePlan(opset, epsilon);
        require(opset >= 18, "GroupNormalization requires opset 18 or later");
        long groups = integerAttribute(attrs.get("num_groups"), 0);
        require(groups > 0, "GroupNormalization requires a positive num_groups attribute");
        if (opset < 21) {
            require(!attrs.containsKey("stash_type"), "GroupNormalization stash_type requires opset 21");
            return new GroupPlan(groups, epsilon, null);
        }
        long stash = integerAttribute(attrs.get("stash_type"), OnnxTensor.FLOAT32.number);
        require(stash == OnnxTensor.FLOAT32.number || stash == OnnxTensor.FLOAT64.number
                        || stash == OnnxTensor.FLOAT16.number || stash == OnnxTensor.BFLOAT16.number,
                "GroupNormalization stash_type must be FLOAT, DOUBLE, FLOAT16, or BFLOAT16");
        return new GroupPlan(groups, epsilon, OnnxTensor.of((int) stash).type);
    }

    record InstancePlan(long opset, float epsilon) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            checkInputs(inputs, "InstanceNormalization");
            var x = inputs.getFirst();
            require(opset >= 6 || x.descriptor().shape().rank() == 4,
                    "InstanceNormalization before opset 6 requires rank-four NCHW input");
            require(opset >= 22 || x.descriptor().dataType() != DataType.BFLOAT16,
                    "InstanceNormalization requires opset 22 for BFLOAT16");
            return List.of(ChannelNormalizationOps.instanceNorm(x, inputs.get(1), inputs.get(2), epsilon));
        }
    }

    record GroupPlan(long groups, float epsilon, DataType stash) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            checkInputs(inputs, "GroupNormalization");
            var x = inputs.getFirst();
            var scale = inputs.get(1);
            var bias = inputs.get(2);
            return List.of(stash == null ? ChannelNormalizationOps.groupNormPerGroup(x, scale, bias, groups, epsilon)
                    : ChannelNormalizationOps.groupNormRawMoments(x, scale, bias, groups, epsilon, stash));
        }
    }

    private static void checkInputs(List<Tensor> inputs, String op) {
        require(inputs.size() == 3 && inputs.getFirst() != null && inputs.get(1) != null && inputs.get(2) != null,
                op + " requires data, scale, and bias");
    }
}
