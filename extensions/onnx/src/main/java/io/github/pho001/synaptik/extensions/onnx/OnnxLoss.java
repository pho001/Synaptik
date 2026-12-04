package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.ops.ClassificationLossOps;

import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.OptionalLong;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.stringAttribute;

/** ONNX schema adapter for sparse classification losses. */
final class OnnxLoss {
    private OnnxLoss() {}

    static Plan decode(String kind, List<String> outputs, Map<String, AttributeProto> attrs, long opset) {
        boolean crossEntropy = kind.equals("SoftmaxCrossEntropyLoss");
        require(opset >= 12, kind + " requires opset 12+");
        require(!outputs.isEmpty() && !outputs.getFirst().isEmpty() && outputs.size() <= (crossEntropy ? 2 : 1),
                "Invalid output arity of " + kind);
        String reductionName = stringAttribute(attrs.get("reduction"), "mean");
        var reduction = switch (reductionName) {
            case "none" -> LossReduction.NONE;
            case "sum" -> LossReduction.SUM;
            case "mean" -> LossReduction.MEAN;
            default -> throw new IllegalArgumentException("Unknown classification loss reduction: " + reductionName);
        };
        var ignoreIndex = attrs.containsKey("ignore_index")
                ? OptionalLong.of(integerAttribute(attrs.get("ignore_index"), 0)) : OptionalLong.empty();
        return new Plan(kind, crossEntropy, opset, reduction, ignoreIndex, outputs.size(),
                outputs.size() == 2 && !outputs.get(1).isEmpty());
    }

    record Plan(String kind, boolean crossEntropy, long opset, LossReduction reduction, OptionalLong ignoreIndex,
                int slots, boolean logProbabilities) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            require(inputs.size() >= 2 && inputs.size() <= 3 && inputs.getFirst() != null && inputs.get(1) != null,
                    kind + " requires two inputs and an optional weight");
            var scores = inputs.getFirst();
            var targets = inputs.get(1);
            var type = scores.descriptor().dataType();
            require(type == DataType.FLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64
                            || type == DataType.BFLOAT16 && opset >= (crossEntropy ? 13 : 22),
                    "Unsupported " + kind + " input dtype in opset " + opset + ": " + type);
            var indexType = targets.descriptor().dataType();
            require(!targets.descriptor().hasLogicalFormat() && (indexType == DataType.INT32 || indexType == DataType.INT64),
                    "Classification targets must be INT32 or INT64");
            var weight = inputs.size() == 3 ? inputs.get(2) : null;
            if (!crossEntropy)
                return List.of(ClassificationLossOps.negativeLogLikelihood(scores, targets, 1, weight, reduction, ignoreIndex));
            var result = ClassificationLossOps.softmaxCrossEntropy(scores, targets, 1, weight, reduction, ignoreIndex);
            return slots == 1 ? List.of(result.loss())
                    : Arrays.asList(result.loss(), logProbabilities ? result.logProbabilities() : null);
        }
    }
}
