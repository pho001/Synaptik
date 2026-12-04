package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps;
import io.github.pho001.synaptik.tensor.ops.ConvolutionOps.CausalActivation;

import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxCausalConvolution {
    private OnnxCausalConvolution() {}

    static Plan decode(List<String> outputs, Map<String, AttributeProto> attrs, long opset) {
        require(opset >= 27 && outputs.size() == 2 && outputs.stream().noneMatch(String::isEmpty),
                "CausalConvWithState requires data, weights and two named outputs in opset 27+");
        var raw = OnnxImport.stringAttribute(attrs.get("activation"), "none");
        var activation = switch (raw) {
            case "none" -> CausalActivation.IDENTITY;
            case "silu", "swish" -> CausalActivation.SILU;
            default -> throw new IllegalArgumentException("Unknown CausalConvWithState activation " + raw);
        };
        return new Plan(activation);
    }

    record Plan(CausalActivation activation) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            require(inputs.size() >= 2 && inputs.size() <= 4 && inputs.getFirst() != null && inputs.get(1) != null,
                    "CausalConvWithState requires data, weights, optional bias and optional past state");
            var result = ConvolutionOps.causalConv1d(inputs.getFirst(), inputs.get(1), inputs.size() >= 3 ? inputs.get(2) : null,
                    inputs.size() >= 4 ? inputs.get(3) : null, activation, regions::dimensionsMatch);
            return List.of(result.output(), result.nextState());
        }
    }
}
