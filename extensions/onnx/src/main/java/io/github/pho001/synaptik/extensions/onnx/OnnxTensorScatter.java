package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.ops.IndexOps;

import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.stringAttribute;

final class OnnxTensorScatter {
    private OnnxTensorScatter() {}

    record Plan(long axis, boolean circular) implements OnnxGradientRouting.NativePlan {
        Tensor apply(Tensor cache, Tensor update, Tensor starts) {
            var format = OnnxTensor.of(cache.descriptor());
            require(switch (format) {
                case INT2, UINT2, FLOAT6E2M3, FLOAT6E3M2 -> false;
                default -> true;
            }, "TensorScatter does not admit " + format);
            return IndexOps.updateCache(cache, update, Optional.ofNullable(starts), axis, circular);
        }

        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(apply(operands.getFirst(), operands.get(1), operands.size() == 3 ? operands.get(2) : null));
        }
    }

    static Plan decode(Map<String, AttributeProto> attributes, long opset) {
        require(opset >= 24, "TensorScatter requires opset 24");
        String mode = stringAttribute(attributes.get("mode"), "linear");
        require(mode.equals("linear") || mode.equals("circular"), "Unsupported TensorScatter mode: " + mode);
        return new Plan(integerAttribute(attributes.get("axis"), -2), mode.equals("circular"));
    }
}
