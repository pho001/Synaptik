package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.DeformableConvolutionOps;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxDeformableConvolution {
    private OnnxDeformableConvolution() {}

    static Plan decode(Map<String, AttributeProto> attributes, long opset) {
        require(opset >= 19, "DeformConv requires opset 19 or later");
        for (var name : attributes.keySet()) {
            switch (name) {
                case "kernel_shape", "strides", "dilations", "pads", "group", "offset_group" -> { }
                default -> throw new IllegalArgumentException("Unsupported DeformConv attribute " + name);
            }
        }
        return new Plan(OnnxSpatial.decodedVector(attributes, "kernel_shape"), OnnxSpatial.decodedVector(attributes, "strides"),
                OnnxSpatial.decodedVector(attributes, "dilations"), OnnxSpatial.decodedVector(attributes, "pads"),
                OnnxImport.integerAttribute(attributes.get("group"), 1),
                OnnxImport.integerAttribute(attributes.get("offset_group"), 1), opset);
    }

    record Plan(long[] kernel, long[] strides, long[] dilations, long[] pads, long groups, long offsetGroups, long opset)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var data = operands.getFirst();
            var type = data.descriptor().dataType();
            require(type == DataType.FLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64
                            || type == DataType.BFLOAT16 && opset >= 22,
                    "DeformConv with " + type + " is unsupported in opset " + opset);
            int rank = data.descriptor().shape().rank() - 2;
            require(rank > 0, "DeformConv requires at least one spatial axis");
            return List.of(DeformableConvolutionOps.deformConv(data, operands.get(1), operands.get(2),
                    operands.size() > 3 ? operands.get(3) : null, operands.size() > 4 ? operands.get(4) : null, kernel,
                    defaultVector(strides, rank, 1), defaultVector(dilations, rank, 1), defaultVector(pads, 2 * rank, 0),
                    groups, offsetGroups));
        }
    }

    private static long[] defaultVector(long[] vector, int size, long fallback) {
        if (vector != null) return vector;
        var defaults = new long[size];
        if (fallback != 0) Arrays.fill(defaults, fallback);
        return defaults;
    }
}
