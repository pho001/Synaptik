package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.image.Image;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxRoiImage {
    private OnnxRoiImage() {}

    static Plan decode(String kind, Map<String, AttributeProto> attrs, long opset) {
        boolean align = kind.equals("RoiAlign");
        require(opset >= (align ? 10 : 1), kind + " is unavailable in opset " + opset);
        var scale = attrs.containsKey("spatial_scale") ? attrs.get("spatial_scale").getF() : 1f;
        if (!align) {
            var pooled = attrs.get("pooled_shape");
            require(pooled != null && pooled.getIntsCount() == 2, "MaxRoiPool requires a two-element pooled_shape");
            long height = pooled.getInts(0), width = pooled.getInts(1);
            require(height >= 0 && width >= 0, "MaxRoiPool pooled_shape must be nonnegative");
            return new Plan(false, height, width, scale, 0, false, true, opset);
        }
        var transform = attribute(attrs, "coordinate_transformation_mode", opset < 16 ? "output_half_pixel" : "half_pixel");
        require(transform.equals("half_pixel") || transform.equals("output_half_pixel"),
                "Unsupported RoiAlign coordinate_transformation_mode " + transform);
        var mode = attribute(attrs, "mode", "avg");
        require(mode.equals("avg") || mode.equals("max"), "Unsupported RoiAlign mode " + mode);
        long height = OnnxImport.integerAttribute(attrs.get("output_height"), 1);
        long width = OnnxImport.integerAttribute(attrs.get("output_width"), 1);
        long ratio = OnnxImport.integerAttribute(attrs.get("sampling_ratio"), 0);
        require(height >= 0 && width >= 0 && ratio >= 0,
                "RoiAlign output dimensions and sampling_ratio must be nonnegative");
        return new Plan(true, height, width, scale, ratio, transform.equals("half_pixel"), mode.equals("max"), opset);
    }

    record Plan(boolean align, long height, long width, float scale, long ratio, boolean shift, boolean maximum, long opset)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var image = operands.getFirst();
            var boxes = operands.get(1);
            var type = image.descriptor().dataType();
            require(type == DataType.FLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64
                            || type == DataType.BFLOAT16 && opset >= 22,
                    (align ? "RoiAlign" : "MaxRoiPool") + " with " + type + " is unsupported in opset " + opset);
            return List.of(align ? Image.roiAlign(image, boxes, operands.get(2), height, width, scale, ratio, shift, maximum)
                    : Image.maxRoiPool(image, boxes, height, width, scale));
        }
    }

    private static String attribute(Map<String, AttributeProto> attrs, String name, String fallback) {
        var value = attrs.get(name);
        return value == null ? fallback : value.getS().toStringUtf8();
    }
}
