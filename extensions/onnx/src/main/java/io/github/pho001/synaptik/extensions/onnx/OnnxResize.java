package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.graph.specialization.ShapeValues;
import io.github.pho001.synaptik.image.Resize;
import io.github.pho001.synaptik.image.ResizeGeometry;
import io.github.pho001.synaptik.image.ResizeOptions;
import io.github.pho001.synaptik.image.ResizeOptions.Aspect;
import io.github.pho001.synaptik.image.ResizeOptions.Coordinates;
import io.github.pho001.synaptik.image.ResizeOptions.Interpolation;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.ResizeOps;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.floatAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.stringAttribute;

final class OnnxResize {
    private OnnxResize() {}

    static Plan decode(String kind, Map<String, AttributeProto> attrs, long opset) {
        boolean upsample = kind.equals("Upsample");
        boolean modern = !upsample && opset >= 11;
        require(upsample ? opset >= 1 && opset < 10 : opset >= 10,
                upsample ? "Upsample is deprecated since opset 10" : "Resize requires opset 10 or later");
        var axesAttribute = attrs.get("axes");
        return new Plan(upsample, modern, opset, options(attrs, upsample, modern, opset),
                axesAttribute == null ? null : axes(axesAttribute), upsample && opset < 9 ? legacyScales(attrs, opset) : null);
    }

    record Plan(boolean upsample, boolean modern, long opset, ResizeOptions options, int[] configuredAxes,
                float[] legacyScales) implements OnnxGradientRouting.NativePlan {
        int scaleIndex() { return modern ? 2 : 1; }

        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            int expectedInputs = legacyScales != null ? 1 : 2;
            require(modern ? operands.size() <= 4 : operands.size() == expectedInputs, "Invalid resampling input arity");
            require(!modern || opset >= 13 || at(operands, 1) != null && at(operands, 2) != null,
                    "Resize in opset 11/12 requires roi and scales inputs (possibly empty tensors)");
            var input = operands.getFirst();
            var shape = input.descriptor().shape();
            var type = input.descriptor().dataType();
            require(type != DataType.FLOAT8_E4M3 && type != DataType.FLOAT8_E5M2, "Resize and Upsample do not accept float8 tensors");
            require(type != DataType.BFLOAT16 || opset >= 13, "BFLOAT16 Resize requires opset 13 or later");
            var axes = configuredAxes == null ? ResizeGeometry.allAxes(shape) : configuredAxes;
            int count = axes.length;

            var roi = modern ? at(operands, 1) : null;
            int scaleIndex = scaleIndex();
            var scaleValues = at(operands, scaleIndex);
            var sizeValues = modern ? at(operands, 3) : null;
            if (scaleValues != null) {
                require(scaleValues.descriptor().dataType() == DataType.FLOAT32, "Resize scales requires FLOAT32");
                checkVector(scaleValues, count, modern, "scales");
                if (modern && count != 0 && emptyVector(scaleValues)) scaleValues = null;
            }
            if (sizeValues != null) {
                require(sizeValues.descriptor().dataType() == DataType.INT64, "Resize sizes requires INT64");
                checkVector(sizeValues, count, opset >= 13, "sizes");
                if (opset >= 13 && count != 0 && emptyVector(sizeValues)) sizeValues = null;
            }
            if (legacyScales != null) require(legacyScales.length == shape.rank(), opset < 7
                    ? "Upsample-1 requires rank-four NCHW data and height_scale and width_scale attributes"
                    : "Upsample-7 requires one scale per input axis");
            var constantScales = legacyScales != null ? legacyScales
                    : scaleValues == null ? null : literalScales(regions.inputLiteral(scaleIndex), count);
            require((constantScales != null || scaleValues != null) != (sizeValues != null),
                    "Resize requires exactly one of scales and sizes");
            Resize.Target target;
            if (constantScales != null) {
                if (upsample) for (float scale : constantScales)
                    require(scale >= 1, "Upsample scales must be at least 1");
                target = Resize.scales(constantScales);
            } else if (sizeValues != null) {
                target = requestedSizes(sizeValues, regions.inputLiteral(3), count, regions.shapeValues());
            } else {
                target = upsample ? Resize.upscales(scaleValues) : Resize.scales(scaleValues);
            }
            var plan = Resize.plan(input, target, Optional.ofNullable(roi), options, axes);
            plan.runtimeExtents().forEach(regions::trackExtent);
            return List.of(plan.output());
        }
    }

    static ResizeOptions options(Map<String, AttributeProto> attrs, boolean upsample, boolean modern, long opset) {
        String mode = stringAttribute(attrs.get("mode"), "nearest");
        var interpolation = switch (mode) {
            case "nearest" -> Interpolation.NEAREST;
            case "linear" -> {
                require(!upsample || opset >= 7, "Upsample-1 calls linear interpolation bilinear");
                yield Interpolation.LINEAR;
            }
            case "bilinear" -> {
                require(upsample && opset < 7, "bilinear is only valid for Upsample-1; use linear");
                yield Interpolation.LINEAR;
            }
            case "cubic" -> {
                require(modern, "cubic interpolation requires Resize-11 or later");
                yield Interpolation.CUBIC;
            }
            default -> throw new IllegalArgumentException("Unknown resampling mode " + mode);
        };
        var aspect = switch (stringAttribute(attrs.get("keep_aspect_ratio_policy"), "stretch")) {
            case "stretch" -> Aspect.STRETCH;
            case "not_larger" -> Aspect.NOT_LARGER;
            case "not_smaller" -> Aspect.NOT_SMALLER;
            default -> throw new IllegalArgumentException("Unknown Resize keep_aspect_ratio_policy");
        };
        return new ResizeOptions(interpolation, coordinateMode(attrs, modern, opset), nearestMode(attrs, modern), aspect,
                flag(attrs, "antialias"), flag(attrs, "exclude_outside"), floatAttribute(attrs.get("cubic_coeff_a"), -0.75f),
                floatAttribute(attrs.get("extrapolation_value"), 0));
    }

    private static Coordinates coordinateMode(Map<String, AttributeProto> attrs, boolean modern, long opset) {
        if (!modern) return Coordinates.ASYMMETRIC;
        return switch (stringAttribute(attrs.get("coordinate_transformation_mode"), "half_pixel")) {
            case "asymmetric" -> Coordinates.ASYMMETRIC;
            case "half_pixel" -> Coordinates.HALF_PIXEL;
            case "half_pixel_symmetric" -> {
                require(opset >= 19, "half_pixel_symmetric requires Resize-19 or later");
                yield Coordinates.HALF_PIXEL_SYMMETRIC;
            }
            case "pytorch_half_pixel" -> Coordinates.PYTORCH_HALF_PIXEL;
            case "align_corners" -> Coordinates.ALIGN_CORNERS;
            case "tf_half_pixel_for_nn" -> {
                require(opset < 13, "tf_half_pixel_for_nn was removed in Resize-13");
                yield Coordinates.TF_HALF_PIXEL;
            }
            case "tf_crop_and_resize" -> Coordinates.TF_CROP;
            default -> throw new IllegalArgumentException("Unknown Resize coordinate_transformation_mode");
        };
    }

    private static ResizeOps.Nearest nearestMode(Map<String, AttributeProto> attrs, boolean modern) {
        if (!modern) return ResizeOps.Nearest.FLOOR;
        return switch (stringAttribute(attrs.get("nearest_mode"), "round_prefer_floor")) {
            case "floor" -> ResizeOps.Nearest.FLOOR;
            case "ceil" -> ResizeOps.Nearest.CEIL;
            case "round_prefer_floor" -> ResizeOps.Nearest.ROUND_PREFER_FLOOR;
            case "round_prefer_ceil" -> ResizeOps.Nearest.ROUND_PREFER_CEIL;
            default -> throw new IllegalArgumentException("Unknown Resize nearest_mode");
        };
    }

    static int[] axes(AttributeProto attribute) {
        var axes = new int[attribute.getIntsCount()];
        for (int i = 0; i < axes.length; i++) axes[i] = Math.toIntExact(attribute.getInts(i));
        return axes;
    }

    private static float[] legacyScales(Map<String, AttributeProto> attrs, long opset) {
        if (opset < 7) {
            require(attrs.containsKey("height_scale") && attrs.containsKey("width_scale"),
                    "Upsample-1 requires rank-four NCHW data and height_scale and width_scale attributes");
            return new float[]{1, 1, floatAttribute(attrs.get("height_scale"), 0), floatAttribute(attrs.get("width_scale"), 0)};
        }
        var attr = attrs.get("scales");
        require(attr != null, "Upsample-7 requires one scale per input axis");
        var scales = new float[attr.getFloatsCount()];
        for (int i = 0; i < scales.length; i++) scales[i] = attr.getFloats(i);
        return scales;
    }

    private static void checkVector(Tensor vector, int length, boolean emptyAllowed, String name) {
        var shape = vector.descriptor().shape();
        require(shape.rank() == 1, "Resampling " + name + " must be a vector");
        long actual = shape.dimension(0).staticSize().orElse(length);
        require(actual == length || emptyAllowed && actual == 0, "Invalid resampling " + name + " length");
    }

    private static boolean emptyVector(Tensor value) {
        return value.descriptor().shape().dimension(0).staticSize().orElse(-1) == 0;
    }

    private static Resize.Target requestedSizes(Tensor values, OnnxTensor.Literal literal, int count,
                                                ShapeValues shapes) {
        if (literal == null) {
            var known = shapes.dimensions(values);
            return known == null ? Resize.sizes(values) : Resize.descriptorSizes(values, known);
        }
        var data = literalData(OnnxTensor.INT64, literal, count);
        var sizes = new long[count];
        for (int i = 0; i < count; i++) sizes[i] = data.getLong();
        return Resize.sizes(sizes);
    }

    private static float[] literalScales(OnnxTensor.Literal literal, int count) {
        if (literal == null) return null;
        var data = literalData(OnnxTensor.FLOAT32, literal, count);
        var scales = new float[count];
        for (int i = 0; i < count; i++) scales[i] = data.getFloat();
        return scales;
    }

    private static ByteBuffer literalData(OnnxTensor type, OnnxTensor.Literal literal, int count) {
        return ByteBuffer.wrap(literal.data(type.width * count)).order(ByteOrder.nativeOrder());
    }

    private static boolean flag(Map<String, AttributeProto> attrs, String name) {
        long value = integerAttribute(attrs.get(name), 0);
        require(value == 0 || value == 1, "Resize " + name + " must be 0 or 1");
        return value == 1;
    }

    private static Tensor at(List<Tensor> values, int i) { return i < values.size() ? values.get(i) : null; }
}
