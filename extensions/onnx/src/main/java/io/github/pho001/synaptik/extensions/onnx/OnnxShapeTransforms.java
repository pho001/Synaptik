package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.image.Image;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.LinearOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.stringAttribute;

final class OnnxShapeTransforms {
    private OnnxShapeTransforms() {}

    static Plan decode(String kind, Map<String, AttributeProto> attributes, long opset) {
        if (kind.equals("EyeLike")) {
            var dtype = attributes.get("dtype");
            var output = dtype == null ? null : OnnxTensor.of(Math.toIntExact(integerAttribute(dtype, 0)));
            return new Eye(integerAttribute(attributes.get("k"), 0), output, opset);
        }
        var packing = switch (stringAttribute(attributes.get("mode"), "DCR")) {
            case "DCR" -> Image.ChannelPacking.BLOCK_FIRST;
            case "CRD" -> Image.ChannelPacking.CHANNEL_FIRST;
            default -> throw new IllegalArgumentException(kind + " mode must be DCR or CRD");
        };
        return new Rearrange(kind.equals("DepthToSpace"), integerAttribute(attributes.get("blocksize"), 0), packing, opset);
    }

    sealed interface Plan extends OnnxGradientRouting.NativePlan permits Rearrange, Eye {
        Tensor apply(Tensor input);

        @Override default List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(apply(operands.getFirst()));
        }
    }

    private record Rearrange(boolean toSpace, long size, Image.ChannelPacking packing, long opset) implements Plan {
        @Override public Tensor apply(Tensor input) {
            require(opset >= 13 || input.descriptor().dataType() != DataType.BFLOAT16,
                    (toSpace ? "DepthToSpace" : "SpaceToDepth") + " BFLOAT16 requires opset 13");
            return toSpace ? Image.depthToSpace(input, size, packing) : Image.spaceToDepth(input, size, packing);
        }
    }

    private record Eye(long diagonal, OnnxTensor dtype, long opset) implements Plan {
        @Override public Tensor apply(Tensor input) {
            require(opset >= 9, "EyeLike requires opset 9");
            var source = OnnxTensor.of(input.descriptor());
            var output = dtype == null ? source : dtype;
            require(eyeType(source, opset) && eyeType(output, opset), "EyeLike element type is unavailable in opset " + opset);
            return LinearOps.eyeLike(input, diagonal, output.descriptor(Shape.scalar()));
        }
    }

    private static boolean eyeType(OnnxTensor type, long opset) {
        if (type.encodedDataType != null) return type.encodedDataType.unsigned();
        if (type.narrowInteger != null) return type.narrowInteger.bitWidth() >= 8;
        return switch (type.type) {
            case FLOAT8_E4M3, FLOAT8_E5M2 -> false;
            case BFLOAT16 -> opset >= 22;
            default -> true;
        };
    }
}
