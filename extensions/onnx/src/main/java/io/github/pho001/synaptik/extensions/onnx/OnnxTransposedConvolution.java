package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution.Axis;
import io.github.pho001.synaptik.tensor.ops.TransposedConvolutionOps;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.ToLongFunction;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxTransposedConvolution {
    private OnnxTransposedConvolution() {}

    static Plan decode(Map<String, AttributeProto> attrs, long opset) {
        var padding = switch (OnnxImport.stringAttribute(attrs.get("auto_pad"), "NOTSET")) {
            case "NOTSET" -> PoolPadding.EXPLICIT;
            case "VALID" -> PoolPadding.VALID;
            case "SAME_UPPER" -> PoolPadding.SAME_UPPER;
            case "SAME_LOWER" -> PoolPadding.SAME_LOWER;
            default -> throw new IllegalArgumentException("Invalid ConvTranspose auto_pad");
        };
        boolean explicitShape = attrs.containsKey("output_shape");
        require(explicitShape || padding == PoolPadding.EXPLICIT || !attrs.containsKey("pads"),
                "ConvTranspose pads and auto_pad are mutually exclusive");
        var strides = vector(attrs, "strides");
        var dilations = vector(attrs, "dilations");
        var kernels = vector(attrs, "kernel_shape");
        var adjustment = vector(attrs, "output_padding");
        var sizes = vector(attrs, "output_shape");
        var pads = vector(attrs, "pads");
        if (explicitShape && opset < 11) {
            // Revision 1's explicit output_shape formula assigns the odd crop to the opposite side.
            padding = padding == PoolPadding.SAME_UPPER ? PoolPadding.SAME_LOWER : PoolPadding.SAME_UPPER;
        }
        return new Plan(strides, dilations, kernels, adjustment, sizes, pads, padding,
                OnnxImport.integerAttribute(attrs.get("group"), 1), opset);
    }

    record Plan(long[] strides, long[] dilations, long[] kernels, long[] adjustment, long[] sizes, long[] pads,
                PoolPadding padding, long group, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            return List.of(apply(operands.getFirst(), operands.get(1), operands.size() > 2 ? operands.get(2) : null));
        }

        Tensor apply(Tensor input, Tensor weights, Tensor bias) {
            var type = input.descriptor().dataType();
            require(switch (type) {
                case FLOAT16, FLOAT32, FLOAT64 -> true;
                case BFLOAT16 -> opset >= 22;
                default -> false;
            }, "ConvTranspose with " + type + " is unsupported in opset " + opset);
            require(weights.descriptor().dataType() == type && (bias == null || bias.descriptor().dataType() == type),
                    "ConvTranspose operands must have the same dtype");
            int dimensions = input.descriptor().shape().rank() - 2;
            require(dimensions >= 1 && weights.descriptor().shape().rank() == dimensions + 2,
                    "ConvTranspose requires matching input and weight ranks with at least one spatial axis");
            checkLength(strides, dimensions, "strides");
            checkLength(dilations, dimensions, "dilations");
            checkLength(kernels, dimensions, "kernel_shape");
            checkLength(adjustment, dimensions, "output_padding");
            checkLength(sizes, dimensions, "output_shape");
            checkLength(pads, 2 * dimensions, "pads");
            var axes = new ArrayList<Axis>(dimensions);
            for (int i = 0; i < dimensions; i++) {
                require(kernels == null || kernels[i] > 0, "ConvTranspose kernel_shape must be positive");
                require(sizes == null || sizes[i] >= 0, "ConvTranspose output_shape must be nonnegative");
                axes.add(new Axis(at(strides, i, 1), at(dilations, i, 1), sizes != null ? 0 : at(pads, i, 0),
                        sizes != null ? 0 : at(pads, i + dimensions, 0), at(adjustment, i, 0), at(sizes, i, -1), at(kernels, i, 0)));
            }
            var operation = new TransposedConvolution(axes, padding, group, bias != null);
            return bias == null ? TransposedConvolutionOps.convTranspose(input, weights, operation)
                    : TransposedConvolutionOps.convTranspose(input, weights, bias, operation);
        }
    }

    static void write(NodeProto.Builder node, TransposedConvolution operation) {
        var axes = operation.axes();
        node.addAttribute(AttributeProto.newBuilder().setName("group").setType(AttributeType.INT).setI(operation.groups()));
        writeVector(node, "strides", axes, Axis::stride);
        writeVector(node, "dilations", axes, Axis::dilation);
        if (axes.getFirst().kernel() != 0) writeVector(node, "kernel_shape", axes, Axis::kernel);
        if (axes.stream().anyMatch(axis -> axis.outputPadding() != 0))
            writeVector(node, "output_padding", axes, Axis::outputPadding);
        boolean explicitShape = axes.getFirst().outputSize() >= 0;
        if (explicitShape) writeVector(node, "output_shape", axes, Axis::outputSize);
        if (operation.padding() != PoolPadding.EXPLICIT) {
            node.addAttribute(AttributeProto.newBuilder().setName("auto_pad").setType(AttributeType.STRING)
                    .setS(ByteString.copyFromUtf8(operation.padding().name())));
        } else if (!explicitShape && axes.stream().anyMatch(axis -> axis.before() != 0 || axis.after() != 0)) {
            var pads = AttributeProto.newBuilder().setName("pads").setType(AttributeType.INTS);
            for (var axis : axes) pads.addInts(axis.before());
            for (var axis : axes) pads.addInts(axis.after());
            node.addAttribute(pads);
        }
    }

    private static long[] vector(Map<String, AttributeProto> attrs, String name) {
        var attribute = attrs.get(name);
        if (attribute == null) return null;
        require(attribute.getType() == AttributeType.INTS, "Invalid ConvTranspose " + name);
        var values = new long[attribute.getIntsCount()];
        for (int i = 0; i < values.length; i++) values[i] = attribute.getInts(i);
        return values;
    }

    private static void checkLength(long[] values, int length, String name) {
        require(values == null || values.length == length, "Invalid ConvTranspose " + name);
    }

    private static long at(long[] values, int index, long fallback) { return values == null ? fallback : values[index]; }

    private static void writeVector(NodeProto.Builder node, String name, List<Axis> axes, ToLongFunction<Axis> value) {
        var attribute = AttributeProto.newBuilder().setName(name).setType(AttributeType.INTS);
        for (var axis : axes) attribute.addInts(value.applyAsLong(axis));
        node.addAttribute(attribute);
    }
}
