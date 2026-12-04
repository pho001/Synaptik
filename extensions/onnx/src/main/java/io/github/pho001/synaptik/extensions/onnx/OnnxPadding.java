package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.floatAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.stringAttribute;

final class OnnxPadding {
    private OnnxPadding() {}

    static Plan plan(NodeProto node, Map<String, AttributeProto> attrs,
                     Map<String, OnnxTensor.Literal> literals, long opset) {
        var mode = switch (stringAttribute(attrs.get("mode"), "constant")) {
            case "constant" -> IndexOperation.PadMode.CONSTANT;
            case "edge" -> IndexOperation.PadMode.EDGE;
            case "reflect" -> IndexOperation.PadMode.REFLECT;
            case "wrap" -> {
                require(opset >= 19, "Pad wrap mode requires opset 19");
                yield IndexOperation.PadMode.WRAP;
            }
            default -> throw new IllegalArgumentException("Unknown Pad mode: " + attrs.get("mode").getS().toStringUtf8());
        };
        if (opset < 11) {
            String name = opset == 1 ? "paddings" : "pads";
            return new Plan(opset, mode, OnnxShapeOps.integers(attrs.get(name), name),
                    mode == IndexOperation.PadMode.CONSTANT ? floatAttribute(attrs.get("value"), 0) : 0,
                    false, false);
        }
        boolean hasAxes = node.getInputCount() > 3 && !node.getInput(3).isEmpty();
        return new Plan(opset, mode, null, 0,
                node.getInputCount() > 1 && literals.containsKey(node.getInput(1))
                        && (!hasAxes || literals.containsKey(node.getInput(3))),
                hasAxes);
    }

    static Tensor read(Plan plan, NodeProto node, Tensor data, Tensor pads, Tensor value, Tensor axes,
                       Map<String, OnnxTensor.Literal> literals, OnnxImport.Regions regions) {
        long[] knownPads = null;
        long[] knownAxes = null;
        if (plan.attributePads() == null) {
            int rank = data.descriptor().shape().rank();
            if (pads != null && literals.containsKey(node.getInput(1)))
                knownPads = OnnxShapeOps.vector(node, literals, 1, 2 * rank, false);
            if (axes != null && literals.containsKey(node.getInput(3)))
                knownAxes = OnnxShapeOps.vector(node, literals, 3, rank, true);
        }
        return plan.apply(data, pads, value, axes, knownPads, knownAxes, regions);
    }

    record Plan(long opset, IndexOperation.PadMode mode, long[] attributePads, float attributeValue,
                boolean foldedParameters, boolean hasAxes) implements OnnxGradientRouting.NativePlan {
        boolean foldedParameter(int index) {
            return foldedParameters && (index == 1 || index == 3 && hasAxes);
        }

        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var data = operands.getFirst();
            var pads = optional(operands, 1);
            var value = optional(operands, 2);
            var axes = optional(operands, 3);
            // Named literals are still operands. Fold only facts proven about the replacement tensors.
            var knownPads = foldedParameters && pads != null ? regions.shapeValues().constants(pads) : null;
            var knownAxes = knownPads != null && axes != null ? regions.shapeValues().constants(axes) : null;
            return List.of(apply(data, pads, value, axes, knownPads, knownAxes, regions));
        }

        private Tensor apply(Tensor data, Tensor pads, Tensor value, Tensor axes,
                             long[] knownPads, long[] knownAxes, OnnxImport.Regions regions) {
            var type = data.descriptor().dataType();
            var narrow = data.descriptor().narrowInteger().orElse(null);
            if (narrow != null) {
                int since = narrow.bitWidth() == 2 ? 25 : narrow.bitWidth() == 4 ? 21 : 11;
                require(opset >= since, "Pad with " + narrow + " requires opset " + since);
            }
            var encoded = OnnxNumericFormats.format(data);
            if (encoded != null)
                require(!OnnxNumericFormats.packedSix(encoded) && opset >= Math.max(11, OnnxNumericFormats.castOpset(encoded)),
                        "Unsupported Pad dtype in opset " + opset);
            boolean supported = switch (type) {
                case FLOAT16, FLOAT32, FLOAT64 -> true;
                case INT32, INT64 -> opset >= 11;
                case BOOL, BFLOAT16 -> opset >= 13;
                default -> false;
            };
            require(supported, "Pad does not admit " + type + " in opset " + opset);
            boolean legacy = attributePads != null;
            require(axes == null || opset >= 18, "Pad axes require opset 18");
            if (value != null) {
                // The standard Attention function encodes its scalar fill as a one-element constant.
                if (value.descriptor().shape().equals(Shape.of(1))) value = value.squeeze(0);
                require(!legacy && value.descriptor().hasSameElementType(data.descriptor())
                                && value.descriptor().shape().rank() == 0,
                        "Pad constant_value must be a scalar of the data tensor type");
            }
            boolean constant = mode == IndexOperation.PadMode.CONSTANT;
            if (constant && value == null) {
                value = Tensor.scalar(legacy ? OnnxSpatial.floatingScalar(type, attributeValue) : ScalarValue.zero(type));
                if (narrow != null) value = OnnxImport.narrow(value, narrow);
                if (encoded != null) value = OnnxNumericFormats.encode(value, encoded);
            }

            int rank = data.descriptor().shape().rank();
            if (legacy) return fixed(constant ? List.of(data, value) : List.of(data), mode, rank, attributePads, null);

            require(pads != null, "Pad requires pads");
            long width = vectorLength(pads, false, "pads", 2 * rank);
            long count = axes == null ? rank : vectorLength(axes, true, "axes", rank);
            require(width < 0 || (width & 1) == 0 && (count < 0 || width == 2 * count),
                    "Pad requires twice as many pad widths as axes");
            if (knownPads != null && (axes == null || knownAxes != null))
                return fixed(constant ? List.of(data, value) : List.of(data), mode, rank, knownPads, knownAxes);

            if (axes != null && axes.descriptor().dataType() != DataType.INT64) axes = axes.cast(DataType.INT64);
            var operands = axes == null
                    ? (constant ? List.of(data, value, pads) : List.of(data, pads))
                    : (constant ? List.of(data, value, pads, axes) : List.of(data, pads, axes));
            return new TensorProducer(new Operation.PadFromSizes(regions.runtimeShape(rank), mode, axes != null), operands).output(0);
        }
    }

    private static Tensor optional(List<Tensor> operands, int index) {
        return index < operands.size() ? operands.get(index) : null;
    }

    private static long vectorLength(Tensor vector, boolean allowInt32, String name, int maximum) {
        var descriptor = vector.descriptor();
        require(!descriptor.hasLogicalFormat() && descriptor.shape().rank() == 1 && (descriptor.dataType() == DataType.INT64
                        || allowInt32 && descriptor.dataType() == DataType.INT32),
                "Pad " + name + " must be a " + (allowInt32 ? "INT32 or INT64" : "INT64") + " vector");
        long length = descriptor.shape().dimension(0).staticSize().orElse(-1);
        require(length <= maximum, "Pad " + name + " length exceeds " + maximum);
        return length;
    }

    private static Tensor fixed(List<Tensor> inputs, IndexOperation.PadMode mode, int rank, long[] pads, long[] axes) {
        int count = axes == null ? rank : axes.length;
        require(pads.length == 2 * count, "Pad requires twice as many pad widths as axes");
        var before = new long[rank];
        var after = new long[rank];
        var seen = axes == null ? null : new boolean[rank];
        for (int i = 0; i < count; i++) {
            int axis = i;
            if (axes != null) {
                long raw = axes[i];
                require(raw >= -rank && raw < rank, "Pad axis out of range: " + raw);
                axis = (int) (raw < 0 ? raw + rank : raw);
                require(!seen[axis], "Pad repeats axis " + axis);
                seen[axis] = true;
            }
            before[axis] = pads[i];
            after[axis] = pads[i + count];
        }
        var operation = new IndexOperation.BoundaryPad(Arrays.stream(before).boxed().toList(),
                Arrays.stream(after).boxed().toList(), mode);
        return new TensorProducer(operation, inputs).output(0);
    }
}
