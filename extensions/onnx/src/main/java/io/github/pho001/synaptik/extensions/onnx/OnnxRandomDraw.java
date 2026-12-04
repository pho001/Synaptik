package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.RandomResult;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxRandomDraw {
    private OnnxRandomDraw() {}

    static Plan decode(String kind, Map<String, AttributeProto> attributes, long opset) {
        boolean normal = kind.startsWith("RandomNormal"), shapedLike = kind.endsWith("Like");
        var dtype = attributes.get("dtype");
        Shape shape = null;
        if (!shapedLike) {
            var extents = attributes.get("shape");
            require(extents != null && extents.getIntsCount() <= 32, kind + " requires a shape of rank at most 32");
            shape = Shape.of(extents.getIntsList().stream().mapToLong(Long::longValue).toArray());
        }
        return new Plan(kind, normal, shape, dtype == null ? null : OnnxTensor.of(Math.toIntExact(dtype.getI())).type,
                real(attributes, normal ? "mean" : "low", 0), real(attributes, normal ? "scale" : "high", 1),
                Optional.ofNullable(attributes.get("seed")).map(AttributeProto::getF), opset);
    }

    record Plan(String kind, boolean normal, Shape shape, DataType explicitType, float first, float second,
                Optional<Float> seed, long opset) implements OnnxImport.SamplingPlan {
        @Override public RandomResult draw(List<Tensor> inputs, GraphRngState state) {
            boolean like = shape == null;
            require(like ? inputs.size() == 1 && inputs.getFirst() != null : inputs.isEmpty(),
                    kind + (like ? " needs a shape template" : " does not accept inputs"));
            var template = like ? inputs.getFirst() : null;
            var defaultType = template == null ? DataType.FLOAT32 : template.descriptor().dataType();
            var type = explicitType == null ? defaultType : explicitType;
            require(type.isFloating() && type.bitWidth() >= 16,
                    kind + " needs a floating output dtype (use dtype when the template is not floating)");
            require(opset >= 22 || type != DataType.BFLOAT16 && defaultType != DataType.BFLOAT16,
                    kind + " with BFLOAT16 requires opset 22");
            return RandomOps.draw(like ? template.descriptor().shape() : shape, type, normal, first, second, seed, template, state);
        }
    }

    private static float real(Map<String, AttributeProto> attributes, String name, float fallback) {
        var attr = attributes.get(name);
        return attr == null ? fallback : attr.getF();
    }
}
