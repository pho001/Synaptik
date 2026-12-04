package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.tensor.ops.TransformerOps;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.LinearAttentionOptions;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.LinearUpdate;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.PositionIndexing;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.RotaryOptions;
import io.github.pho001.synaptik.tensor.ops.TransformerOps.RotaryPairing;
import io.github.pho001.synaptik.tensor.Tensor;
import java.util.List;
import java.util.Map;
import java.util.OptionalDouble;
import java.util.OptionalLong;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxTransformer {
    private OnnxTransformer() {}

    @FunctionalInterface
    interface Plan extends OnnxGradientRouting.NativePlan {}

    static Plan decode(NodeProto node, Map<String, AttributeProto> attrs, long opset) {
        var kind = node.getOpType();
        int since = switch (kind) {
            case "RotaryEmbedding" -> 23;
            case "SwiGLU" -> 28;
            case "LinearAttention" -> 27;
            default -> throw new IllegalArgumentException("Unsupported transformer operator: " + kind);
        };
        require(opset >= since, kind + " requires opset " + since + " or later");
        int outputs = kind.equals("LinearAttention") ? 2 : 1;
        require(node.getOutputCount() == outputs && node.getOutputList().stream().noneMatch(String::isEmpty),
                kind + " requires " + outputs + " named outputs");
        int required = kind.equals("SwiGLU") ? 2 : 3;
        int maximum = switch (kind) {
            case "RotaryEmbedding" -> 4;
            case "LinearAttention" -> 6;
            default -> required;
        };
        require(node.getInputCount() >= required && node.getInputCount() <= maximum
                        && node.getInputList().subList(0, required).stream().noneMatch(String::isEmpty),
                kind + " input count or omission is invalid");
        return switch (kind) {
            case "RotaryEmbedding" -> rotary(attrs);
            case "SwiGLU" -> {
                float alpha = floating(attrs, "alpha", 1);
                yield (inputs, regions) -> List.of(TransformerOps.swiGlu(inputs.getFirst(), inputs.getLast(), alpha,
                        regions::dimensionsMatch));
            }
            default -> linear(attrs);
        };
    }

    private static Plan rotary(Map<String, AttributeProto> attrs) {
        long heads = integer(attrs, "num_heads", 0);
        var packedHeads = heads > 0 ? OptionalLong.of(heads) : OptionalLong.empty();
        long width = integer(attrs, "rotary_embedding_dim", 0);
        var pairing = integer(attrs, "interleaved", 0) != 0 ? RotaryPairing.INTERLEAVED : RotaryPairing.SPLIT_HALVES;
        var rotaryWidth = width == 0 ? OptionalLong.empty() : OptionalLong.of(width);
        return (inputs, regions) -> {
            var x = inputs.getFirst();
            var shape = x.descriptor().shape();
            boolean packed = shape.isRanked() && shape.rank() == 3;
            require(!packed || packedHeads.isPresent(), "RotaryEmbedding rank-3 X requires positive num_heads");
            var options = new RotaryOptions(packed ? packedHeads : OptionalLong.empty(),
                    rotaryWidth, pairing, PositionIndexing.WRAP_NEGATIVE);
            return List.of(TransformerOps.rotaryEmbedding(x, inputs.get(1), inputs.get(2), optional(inputs, 3),
                    options, regions::dimensionsMatch));
        };
    }

    private static Plan linear(Map<String, AttributeProto> attrs) {
        var raw = OnnxImport.stringAttribute(attrs.get("update_rule"), "gated_delta");
        var update = switch (raw) {
            case "linear" -> LinearUpdate.LINEAR;
            case "gated" -> LinearUpdate.GATED;
            case "delta" -> LinearUpdate.DELTA;
            case "gated_delta" -> LinearUpdate.GATED_DELTA;
            default -> throw new IllegalArgumentException("Invalid LinearAttention update_rule: " + raw);
        };
        // chunk_size is a tuning hint, not part of the recurrence.
        float scale = floating(attrs, "scale", 0);
        var options = new LinearAttentionOptions(integer(attrs, "q_num_heads", 0), integer(attrs, "kv_num_heads", 0),
                update, scale == 0 ? OptionalDouble.empty() : OptionalDouble.of(scale));
        return (inputs, regions) -> {
            var result = TransformerOps.linearAttention(inputs.get(0), inputs.get(1), inputs.get(2), optional(inputs, 3),
                    optional(inputs, 4), optional(inputs, 5), options, regions::dimensionsMatch);
            return List.of(result.output(), result.nextState());
        };
    }

    private static Tensor optional(List<Tensor> inputs, int index) {
        return inputs.size() > index ? inputs.get(index) : null;
    }

    private static long integer(Map<String, AttributeProto> attrs, String name, long fallback) {
        var attr = attrs.get(name);
        return attr == null ? fallback : attr.getI();
    }

    private static float floating(Map<String, AttributeProto> attrs, String name, float fallback) {
        var attr = attrs.get(name);
        return attr == null ? fallback : attr.getF();
    }
}
