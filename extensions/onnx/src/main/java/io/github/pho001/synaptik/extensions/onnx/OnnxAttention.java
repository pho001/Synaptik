package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.AttentionOps;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.AppendCache;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.CachePolicy;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.GroupedAttentionOptions;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.KeyValue;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.MaskPadding;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.NoCache;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.ScoreStage;
import io.github.pho001.synaptik.tensor.ops.AttentionOps.ValidLengths;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxAttention {
    private OnnxAttention() {}

    static Plan decode(List<String> outputs, Map<String, AttributeProto> attrs, long opset) {
        require(opset >= 23, "Attention requires opset 23 or later");
        boolean externalCache = opset >= 24;
        boolean windows = opset >= 25;
        require(outputs.size() <= 4 && named(outputs, 0), "Attention requires a named Y and at most four outputs");
        require(windows || !attrs.containsKey("left_window_size") && !attrs.containsKey("right_window_size"),
                "Attention window attributes require opset 25");
        long causal = integer(attrs, "is_causal", 0);
        require(causal == 0 || causal == 1, "Attention is_causal must be 0 or 1");
        long mode = integer(attrs, "qk_matmul_output_mode", 0);
        require(mode >= 0 && mode <= 3, "Attention qk_matmul_output_mode must be between 0 and 3");
        var stage = switch ((int) mode) {
            case 0 -> ScoreStage.RAW;
            case 1 -> ScoreStage.CAPPED;
            case 2 -> ScoreStage.MASKED;
            case 3 -> ScoreStage.PROBABILITIES;
            default -> throw new AssertionError(mode);
        };

        boolean keyOutput = named(outputs, 1);
        boolean valueOutput = named(outputs, 2);
        require(!windows || keyOutput == valueOutput, "Attention present_key and present_value must be requested together");
        var precisionAttr = attrs.get("softmax_precision");
        var precision = precisionAttr == null ? null : OnnxTensor.of(Math.toIntExact(precisionAttr.getI()));
        require(precision == null || precision.encodedDataType == null, "Invalid Attention softmax_precision");
        var scale = Optional.ofNullable(attrs.get("scale")).map(value -> ScalarValue.float32(value.getF()));
        var softcap = attrs.get("softcap");
        var options = new GroupedAttentionOptions(scale, softcap == null ? 0 : softcap.getF(),
                precision == null ? Optional.empty() : Optional.of(precision.type), causal == 1,
                integer(attrs, "left_window_size", -1), integer(attrs, "right_window_size", -1),
                externalCache ? MaskPadding.PAD_WITH_NEGATIVE_INFINITY : MaskPadding.BROADCAST,
                named(outputs, 3) ? Optional.of(stage) : Optional.empty());
        return new Plan(externalCache ? 7 : 6, outputs.size(), keyOutput, valueOutput, integer(attrs, "q_num_heads", 0),
                integer(attrs, "kv_num_heads", 0), windows && (attrs.containsKey("q_num_heads") || attrs.containsKey("kv_num_heads")),
                options);
    }

    record Plan(int maxInputs, int slots, boolean keyOutput, boolean valueOutput, long qHeads, long kvHeads,
                boolean packedOnlyHeads, GroupedAttentionOptions options) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            require(inputs.size() >= 3 && inputs.size() <= maxInputs, "Unexpected Attention input count");
            var q = inputs.getFirst();
            var k = inputs.get(1);
            var v = inputs.get(2);
            require(q != null && k != null && v != null, "Attention requires Q, K and V");
            require(shape(q).isRanked(), "Attention requires ranked Q, K and V tensors");
            int rank = shape(q).rank();
            require(rank == 3 || rank == 4, "Attention requires rank-three or rank-four inputs");
            boolean packed = rank == 3;
            if (packed) {
                require(qHeads > 0 && kvHeads > 0, "Packed Attention requires positive q_num_heads and kv_num_heads");
                q = AttentionOps.splitHeads(q, qHeads);
                k = AttentionOps.splitHeads(k, kvHeads);
                v = AttentionOps.splitHeads(v, kvHeads);
            } else require(!packedOnlyHeads, "Attention-25 head attributes are only valid for packed inputs");

            var pastKey = optional(inputs, 4);
            var pastValue = optional(inputs, 5);
            var nonpad = optional(inputs, 6);
            require((pastKey == null) == (pastValue == null), "Attention past_key and past_value must be provided together");
            CachePolicy cache = NoCache.NONE;
            if (nonpad != null) {
                require(pastKey == null && !keyOutput && !valueOutput, "Attention nonpad_kv_seqlen cannot be used with internal cache tensors");
                cache = new ValidLengths(nonpad);
            } else if (pastKey != null || keyOutput || valueOutput) {
                cache = new AppendCache(pastKey == null ? Optional.empty() : Optional.of(new KeyValue(pastKey, pastValue)));
            }
            var result = AttentionOps.groupedAttention(q, k, v, optional(inputs, 3), cache, options, regions::dimensionsMatch);
            var results = new Tensor[slots];
            results[0] = packed ? AttentionOps.mergeHeads(result.output()) : result.output();
            if (keyOutput) results[1] = result.present().orElseThrow().key();
            if (valueOutput) results[2] = result.present().orElseThrow().value();
            if (options.scores().isPresent()) results[3] = result.scores().orElseThrow();
            return Arrays.asList(results);
        }
    }

    private static Shape shape(Tensor input) { return input.descriptor().shape(); }
    private static Tensor optional(List<Tensor> inputs, int index) { return index < inputs.size() ? inputs.get(index) : null; }
    private static boolean named(List<String> outputs, int index) { return index < outputs.size() && !outputs.get(index).isEmpty(); }
    private static long integer(Map<String, AttributeProto> attrs, String key, long defaultValue) {
        return attrs.containsKey(key) ? attrs.get(key).getI() : defaultValue;
    }
}
