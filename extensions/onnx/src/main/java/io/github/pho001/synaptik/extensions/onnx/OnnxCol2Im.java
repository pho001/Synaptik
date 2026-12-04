package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.image.Image;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;

import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

/**
 * Translates the Col2Im schema into a native column fold.
 * IR4 lists STRING, but the schema does not define string overlap addition and the reference evaluator cannot sum strings.
 */
final class OnnxCol2Im {
    private OnnxCol2Im() {}

    static Plan decode(Map<String, AttributeProto> attrs, long opset, int declaredRank) {
        require(opset >= 18, "Col2Im requires three inputs in opset 18+");
        return new Plan(geometry(attrs.get("pads")), geometry(attrs.get("strides")), geometry(attrs.get("dilations")), declaredRank);
    }

    record Plan(long[] padding, long[] strides, long[] dilations, int declaredRank)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            require(inputs.size() == 3 && inputs.get(0) != null && inputs.get(1) != null && inputs.get(2) != null,
                    "Col2Im requires three inputs in opset 18+");
            var input = inputs.getFirst();
            var image = inputs.get(1);
            var block = inputs.get(2);
            int spatial = vectorLength(image);
            int blockRank = vectorLength(block);
            if (spatial < 0) spatial = blockRank >= 0 ? blockRank : declaredRank - 2;
            require(spatial >= 2 && spatial <= 30 && (blockRank < 0 || spatial == blockRank),
                    "Col2Im requires matching spatial shape vectors of known length at least two");
            // Col2Im-18 uses all_tensor_types_ir4(), not the later packed integer and floating types.
            var narrow = input.descriptor().narrowInteger().orElse(null);
            require(narrow == null || narrow.bitWidth() >= 8, "Col2Im does not admit sub-byte integer formats");
            var encoded = OnnxNumericFormats.format(input);
            require(encoded == null || encoded.unsigned(), "Col2Im does not admit low floating formats");
            var result = Image.foldColumns(input, image, block, geometry(padding, spatial * 2, 0),
                    geometry(strides, spatial, 1), geometry(dilations, spatial, 1));
            regions.runtimeExtents().addAll(result.descriptor().shape().dimensions());
            return List.of(result);
        }
    }

    private static int vectorLength(Tensor vector) {
        var descriptor = vector.descriptor();
        require(descriptor.dataType() == DataType.INT64 && !descriptor.hasLogicalFormat()
                        && descriptor.shape().isRanked() && descriptor.shape().rank() == 1,
                "Col2Im shape inputs must be INT64 vectors");
        return Math.toIntExact(descriptor.shape().dimension(0).staticSize().orElse(-1));
    }

    private static long[] geometry(AttributeProto attribute) {
        return attribute == null ? null : attribute.getIntsList().stream().mapToLong(Long::longValue).toArray();
    }

    private static long[] geometry(long[] declared, int length, long fallback) {
        if (declared != null) {
            require(declared.length == length, "Col2Im geometry attribute length differs from spatial rank");
            return declared;
        }
        var result = new long[length];
        if (fallback != 0) Arrays.fill(result, fallback);
        return result;
    }
}
