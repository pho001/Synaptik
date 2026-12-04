package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.ShapeSelectionOps;

import java.util.List;
import java.util.OptionalInt;
import java.util.OptionalLong;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxDynamicOps {
    private OnnxDynamicOps() {}

    record NonZero(long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            require(opset >= 9, "NonZero requires opset 9 or later");
            var input = operands.getFirst();
            var format = OnnxNumericFormats.format(input);
            if (format != null) {
                require(format.unsigned(), "NonZero does not admit low floating formats");
                input = OnnxNumericFormats.decode(input, DataType.INT64);
            }
            if (input.descriptor().narrowInteger().isPresent()) {
                require(input.descriptor().narrowInteger().orElseThrow().bitWidth() >= 8, "NonZero does not admit packed integers");
                input = input.cast(DataType.INT32);
            }
            require(input.descriptor().dataType() != DataType.BFLOAT16 || opset >= 13,
                    "NonZero with BFLOAT16 requires opset 13");
            var result = ShapeSelectionOps.nonZero(input);
            regions.trackExtent(result.descriptor().shape().dimension(1));
            return List.of(result);
        }
    }

    record Compress(OptionalLong rawAxis, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var data = operands.getFirst();
            require(opset >= 9, "Compress requires opset 9 or later");
            require(data.descriptor().dataType() != DataType.BFLOAT16 || opset >= 28,
                    "Compress with BFLOAT16 requires opset 28");
            var axis = OptionalInt.empty();
            if (rawAxis.isPresent()) {
                long value = rawAxis.getAsLong();
                int rank = data.descriptor().shape().rank();
                require(value >= (opset >= 11 ? -rank : 0) && value < rank, "Invalid Compress axis: " + value);
                axis = OptionalInt.of((int) value);
            }
            var result = ShapeSelectionOps.compress(data, operands.getLast(), axis);
            var shape = result.descriptor().shape();
            regions.trackExtent(shape.dimension(axis.isEmpty() ? 0 : shape.normalizeAxis(axis.getAsInt())));
            return List.of(result);
        }
    }
}
