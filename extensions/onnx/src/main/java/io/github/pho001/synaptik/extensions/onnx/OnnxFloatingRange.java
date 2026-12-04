package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RangeOps;
import java.util.List;
import java.util.function.Function;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxFloatingRange {
    private OnnxFloatingRange() {}

    static Tensor apply(List<Tensor> operands, long stash, long opset,
                        Function<Tensor, ScalarValue> scalar) {
        var type = operands.getFirst().descriptor().dataType();
        var work = DataType.FLOAT64;
        if (type != work && type != DataType.FLOAT32) {
            require(opset >= 27 && (type == DataType.FLOAT16 || type == DataType.BFLOAT16),
                    "Range with " + type + " is unsupported in opset " + opset);
            require(stash == 1 || stash == 11, "Range stash_type must be FLOAT or DOUBLE");
            if (stash == 1) work = DataType.FLOAT32;
        }
        var start = literal(operands.get(0), scalar);
        var limit = literal(operands.get(1), scalar);
        var step = literal(operands.get(2), scalar);
        return RangeOps.range(start, limit, step, work);
    }

    private static Tensor literal(Tensor input, Function<Tensor, ScalarValue> scalar) {
        var value = scalar.apply(input);
        return value == null ? input : Tensor.scalar(value);
    }
}
