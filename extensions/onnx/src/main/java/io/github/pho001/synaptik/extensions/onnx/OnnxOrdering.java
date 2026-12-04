package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ArgExtremaTiePolicy;
import io.github.pho001.synaptik.tensor.ops.ActivationOps;
import io.github.pho001.synaptik.tensor.ops.ReductionOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxReduction.flag;

final class OnnxOrdering {
    private OnnxOrdering() {}

    static AxisExtremePlan axisExtreme(String kind, Map<String, AttributeProto> attrs, long opset) {
        long raw = integerAttribute(attrs.get("axis"), 0);
        require(raw >= 0 || opset >= 11, "Negative " + kind + " axes require opset 11");
        boolean keep = flag(attrs, "keepdims", 1);
        var tie = flag(attrs, "select_last_index", 0) ? ArgExtremaTiePolicy.LAST_INDEX : ArgExtremaTiePolicy.FIRST_INDEX;
        return new AxisExtremePlan(kind.equals("ArgMax"), Math.toIntExact(raw), keep, tie, opset);
    }

    record AxisExtremePlan(boolean maximum, int axis, boolean keep, ArgExtremaTiePolicy tie, long opset)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var input = operands.getFirst();
            var kind = maximum ? "ArgMax" : "ArgMin";
            var encoded = OnnxNumericFormats.format(input);
            if (encoded != null) {
                require(encoded.unsigned(), kind + " does not admit low floating formats");
                input = OnnxNumericFormats.orderedKey(input);
            } else if (input.descriptor().narrowInteger().isPresent()) {
                require(input.descriptor().narrowInteger().orElseThrow().bitWidth() >= 8,
                        kind + " does not admit packed integers");
                input = input.cast(DataType.INT32);
            }
            var type = input.descriptor().dataType();
            require(!type.isBoolean() && (type != DataType.BFLOAT16 || opset >= 13),
                    kind + " does not admit " + type + " in opset " + opset);
            int normalized = input.descriptor().shape().normalizeAxis(axis);
            var keys = ReductionOps.orderedKey(input, true, maximum);
            return List.of(maximum ? keys.argMax(normalized, keep, tie) : keys.argMin(normalized, keep, tie));
        }
    }

    static HardmaxPlan hardmax(Map<String, AttributeProto> attrs, long opset) {
        long raw = integerAttribute(attrs.get("axis"), opset < 13 ? 1 : -1);
        require(raw >= 0 || opset >= 11, "Negative Hardmax axes require opset 11");
        return new HardmaxPlan(Math.toIntExact(raw), opset);
    }

    record HardmaxPlan(int axis, long opset) implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            var input = operands.getFirst();
            var type = input.descriptor().dataType();
            require(type.isFloating() && (type != DataType.BFLOAT16 || opset >= 13),
                    "Hardmax does not admit " + type + " in opset " + opset);
            var original = input.descriptor().shape();
            int normalized = original.normalizeAxis(axis);
            if (opset < 13 && normalized < original.rank() - 1) {
                input = OnnxShapeOps.flatten(input, normalized, opset);
                normalized = 1;
            }
            var result = ActivationOps.hardmax(input, normalized);
            return List.of(result.descriptor().shape().equals(original) ? result : result.reshape(original));
        }
    }

    static Tensor cumulative(String kind, Tensor input, Tensor axis, ScalarValue known,
                             boolean exclusive, boolean reverse, long opset) {
        var type = input.descriptor().dataType();
        boolean product = kind.equals("CumProd");
        require(!type.isBoolean() && (product || opset >= 14 || type != DataType.FLOAT16 && type != DataType.BFLOAT16),
                kind + " does not admit " + type + " in opset " + opset);
        require(axis.descriptor().dataType().isIntegral() && axis.descriptor().shape().rank() == 0,
                kind + " axis must be an INT32 or INT64 scalar");
        if (known != null) {
            int selected = Math.toIntExact(CastValueConversions.convert(known, DataType.INT64).int64Value());
            return product ? input.cumProd(selected, exclusive, reverse) : input.cumSum(selected, exclusive, reverse);
        }
        return RuntimeShapeOps.cumulative(input, axis.cast(DataType.INT64), product, exclusive, reverse);
    }
}
