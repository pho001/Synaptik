package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.AxisNormalizationOps;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.floatAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;

final class OnnxAxisNormalization {
    private OnnxAxisNormalization() {}

    static Plan decode(String kind, List<String> outputs, Map<String, AttributeProto> attrs, long opset) {
        boolean rms = kind.equals("RMSNormalization");
        int since = rms ? 23 : 17;
        require(opset >= since, kind + " requires opset " + since);
        require(rms ? outputs.size() == 1 && named(outputs, 0) : outputs.size() <= 3 && named(outputs, 0),
                kind + (rms ? " requires Y" : " requires Y with optional Mean and InvStdDev"));
        return new Plan(rms, outputs.size(), named(outputs, 1), named(outputs, 2),
                integerAttribute(attrs.get("axis"), -1), stashType(attrs), floatAttribute(attrs.get("epsilon"), 1e-5f));
    }

    record Plan(boolean rms, int slots, boolean mean, boolean invStdDev, long axis, DataType stash, float epsilon)
            implements OnnxGradientRouting.NativePlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            require((inputs.size() == 2 || !rms && inputs.size() == 3)
                            && inputs.getFirst() != null && inputs.get(1) != null,
                    rms ? "RMSNormalization requires X and Scale" : "LayerNormalization requires X and Scale with optional B");
            if (rms) return List.of(AxisNormalizationOps.rms(inputs.getFirst(), inputs.get(1), axis, stash, epsilon));
            var result = AxisNormalizationOps.layer(inputs.getFirst(), inputs.get(1),
                    inputs.size() == 3 ? inputs.get(2) : null, axis, stash, epsilon);
            var tensors = new Tensor[slots];
            tensors[0] = result.output();
            if (mean) tensors[1] = result.mean();
            if (invStdDev) tensors[2] = result.inverseStandardDeviation();
            return Arrays.asList(tensors);
        }
    }

    private static boolean named(List<String> outputs, int slot) {
        return outputs.size() > slot && !outputs.get(slot).isEmpty();
    }

    private static DataType stashType(Map<String, AttributeProto> attrs) {
        long value = integerAttribute(attrs.get("stash_type"), OnnxTensor.FLOAT32.number);
        require(value >= 0 && value <= Integer.MAX_VALUE, "Invalid normalization stash_type: " + value);
        return OnnxTensor.of((int) value).type;
    }
}
