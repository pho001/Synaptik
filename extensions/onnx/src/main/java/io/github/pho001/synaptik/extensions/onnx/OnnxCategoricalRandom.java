package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.RandomResult;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.ops.RandomSamplingOps;

import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.floatAttribute;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;

final class OnnxCategoricalRandom {
    private OnnxCategoricalRandom() {}

    static Plan decode(String kind, Map<String, AttributeProto> attrs, long opset) {
        boolean bernoulli = kind.equals("Bernoulli");
        int since = bernoulli ? 15 : 7;
        require(opset >= since, kind + " requires opset " + since);
        var dtype = attrs.get("dtype");
        long code = integerAttribute(dtype, 0);
        require(code >= 0 && code <= Integer.MAX_VALUE, kind + " dtype is not an ONNX tensor dtype: " + code);
        return new Plan(bernoulli, dtype == null ? null : OnnxTensor.of((int) code),
                bernoulli ? 1 : integerAttribute(attrs.get("sample_size"), 1),
                Optional.ofNullable(attrs.get("seed")).map(attribute -> floatAttribute(attribute, 0)), opset);
    }

    record Plan(boolean bernoulli, OnnxTensor explicitType, long samples, Optional<Float> seed, long opset)
            implements OnnxImport.SamplingPlan {
        @Override public RandomResult draw(List<Tensor> operands, GraphRngState rng) {
            var kind = bernoulli ? "Bernoulli" : "Multinomial";
            require(operands.size() == 1 && operands.getFirst() != null, kind + " requires one input");
            var input = operands.getFirst();
            var inputType = OnnxTensor.of(input.descriptor());
            require(switch (inputType) {
                case FLOAT16, FLOAT32, FLOAT64 -> true;
                case BFLOAT16 -> opset >= 22;
                default -> false;
            }, "Unsupported " + kind + " input dtype for opset " + opset + ": " + inputType);
            var outputType = explicitType != null ? explicitType : bernoulli ? inputType : OnnxTensor.INT32;
            if (!bernoulli) {
                require(outputType == OnnxTensor.INT32 || outputType == OnnxTensor.INT64,
                        "Unsupported Multinomial output dtype: " + outputType);
                return RandomSamplingOps.multinomial(input, samples, outputType.type, seed, rng);
            }
            require(switch (outputType) {
                case FLOAT16, BFLOAT16, FLOAT32, FLOAT64, BOOL, INT32, INT64,
                        INT8, UINT8, INT16, UINT16, UINT32, UINT64 -> true;
                default -> false;
            }, "Unsupported Bernoulli output dtype: " + outputType);
            var draw = RandomSamplingOps.bernoulli(input, outputType.type, seed, rng);
            var output = draw.output();
            if (outputType.narrowInteger != null) output = OnnxImport.narrow(output, outputType.narrowInteger);
            if (outputType.encodedDataType != null) output = OnnxNumericFormats.encode(output, outputType.encodedDataType);
            return new RandomResult(output, draw.nextState());
        }
    }
}
