package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.signal.Signal;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.SignalGeneratorOps.Window;

import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxFourier.scalarDimension;

final class OnnxSignalGenerators {
    private OnnxSignalGenerators() {}

    static OnnxGradientRouting.SignalPlan decode(String kind, Map<String, AttributeProto> attrs, long opset) {
        require(opset >= 17, kind + " requires opset 17");
        var type = OnnxTensor.of(Math.toIntExact(OnnxImport.integerAttribute(attrs.get("output_datatype"),
                OnnxTensor.FLOAT32.number)));
        if (kind.equals("MelWeightMatrix")) {
            return decodeMel(type);
        }
        var window = switch (kind) {
            case "BlackmanWindow" -> Window.BLACKMAN;
            case "HammingWindow" -> Window.HAMMING;
            case "HannWindow" -> Window.HANN;
            default -> throw new IllegalArgumentException("Unsupported ONNX signal generator: " + kind);
        };
        return new WindowPlan(kind, window, OnnxReduction.flag(attrs, "periodic", 1), type.type);
    }

    private static MelPlan decodeMel(OnnxTensor type) {
        require(switch (type) {
            case FLOAT16, BFLOAT16, FLOAT32, FLOAT64, INT32, INT64,
                    INT8, UINT8, INT16, UINT16, UINT32, UINT64 -> true;
            default -> false;
        }, "Unsupported MelWeightMatrix output dtype: " + type);
        return new MelPlan(type);
    }

    private record WindowPlan(String kind, Window window, boolean periodic, DataType outputType)
            implements OnnxGradientRouting.SignalPlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            require(operands.size() == 1 && operands.getFirst() != null, kind + " requires one size input");
            var length = operands.getFirst();
            return List.of(Signal.window(window, length, periodic, outputType, scalarDimension(length, regions.shapeValues())));
        }
    }

    private record MelPlan(OnnxTensor outputType) implements OnnxGradientRouting.SignalPlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            require(operands.size() == 5, "MelWeightMatrix requires five scalar inputs");
            for (var operand : operands) require(operand != null, "MelWeightMatrix requires five scalar inputs");
            var bandCount = operands.get(0);
            var dftLength = operands.get(1);
            var sampleRate = operands.get(2);
            var lowerHertz = operands.get(3);
            var upperHertz = operands.get(4);
            var integers = OnnxTensor.of(bandCount.descriptor());
            require((integers == OnnxTensor.INT32 || integers == OnnxTensor.INT64)
                            && OnnxTensor.of(dftLength.descriptor()) == integers
                            && OnnxTensor.of(sampleRate.descriptor()) == integers,
                    "MelWeightMatrix requires matching INT32 or INT64 input types");
            require(OnnxTensor.of(lowerHertz.descriptor()) == OnnxTensor.of(upperHertz.descriptor()),
                    "MelWeightMatrix requires matching edge-frequency types");
            var shapes = regions.shapeValues();
            var bands = scalarDimension(bandCount, shapes);
            var dft = scalarDimension(dftLength, shapes);
            var weights = outputType.narrowInteger != null
                    ? Signal.melWeightMatrix(bandCount, dftLength, sampleRate, lowerHertz, upperHertz, outputType.narrowInteger, bands, dft)
                    : outputType.encodedDataType != null
                    ? Signal.melWeightMatrix(bandCount, dftLength, sampleRate, lowerHertz, upperHertz, outputType.encodedDataType, bands, dft)
                    : Signal.melWeightMatrix(bandCount, dftLength, sampleRate, lowerHertz, upperHertz, outputType.type, bands, dft);
            return List.of(weights);
        }
    }
}
