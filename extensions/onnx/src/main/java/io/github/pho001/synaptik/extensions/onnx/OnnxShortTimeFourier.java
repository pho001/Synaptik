package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.signal.Signal;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;

import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxFourier.scalarDimension;

final class OnnxShortTimeFourier {
    private OnnxShortTimeFourier() {}

    static OnnxGradientRouting.SignalPlan decode(Map<String, AttributeProto> attributes, long opset) {
        require(opset >= 17, "STFT requires opset 17");
        return new Plan(OnnxReduction.flag(attributes, "onesided", 1));
    }

    private record Plan(boolean onesided) implements OnnxGradientRouting.SignalPlan {
        @Override public List<Tensor> lower(List<Tensor> inputs, OnnxImport.Regions regions) {
            require(inputs.size() >= 2 && inputs.size() <= 4 && inputs.getFirst() != null && inputs.get(1) != null,
                    "STFT requires a signal and frame_step, with optional window and frame_length");
            var step = inputs.get(1);
            var window = inputs.size() > 2 ? inputs.get(2) : null;
            var length = inputs.size() > 3 ? inputs.get(3) : null;
            if (length != null) {
                require(step.descriptor().dataType() == length.descriptor().dataType(),
                        "STFT frame_step and frame_length must use the same dtype");
            }
            var shapes = regions.shapeValues();
            var fact = shapes.scalar(step);
            if (fact != null && fact.symbolic() == null) step = Tensor.scalar(ScalarValue.int64(fact.literal()));
            return List.of(Signal.stft(inputs.getFirst(), step, window, length, scalarDimension(length, shapes), onesided));
        }
    }
}
