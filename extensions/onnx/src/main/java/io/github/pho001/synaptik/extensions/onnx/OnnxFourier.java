package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.graph.specialization.ShapeValues;
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.signal.Fourier.Mode;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;

final class OnnxFourier {
    private OnnxFourier() {}

    static OnnxGradientRouting.SignalPlan decode(Map<String, AttributeProto> attrs, long opset) {
        require(opset >= 17, "DFT requires opset 17");
        boolean current = opset >= 20;
        require(!current || !attrs.containsKey("axis"), "DFT axis is an input starting with opset 20");
        boolean inverse = OnnxReduction.flag(attrs, "inverse", 0);
        boolean onesided = OnnxReduction.flag(attrs, "onesided", 0);
        var mode = inverse ? onesided ? Mode.IRFFT : Mode.INVERSE : onesided ? Mode.RFFT : Mode.FORWARD;
        return new Plan(current, current ? -2 : integerAttribute(attrs.get("axis"), 1), mode);
    }

    private record Plan(boolean axisInput, long defaultAxis, Mode mode) implements OnnxGradientRouting.SignalPlan {
        @Override public List<Tensor> lower(List<Tensor> operands, OnnxImport.Regions regions) {
            require(!operands.isEmpty() && operands.size() <= (axisInput ? 3 : 2) && operands.getFirst() != null,
                    "Unexpected DFT inputs");
            var input = operands.getFirst();
            var length = operands.size() > 1 ? operands.get(1) : null;
            var knownLength = scalarDimension(length, regions.shapeValues());
            var axis = operands.size() > 2 ? operands.get(2) : null;
            if (axis == null) return List.of(Fourier.transform(input, defaultAxis, length, knownLength, mode));
            require(axis.descriptor().dataType() == DataType.INT64 && axis.descriptor().shape().isRanked()
                            && axis.descriptor().shape().rank() == 0, "DFT axis must be an INT64 scalar");
            var fact = regions.shapeValues().scalar(axis);
            return List.of(fact != null && fact.symbolic() == null
                    ? Fourier.transform(input, fact.literal(), length, knownLength, mode)
                    : Fourier.transform(input, axis, length, knownLength, mode));
        }
    }

    static Dimension scalarDimension(Tensor input, ShapeValues shapes) {
        var fact = input == null ? null : shapes.scalar(input);
        return fact == null ? null : fact.symbolic() == null ? new StaticDimension(fact.literal()) : fact.symbolic();
    }
}
