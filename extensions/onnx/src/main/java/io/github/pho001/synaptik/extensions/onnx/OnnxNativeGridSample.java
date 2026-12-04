package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.ByteString;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueImageOps;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.artifact.ValueTypes;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;

import java.util.List;
import java.util.Locale;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxNativeGridSample {
    private OnnxNativeGridSample() {}

    static boolean possible(NodeProto node) {
        return (node.getDomain().isEmpty() || node.getDomain().equals("ai.onnx")) && node.getOpType().equals("GridSample");
    }

    static boolean matches(NodeProto node, List<ValueType> inputs) {
        return possible(node) && !inputs.isEmpty()
                && (inputs.getFirst() instanceof ValueType.Text || inputs.getFirst() instanceof ValueType.Complex);
    }

    static ValueOperation read(NodeProto node, long opset, List<ValueType> inputs, Map<String, ValueType> annotations) {
        require(opset >= 16, "GridSample requires opset 16 or later");
        require(inputs.size() == 2 && inputs.get(1) instanceof ValueType.Tensor, "GridSample requires data and a floating grid");
        require(node.getOutputCount() == 1 && !node.getOutput(0).isEmpty(), "GridSample requires one named output");
        var data = inputs.getFirst();
        var grid = ((ValueType.Tensor) inputs.get(1)).descriptor();
        require(!grid.hasLogicalFormat() && OnnxGridImage.gridType(grid.dataType(), opset >= 22),
                "Unsupported GridSample grid dtype in opset " + opset);
        var attrs = OnnxMl.attributes("GridSample", node, Map.of("mode", AttributeType.STRING,
                "padding_mode", AttributeType.STRING, "align_corners", AttributeType.INT));
        var mode = OnnxGridImage.sampleMode(attrs, opset);
        var padding = OnnxGridImage.samplePadding(attrs);
        boolean align = OnnxReduction.flag(attrs, "align_corners", 0);
        var name = node.getOutput(0);
        var step = ValueImageOps.gridSample(new Port(node.getInput(0), data), new Port(node.getInput(1), inputs.get(1)),
                mode, padding, align, name);
        if (opset < 20) step = rankFour(step);
        var inferred = step.outputs().getFirst().type();
        var declared = annotations.get(name);
        require(declared == null || inferred.accepts(declared), "GridSample output annotation differs from inferred type: " + name);
        return declared == null || !ValueTypes.shape(declared).isRanked() ? step : result(step, declared);
    }

    static ValueOperation rankFour(ValueOperation step) {
        var type = step.outputs().getFirst().type();
        var shape = ValueTypes.shape(type);
        require(!shape.isRanked() || shape.rank() == 4, "GridSample before opset 20 requires rank-four inputs");
        return shape.isRanked() ? step : result(step, ValueTypes.withShape(type, OnnxComplexOps.unknown(4)));
    }

    private static ValueOperation result(ValueOperation step, ValueType type) {
        return new ValueOperation(step.kind(), step.inputs(), List.of(new Port(step.outputs().getFirst().name(), type)),
                step.integers(), step.text());
    }

    static NodeProto.Builder write(ValueOperation step, List<String> inputs, List<String> outputs) {
        return write(NodeProto.newBuilder().addAllInput(inputs).addAllOutput(outputs),
                step.text().getFirst(), step.text().get(1), step.integers().getFirst() != 0);
    }

    static NodeProto.Builder write(NodeProto.Builder node, String mode, String padding, boolean align) {
        return node.setOpType("GridSample")
                .addAttribute(attribute("mode", mode))
                .addAttribute(attribute("padding_mode", padding))
                .addAttribute(AttributeProto.newBuilder().setName("align_corners").setType(AttributeType.INT)
                        .setI(align ? 1 : 0));
    }

    private static AttributeProto.Builder attribute(String name, String value) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeType.STRING)
                .setS(ByteString.copyFromUtf8(value.toLowerCase(Locale.ROOT)));
    }
}
