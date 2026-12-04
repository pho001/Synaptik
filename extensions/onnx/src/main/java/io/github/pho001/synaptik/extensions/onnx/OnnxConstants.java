package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto.AttributeType;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import java.util.function.BiFunction;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;

final class OnnxConstants {
    private OnnxConstants() {}

    static TensorProto read(NodeProto node, long opset) {
        require(node.getInputCount() == 0 && node.getAttributeCount() == 1,
                "Constant needs no inputs and exactly one value attribute");
        var value = node.getAttribute(0);
        int payload = switch (value.getName()) {
            case "value" -> field(value, AttributeType.TENSOR, value.hasT(), AttributeProto.T_FIELD_NUMBER);
            case "value_float" -> field(value, AttributeType.FLOAT, value.hasF(), AttributeProto.F_FIELD_NUMBER);
            case "value_floats" -> field(value, AttributeType.FLOATS, true, AttributeProto.FLOATS_FIELD_NUMBER);
            case "value_int" -> field(value, AttributeType.INT, value.hasI(), AttributeProto.I_FIELD_NUMBER);
            case "value_ints" -> field(value, AttributeType.INTS, true, AttributeProto.INTS_FIELD_NUMBER);
            default -> throw new IllegalArgumentException("Unsupported Constant value: " + value.getName());
        };
        require(opset >= 12 || payload == AttributeProto.T_FIELD_NUMBER, "This Constant attribute requires opset 12 or later");
        require(value.getUnknownFields().asMap().isEmpty() && value.getAllFields().keySet().stream().allMatch(descriptor ->
                        switch (descriptor.getNumber()) {
                            case AttributeProto.NAME_FIELD_NUMBER, AttributeProto.TYPE_FIELD_NUMBER,
                                    AttributeProto.DOC_STRING_FIELD_NUMBER -> true;
                            default -> descriptor.getNumber() == payload;
                        }), "Invalid Constant value payload");
        var tensor = switch (payload) {
            case AttributeProto.T_FIELD_NUMBER -> value.getT().toBuilder();
            case AttributeProto.F_FIELD_NUMBER -> TensorProto.newBuilder().setDataType(OnnxTensor.FLOAT32.number).addFloatData(value.getF());
            case AttributeProto.FLOATS_FIELD_NUMBER -> TensorProto.newBuilder().setDataType(OnnxTensor.FLOAT32.number)
                    .addDims(value.getFloatsCount()).addAllFloatData(value.getFloatsList());
            case AttributeProto.I_FIELD_NUMBER -> TensorProto.newBuilder().setDataType(OnnxTensor.INT64.number).addInt64Data(value.getI());
            default -> TensorProto.newBuilder().setDataType(OnnxTensor.INT64.number)
                    .addDims(value.getIntsCount()).addAllInt64Data(value.getIntsList());
        };
        return tensor.setName(node.getOutput(0)).build();
    }

    private static int field(AttributeProto value, AttributeType type, boolean present, int number) {
        require(value.getType() == type && present, "Invalid Constant " + value.getName());
        return number;
    }

    static ScalarValue fillValue(AttributeProto value, long opset, BiFunction<TensorProto, OnnxTensor, ScalarValue> scalar) {
        require(opset >= 9, "ConstantOfShape requires opset 9 or later");
        if (value == null) return ScalarValue.float32(0);
        require(value.getType() == AttributeType.TENSOR && value.hasT(), "ConstantOfShape value must be a tensor");
        var tensor = value.getT();
        require(tensor.getDimsCount() == 1 && tensor.getDims(0) == 1, "ConstantOfShape value must contain one element");
        var format = OnnxTensor.of(tensor.getDataType());
        require(format != OnnxTensor.BFLOAT16 || opset >= 20, "ConstantOfShape with BFLOAT16 requires opset 20");
        return scalar.apply(tensor, format);
    }
}
