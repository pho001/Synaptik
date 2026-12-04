package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.ops.QuantizationOps;
import io.github.pho001.synaptik.tensor.ops.QuantizedConvolutionOps;

import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.integerAttribute;

final class OnnxQuantized {
    private OnnxQuantized() {}

    static boolean supports(String kind) {
        return switch (kind) {
            case "QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear", "MatMulInteger", "ConvInteger", "QLinearMatMul", "QLinearConv" -> true;
            default -> false;
        };
    }

    @FunctionalInterface
    interface Plan extends OnnxGradientRouting.NativePlan {}

    static Plan decode(String kind, List<String> inputs, List<String> outputs, Map<String, AttributeProto> attrs, long opset) {
        boolean dynamic = kind.equals("DynamicQuantizeLinear");
        require(opset >= (dynamic ? 11 : 10), kind + " is not available in opset " + opset);
        int minimum = switch (kind) {
            case "DynamicQuantizeLinear" -> 1;
            case "QuantizeLinear", "DequantizeLinear", "ConvInteger", "MatMulInteger" -> 2;
            default -> 8;
        };
        int maximum = switch (kind) {
            case "QuantizeLinear", "DequantizeLinear" -> 3;
            case "MatMulInteger", "ConvInteger" -> 4;
            case "QLinearConv" -> 9;
            default -> minimum;
        };
        require(inputs.size() >= minimum && inputs.size() <= maximum
                        && inputs.subList(0, minimum).stream().noneMatch(String::isEmpty),
                "Invalid " + kind + " inputs");
        int publications = dynamic ? 3 : 1;
        require(outputs.size() == publications && outputs.stream().noneMatch(String::isEmpty),
                kind + " requires " + publications + " named outputs");
        return switch (kind) {
            case "DynamicQuantizeLinear" -> (values, regions) -> {
                var data = values.getFirst();
                require(data.descriptor().dataType() == DataType.FLOAT32, "DynamicQuantizeLinear requires FLOAT32 input");
                var result = QuantizationOps.dynamicQuantizeLinear(data);
                return List.of(result.output(), result.scale(), result.zeroPoint());
            };
            case "QuantizeLinear" -> {
                var axis = axis(attrs);
                var block = blockSize(attrs);
                boolean saturate = OnnxReduction.flag(attrs, "saturate", 1);
                var number = Math.toIntExact(integerAttribute(attrs.get("output_dtype"), 0));
                var format = number == 0 ? null : OnnxTensor.of(number);
                var precision = requestedType(attrs, "precision");
                require(precision == null || precision == DataType.INT32 || precision == DataType.FLOAT32 || lowFloat(precision),
                        "Unsupported QuantizeLinear division precision");
                yield (values, regions) -> List.of(quantize(values.getFirst(), values.get(1), optional(values, 2),
                        axis, block, saturate, format, precision, opset));
            }
            case "DequantizeLinear" -> {
                var axis = axis(attrs);
                var block = blockSize(attrs);
                var type = requestedType(attrs, "output_dtype");
                require(type == null || type == DataType.FLOAT32 || lowFloat(type), "Unsupported DequantizeLinear output_dtype");
                yield (values, regions) -> List.of(dequantize(values.getFirst(), values.get(1), optional(values, 2), axis, block, type, opset));
            }
            case "MatMulInteger" -> (values, regions) -> List.of(
                    QuantizationOps.matMulInteger(values.getFirst(), values.get(1), optional(values, 2), optional(values, 3)));
            case "ConvInteger" -> {
                var geometry = OnnxSpatial.decodeConvolutionGeometry(attrs);
                yield (values, regions) -> {
                    var data = values.getFirst();
                    var weights = values.get(1);
                    return List.of(QuantizedConvolutionOps.convolutionInteger(data, weights, optional(values, 2),
                            optional(values, 3), geometry.apply(data, weights, false)));
                };
            }
            case "QLinearMatMul" -> (values, regions) -> List.of(matMul(values, opset));
            case "QLinearConv" -> {
                var geometry = OnnxSpatial.decodeConvolutionGeometry(attrs);
                yield (values, regions) -> {
                    var data = values.getFirst();
                    var weights = values.get(3);
                    var bias = optional(values, 8);
                    return List.of(QuantizedConvolutionOps.qLinearConvolution(data, values.get(1), values.get(2),
                            weights, values.get(4), values.get(5), values.get(6), values.get(7), bias,
                            geometry.apply(data, weights, bias != null)));
                };
            }
            default -> throw new AssertionError(kind);
        };
    }

    private static Tensor matMul(List<Tensor> values, long opset) {
        requireScale(values.get(1), opset >= 21, false, false);
        requireScale(values.get(4), opset >= 21, false, false);
        requireScale(values.get(6), opset >= 21, false, false);
        boolean floating = isFloat8MatMul(values.getFirst(), opset) | isFloat8MatMul(values.get(3), opset)
                | isFloat8MatMul(values.get(7), opset);
        if (floating) return QuantizationOps.qLinearLowFloatMatMul(values.getFirst(), values.get(1), values.get(2), values.get(3),
                values.get(4), values.get(5), values.get(6), values.get(7));
        return QuantizationOps.qLinearMatMul(values.getFirst(), values.get(1), values.get(2), values.get(3), values.get(4),
                values.get(5), values.get(6), values.get(7));
    }

    private static boolean isFloat8MatMul(Tensor value, long opset) {
        var format = OnnxNumericFormats.format(value);
        if (format == null) return false;
        require(opset >= 21 && OnnxNumericFormats.float8(format), "QLinearMatMul requires INT8, UINT8 or FP8");
        return true;
    }

    private static Tensor quantize(Tensor data, Tensor scale, Tensor zero, int axis, int block, boolean saturate,
                                   OnnxTensor explicit, DataType precision, long opset) {
        var type = data.descriptor().dataType();
        require(!data.descriptor().hasLogicalFormat() && (type == DataType.INT32 || type == DataType.FLOAT32
                        || opset >= 19 && lowFloat(type)), "Unsupported QuantizeLinear input dtype");
        requireScale(scale, opset >= 19, opset >= 23 || opset >= 19 && type == DataType.INT32, opset >= 24);
        if (opset >= 19 && opset < 23)
            require(type == scale.descriptor().dataType(), "QuantizeLinear input and scale must have the same dtype before opset 23");
        layout(scale, opset);
        var inferred = zero == null ? OnnxTensor.UINT8 : OnnxTensor.of(zero.descriptor());
        var format = explicit == null ? inferred : explicit;
        require(zero == null || inferred == format, "QuantizeLinear output_dtype disagrees with its zero point");
        if (format.encodedDataType != null) {
            requireFloatFormat(format.encodedDataType, opset);
            return QuantizationOps.quantizeLowFloat(data, scale, zero, format.encodedDataType, axis, block, precision, saturate);
        }
        require(format.narrowInteger != null, "QuantizeLinear requires an integer or low-float result");
        requireFormat(format.narrowInteger, opset);
        return QuantizationOps.quantizeLinear(data, scale, zero, format.narrowInteger, axis, block, precision);
    }

    private static Tensor dequantize(Tensor data, Tensor scale, Tensor zero, int axis, int block, DataType result, long opset) {
        var encoded = OnnxNumericFormats.format(data);
        if (encoded != null) {
            requireFloatFormat(encoded, opset);
        } else if (data.descriptor().narrowInteger().isEmpty()) {
            require(data.descriptor().dataType() == DataType.INT32 && zero == null,
                    "DequantizeLinear requires a supported quantized dtype; INT32 has no zero point");
        } else {
            requireFormat(narrow(data), opset);
        }
        requireScale(scale, opset >= 19, false, opset >= 24);
        layout(scale, opset);
        if (encoded != null) return QuantizationOps.dequantizeLowFloat(data, scale, zero, axis, block, result);
        return QuantizationOps.dequantizeLinear(data, scale, zero, axis, block, result);
    }

    private static void layout(Tensor scale, long opset) {
        if (opset < 13) require(scale.descriptor().shape().rank() == 0, "Per-axis quantization requires opset 13");
        if (opset < 21) require(scale.descriptor().shape().rank() <= 1, "Blocked quantization requires opset 21");
    }

    private static int axis(Map<String, AttributeProto> attrs) {
        return Math.toIntExact(integerAttribute(attrs.get("axis"), 1));
    }

    private static int blockSize(Map<String, AttributeProto> attrs) {
        long size = integerAttribute(attrs.get("block_size"), 0);
        require(size >= 0 && size <= Integer.MAX_VALUE, "Invalid quantization block_size");
        return (int) size;
    }

    private static DataType requestedType(Map<String, AttributeProto> attrs, String name) {
        int number = Math.toIntExact(integerAttribute(attrs.get(name), 0));
        if (number == 0) return null;
        var format = OnnxTensor.of(number);
        require(format.narrowInteger == null && format.encodedDataType == null, "Unsupported quantization " + name);
        return format.type;
    }

    private static boolean lowFloat(DataType type) { return type == DataType.FLOAT16 || type == DataType.BFLOAT16; }

    private static void requireScale(Tensor value, boolean low, boolean integer, boolean exponentOnly) {
        var type = value.descriptor().dataType();
        require(!value.descriptor().hasLogicalFormat() && (type == DataType.FLOAT32 || low && lowFloat(type)
                        || integer && type == DataType.INT32)
                        || exponentOnly && OnnxNumericFormats.format(value) == EncodedDataType.FLOAT8E8M0, "Unsupported quantization scale dtype");
    }

    private static void requireFloatFormat(EncodedDataType format, long opset) {
        require(!format.unsigned() && format != EncodedDataType.FLOAT8E8M0 && opset >= OnnxNumericFormats.castOpset(format),
                "Quantization with " + format + " is unavailable in opset " + opset);
    }

    private static NarrowInteger narrow(Tensor value) {
        return value.descriptor().narrowInteger().orElseThrow(() -> new IllegalArgumentException("Expected a narrow integer quantized tensor"));
    }

    private static void requireFormat(NarrowInteger format, long opset) {
        int width = format.bitWidth();
        require(width == 8 || opset >= (width == 2 ? 25 : 21), "Quantization with " + format + " is unavailable in opset " + opset);
    }

    private static Tensor optional(List<Tensor> inputs, int index) { return index < inputs.size() ? inputs.get(index) : null; }
}
