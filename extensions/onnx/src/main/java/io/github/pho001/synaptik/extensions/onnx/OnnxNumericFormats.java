package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.UnsignedKind;
import io.github.pho001.synaptik.tensor.ops.EncodedOps;

import java.util.Map;
import java.util.function.Function;

import static io.github.pho001.synaptik.extensions.onnx.Onnx.require;
import static io.github.pho001.synaptik.extensions.onnx.OnnxImport.stringAttribute;

final class OnnxNumericFormats {
    private OnnxNumericFormats() {}

    static EncodedDataType format(Tensor tensor) { return tensor.descriptor().encodedDataType().orElse(null); }

    static boolean unsigned(Tensor tensor) {
        var format = format(tensor);
        return format != null && format.unsigned();
    }

    static int castOpset(EncodedDataType format) {
        return switch (format) {
            case UINT32, UINT64 -> 1;
            case FLOAT8E4M3FN, FLOAT8E4M3FNUZ, FLOAT8E5M2, FLOAT8E5M2FNUZ -> 19;
            case FLOAT4E2M1 -> 23;
            case FLOAT8E8M0 -> 24;
            case FLOAT6E2M3, FLOAT6E3M2 -> 28;
        };
    }

    static boolean packedSix(EncodedDataType format) {
        return format == EncodedDataType.FLOAT6E2M3 || format == EncodedDataType.FLOAT6E3M2;
    }

    static boolean float8(EncodedDataType format) {
        return format != null && !format.unsigned() && format.bitWidth() == 8 && format != EncodedDataType.FLOAT8E8M0;
    }

    static Tensor cast(Tensor input, EncodedDataType target, DataType ordinaryTarget, boolean saturate, CastRounding rounding) {
        return EncodedOps.cast(input, target, ordinaryTarget, saturate, rounding);
    }

    static Tensor encode(Tensor input, EncodedDataType target) { return cast(input, target, null, true, CastRounding.UP); }
    static Tensor decode(Tensor input, DataType target) { return cast(input, null, target, true, CastRounding.UP); }

    static Tensor zero(EncodedDataType format) {
        return encode(Tensor.scalar(ScalarValue.int32(0)), format);
    }

    static Tensor orderedKey(Tensor input) {
        return EncodedOps.unsignedOrderKey(input);
    }

    static Tensor orderedValue(Tensor key, EncodedDataType format) {
        return EncodedOps.unsignedOrderValue(key, format);
    }

    static Tensor binary(Tensor left, Tensor right, UnsignedKind kind) {
        return EncodedOps.unsignedBinary(left, right, kind);
    }

    static Function<Tensor, Tensor> unsignedUnary(EncodedDataType format, String kind, long opset) {
        return switch (kind) {
            case "Abs" -> {
                require(opset >= 6, "Unsigned Abs requires opset 6");
                yield Function.identity();
            }
            case "Sign" -> {
                require(opset >= 9, "Unsigned Sign requires opset 9");
                yield EncodedOps::unsignedSign;
            }
            case "BitwiseNot" -> {
                require(opset >= 18, "Unsigned BitwiseNot requires opset 18");
                yield EncodedOps::unsignedNot;
            }
            default -> throw new IllegalArgumentException("Unsupported " + kind + " dtype: " + format);
        };
    }

    static Tensor unsignedBinary(Tensor left, Tensor right, String kind, long opset, Map<String, AttributeProto> attrs) {
        int since = switch (kind) {
            case "Add", "Sub", "Mul", "Div" -> 6;
            case "Less", "Greater", "MatMul" -> 9;
            case "Mod" -> 10;
            case "Equal", "BitShift" -> 11;
            case "LessOrEqual", "GreaterOrEqual" -> 12;
            case "BitwiseAnd", "BitwiseOr", "BitwiseXor" -> 18;
            default -> throw new IllegalArgumentException("Unsupported " + kind + " dtype: " + format(left));
        };
        require(opset >= since, kind + " with unsigned integers requires opset " + since);
        require(left.descriptor().hasSameElementType(right.descriptor()), "ONNX operands must have the same dtype");
        return switch (kind) {
            case "Add" -> binary(left, right, UnsignedKind.ADD);
            case "Sub" -> binary(left, right, UnsignedKind.SUB);
            case "Mul" -> binary(left, right, UnsignedKind.MUL);
            case "Div" -> binary(left, right, UnsignedKind.DIV);
            case "Mod" -> {
                require(!OnnxReduction.flag(attrs, "fmod", 0) || opset >= 28 || opset < 13,
                        "Unsigned Mod does not admit fmod=1 before opset 28");
                yield binary(left, right, UnsignedKind.MOD);
            }
            case "Equal" -> binary(left, right, UnsignedKind.EQUAL);
            case "Less" -> binary(left, right, UnsignedKind.LESS);
            case "LessOrEqual" -> binary(left, right, UnsignedKind.LESS_EQUAL);
            case "Greater" -> binary(left, right, UnsignedKind.GREATER);
            case "GreaterOrEqual" -> binary(left, right, UnsignedKind.GREATER_EQUAL);
            case "BitwiseAnd" -> binary(left, right, UnsignedKind.AND);
            case "BitwiseOr" -> binary(left, right, UnsignedKind.OR);
            case "BitwiseXor" -> binary(left, right, UnsignedKind.XOR);
            case "BitShift" -> switch (stringAttribute(attrs.get("direction"), "")) {
                case "LEFT" -> binary(left, right, UnsignedKind.SHIFT_LEFT);
                case "RIGHT" -> binary(left, right, UnsignedKind.SHIFT_RIGHT);
                default -> throw new IllegalArgumentException("BitShift direction must be LEFT or RIGHT");
            };
            case "MatMul" -> EncodedOps.unsignedMatMul(left, right);
            default -> throw new AssertionError(kind);
        };
    }
}
