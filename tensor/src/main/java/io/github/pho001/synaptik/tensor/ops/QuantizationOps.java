package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.ExtentChecks;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Portable integer and low-precision floating-point quantization expressed in native tensor operations.
 * Per-tensor parameters may be rank-zero or, outside blocked quantization, one-element vectors.
 */
public final class QuantizationOps {
    private static final StaticDimension ZERO = new StaticDimension(0);
    private static final StaticDimension ONE = new StaticDimension(1);

    private QuantizationOps() {}

    /**
     * Divides by scale, rounds to nearest with ties to even, adds the zero point, and saturates.
     * @param input float32, float16, bfloat16, or ordinary int32 tensor
     * @param scale float32, float16, bfloat16, int32 or encoded E8M0 scalar, per-axis vector, or blocked tensor
     * @param zeroPoint matching narrow integer parameter, or null for zero; a one-element vector is accepted with a scalar scale
     * @param format logical integer output format
     * @param axis quantization axis (negative axes count from the end), unused by scalar quantization
     * @param blockSize positive size for blocked quantization, or zero for per-tensor or per-axis quantization
     * @param precision operand dtype for division (float32, float16, bfloat16, or int32), or null for the scale dtype (float32 for E8M0)
     * @return quantized tensor with the input shape and the specified logical format
     */
    public static Tensor quantizeLinear(Tensor input, Tensor scale, Tensor zeroPoint, NarrowInteger format,
                                       int axis, int blockSize, DataType precision) {
        Objects.requireNonNull(format, "format");
        requireDivisionType(input, "QuantizeLinear input");
        scale = decodeScale(scale);
        DataType scaleType = requireDivisionType(scale, "QuantizeLinear scale");
        DataType divideType = precision == null ? scaleType : precision;
        if (divideType != DataType.INT32) requireFloating(divideType, "QuantizeLinear precision");
        // True division of integer operands must preserve both full-width inputs and their fractional quotient.
        DataType quotientType = divideType == DataType.INT32 ? DataType.FLOAT64 : divideType;
        if (precision == DataType.INT32) {
            input = cast(input, DataType.INT32);
            scale = cast(scale, DataType.INT32);
        }
        requireZeroPoint(zeroPoint, format);
        var parameters = parameters(input, cast(scale, quotientType), zeroPoint,
                DataType.FLOAT32, axis, blockSize);
        return finish(cast(input, quotientType).div(parameters.scale()), parameters.zeroPoint(), format);
    }

    /**
     * Subtracts the zero point exactly in integer storage and scales the resulting difference.
     * The product is rounded to the output type, without first narrowing the integer difference.
     * @param input narrow integer tensor, or ordinary int32 tensor
     * @param scale floating or encoded E8M0 scalar, per-axis vector, or blocked tensor
     * @param zeroPoint matching integer parameter, or null for zero; a one-element vector is accepted
     *                  with a scalar scale; must be null for ordinary int32 input
     * @param axis quantization axis (negative axes count from the end), unused by scalar quantization
     * @param blockSize positive size for blocked quantization, or zero for per-tensor or per-axis quantization
     * @param outputType output dtype (float32, float16, or bfloat16), or null to use the scale dtype (float32 for E8M0)
     * @return dequantized tensor with the input shape
     */
    public static Tensor dequantizeLinear(Tensor input, Tensor scale, Tensor zeroPoint,
                                          int axis, int blockSize, DataType outputType) {
        if (input.descriptor().dataType() != DataType.INT32 || input.descriptor().encodedDataType().isPresent()) {
            throw new IllegalArgumentException("DequantizeLinear requires a narrow integer or int32 input");
        }
        NarrowInteger format = input.descriptor().narrowInteger().orElse(null);
        if (format == null && zeroPoint != null) {
            throw new IllegalArgumentException("DequantizeLinear int32 input has an implicit zero point of zero");
        }
        requireZeroPoint(zeroPoint, format);
        scale = decodeScale(scale);
        DataType scaleType = requireFloating(scale.descriptor().dataType(), "DequantizeLinear scale");
        DataType resultType = outputType == null ? scaleType : requireFloating(outputType, "DequantizeLinear output type");
        var parameters = parameters(input, cast(scale, DataType.FLOAT32), zeroPoint,
                DataType.INT32, axis, blockSize);
        Tensor centered = cast(input, DataType.INT32);
        if (parameters.zeroPoint() != null) centered = centered.sub(parameters.zeroPoint());
        return cast(centered.cast(DataType.FLOAT32).mul(parameters.scale()), resultType);
    }

    /**
     * Divides by the scale in its dtype (or the specified precision) and rounds to a low float.
     * E8M0 scales are decoded to float32. An explicit zero point is added in the working
     * precision before rounding to the requested FP8, FP6, or FP4 format.
     * @param input ordinary float32, float16, bfloat16, or int32 data
     * @param scale scalar, per-axis, or blocked quantization scale
     * @param zeroPoint matching low float parameter of the same shape as the scale, or null
     * @param format FP8, FP6, or FP4 output format
     * @param axis quantization axis, with negative axes counted from the end
     * @param blockSize positive size for blocked quantization, otherwise zero
     * @param precision division operand dtype, or null to use the scale dtype
     * @param saturate whether FP8 overflow clamps to a finite value
     * @return quantized data of the requested format with the input shape
     */
    public static Tensor quantizeLowFloat(Tensor input, Tensor scale, Tensor zeroPoint, EncodedDataType format,
                                         int axis, int blockSize, DataType precision, boolean saturate) {
        requireQuantizedFloat(format);
        requireDivisionType(input, "QuantizeLinear input");
        requireFloatZeroPoint(zeroPoint, format);
        scale = decodeScale(scale);
        DataType scaleType = requireDivisionType(scale, "QuantizeLinear scale");
        DataType divideType = precision == null ? scaleType : precision;
        if (divideType != DataType.INT32) requireFloating(divideType, "QuantizeLinear precision");
        DataType quotientType = divideType == DataType.INT32 ? DataType.FLOAT64 : divideType;
        if (precision == DataType.INT32) {
            input = cast(input, DataType.INT32);
            scale = cast(scale, DataType.INT32);
        }
        DataType offsetType = quotientType == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        var parameters = parameters(input, cast(scale, quotientType),
                zeroPoint, offsetType, axis, blockSize);
        Tensor quotient = cast(input, quotientType).div(parameters.scale());
        if (parameters.zeroPoint() != null) quotient = cast(quotient, offsetType).add(parameters.zeroPoint());
        return encode(quotient, format, saturate);
    }

    /**
     * Decodes a quantized float and scales its centered value. The default output dtype is the
     * scale dtype, or float32 for E8M0 scales. An omitted zero point is zero.
     * @param input FP8, FP6, or FP4 data
     * @param scale scalar, per-axis, or blocked quantization scale
     * @param zeroPoint matching low float parameter of the same shape as the scale, or null
     * @param axis quantization axis, with negative axes counted from the end
     * @param blockSize positive size for blocked quantization, otherwise zero
     * @param outputType ordinary floating-point output dtype, or null for the default
     * @return dequantized data with the input shape
     */
    public static Tensor dequantizeLowFloat(Tensor input, Tensor scale, Tensor zeroPoint,
                                            int axis, int blockSize, DataType outputType) {
        EncodedDataType format = input.descriptor().encodedDataType().orElse(null);
        requireQuantizedFloat(format);
        requireFloatZeroPoint(zeroPoint, format);
        scale = decodeScale(scale);
        DataType scaleType = requireFloating(scale.descriptor().dataType(), "DequantizeLinear scale");
        DataType resultType = outputType == null ? scaleType : requireFloating(outputType, "DequantizeLinear output type");
        var parameters = parameters(input, cast(scale, DataType.FLOAT32),
                zeroPoint, DataType.FLOAT32, axis, blockSize);
        Tensor centered = cast(input, DataType.FLOAT32);
        if (parameters.zeroPoint() != null) centered = centered.sub(parameters.zeroPoint());
        return cast(centered.mul(parameters.scale()), resultType);
    }

    /**
     * Derives scalar parameters from a float32 input's range, including zero, and quantizes to uint8.
     * An empty or all-zero input uses scale one and zero point zero.
     * @param input float32 tensor
     * @return quantized data, scale, and zero point
     */
    public static DynamicQuantized dynamicQuantizeLinear(Tensor input) {
        if (input.descriptor().dataType() != DataType.FLOAT32) {
            throw new IllegalArgumentException("DynamicQuantizeLinear input must be float32");
        }
        Tensor scale;
        Tensor zeroPoint;
        Tensor one = Tensor.scalar(ScalarValue.float32(1));
        Tensor zero = Tensor.scalar(ScalarValue.float32(0));
        Shape shape = input.descriptor().shape();
        if (shape.isRanked() && shape.dimensions().contains(ZERO)) {
            scale = one;
            zeroPoint = narrowCast(zero, NarrowInteger.UINT8);
        } else {
            Tensor lo = input.min().minimum(zero);
            Tensor hi = input.max().maximum(zero);
            Tensor range = hi.sub(lo);
            scale = Tensor.where(range.equalTo(zero), one, range.div(ScalarValue.float32(255)));
            zeroPoint = finish(zero.sub(lo).div(scale), null, NarrowInteger.UINT8);
        }
        Tensor output = quantizeLinear(input, scale, zeroPoint, NarrowInteger.UINT8, 0, 0, null);
        return new DynamicQuantized(output, scale, zeroPoint);
    }

    /**
     * Outputs of dynamic affine quantization.
     * @param output uint8 output with the input shape
     * @param scale scalar float32 scale
     * @param zeroPoint scalar uint8 zero point
     */
    public record DynamicQuantized(Tensor output, Tensor scale, Tensor zeroPoint) {}

    /**
     * Matrix product of centered int8 or uint8 values with wrapping int32 accumulation.
     * @param a left matrix or vector
     * @param b right matrix or vector
     * @param aZeroPoint scalar or per-row parameter of the left logical type, or null for zero
     * @param bZeroPoint scalar or per-column parameter of the right logical type, or null for zero
     * @return ordinary int32 matrix product, with vector and batch axes as for matmul
     */
    public static Tensor matMulInteger(Tensor a, Tensor b, Tensor aZeroPoint, Tensor bZeroPoint) {
        return centerMatrix(a, aZeroPoint, true).matmul(centerMatrix(b, bZeroPoint, false));
    }

    /**
     * Scales and requantizes a wrapping int32 matrix product. The represented scale values are
     * used in float32 arithmetic, including when their storage is float16 or bfloat16.
     * @param a left int8 or uint8 matrix or vector
     * @param aScale scalar or per-row scale
     * @param aZeroPoint zero point matching the left scale shape and left matrix logical type
     * @param b right int8 or uint8 matrix or vector
     * @param bScale scalar or per-column scale
     * @param bZeroPoint zero point matching the right scale shape and right matrix logical type
     * @param outputScale scalar scale of the same floating type as both input scales
     * @param outputZeroPoint scalar zero point of the desired int8 or uint8 output type
     * @return quantized matrix product, with vector and batch axes as for matmul
     */
    public static Tensor qLinearMatMul(Tensor a, Tensor aScale, Tensor aZeroPoint,
                                      Tensor b, Tensor bScale, Tensor bZeroPoint,
                                      Tensor outputScale, Tensor outputZeroPoint) {
        return qLinearMatMul(a, aScale, aZeroPoint, b, bScale, bZeroPoint, outputScale, outputZeroPoint, false);
    }

    /**
     * Quantized matmul with independent FP8 or int8/uint8 formats for each operand and result.
     * Applies each zero point in its own quantized domain. Uses floating accumulation for FP8
     * operands and wrapping int32 accumulation when both operands are bytes.
     * @param a left quantized matrix or vector
     * @param aScale scalar or per-row scale
     * @param aZeroPoint zero point matching the left scale shape and logical type of {@code a}
     * @param b right quantized matrix or vector
     * @param bScale scalar or per-column scale
     * @param bZeroPoint zero point matching the right scale shape and logical type of {@code b}
     * @param outputScale scalar scale of the same dtype as both input scales
     * @param outputZeroPoint scalar zero point of the desired output format
     * @return quantized matrix product, with vector and batch axes as for matmul
     */
    public static Tensor qLinearLowFloatMatMul(Tensor a, Tensor aScale, Tensor aZeroPoint,
                                               Tensor b, Tensor bScale, Tensor bZeroPoint,
                                               Tensor outputScale, Tensor outputZeroPoint) {
        return qLinearMatMul(a, aScale, aZeroPoint, b, bScale, bZeroPoint, outputScale, outputZeroPoint, true);
    }

    private static Tensor qLinearMatMul(Tensor a, Tensor aScale, Tensor aZeroPoint,
                                       Tensor b, Tensor bScale, Tensor bZeroPoint,
                                       Tensor outputScale, Tensor outputZeroPoint, boolean allowLowFloat) {
        requireMatMulScaleTypes(aScale, bScale, outputScale);
        EncodedDataType aFormat = allowLowFloat ? matrixFloat(a, aZeroPoint) : null;
        EncodedDataType bFormat = allowLowFloat ? matrixFloat(b, bZeroPoint) : null;
        EncodedDataType outputFormat = allowLowFloat ? matrixFloat(outputZeroPoint) : null;
        NarrowInteger byteOutput = outputFormat == null ? requireByte(outputZeroPoint) : null;
        Tensor scale = matrixOutputScalar(cast(checkedMatMulScale(outputScale, outputZeroPoint), DataType.FLOAT32));
        Tensor zeroPoint = matrixOutputScalar(cast(outputZeroPoint, DataType.FLOAT32));
        if (scale == null || zeroPoint == null) {
            throw new IllegalArgumentException("QLinearMatMul output scale and zero point must be scalar");
        }
        aScale = checkedMatMulScale(aScale, aZeroPoint);
        bScale = checkedMatMulScale(bScale, bZeroPoint);

        Tensor accum = aFormat == null && bFormat == null
                ? cast(matMulInteger(a, b, aZeroPoint, bZeroPoint), DataType.FLOAT32)
                : realMatrix(a, aZeroPoint, aFormat, true).matmul(realMatrix(b, bZeroPoint, bFormat, false));
        Tensor quotient = matrixQuotient(accum, a, aScale, b, bScale, scale);
        return outputFormat == null
                ? finish(quotient, zeroPoint, byteOutput)
                : encode(quotient.add(zeroPoint), outputFormat, true);
    }

    private static void requireMatMulScaleTypes(Tensor aScale, Tensor bScale, Tensor outputScale) {
        DataType scaleType = requireMatMulScaleType(outputScale);
        if (requireMatMulScaleType(aScale) != scaleType || requireMatMulScaleType(bScale) != scaleType) {
            throw new IllegalArgumentException("QLinearMatMul scales must have the same dtype");
        }
    }

    private static Tensor checkedMatMulScale(Tensor scale, Tensor zeroPoint) {
        var shape = scale.descriptor().shape();
        var offset = zeroPoint.descriptor().shape();
        if (!shape.isRanked() || !offset.isRanked()) {
            var sizes = RuntimeShapeOps.shape(scale);
            var length = RuntimeShapeOps.extent(sizes, 0).expandDims(0);
            // Check rank before comparing extents: broadcasting the two shape vectors could hide a mismatch.
            var offsets = RuntimeShapeOps.reshape(RuntimeShapeOps.shape(zeroPoint), length, true, sizes.descriptor().shape());
            var invalid = sizes.notEqualTo(offsets).any(0);
            return ExtentChecks.checkedView(scale, shape, sizes, ExtentChecks.checkedIndexZero(invalid));
        }
        if (shape.rank() != offset.rank())
            throw new IllegalArgumentException("Scale and zero point must have the same ranked shape");
        if (shape.equals(offset)) return scale;
        var checks = new ExtentChecks(Dimension::equals);
        for (int axis = 0; axis < shape.rank(); axis++) {
            var dimension = shape.dimension(axis);
            if (!checks.equal(dimension, offset.dimension(axis)))
                checks.match(zeroPoint, axis, dimension, RuntimeShapeOps.extent(scale, axis), "Scale and zero point shape mismatch");
        }
        return ExtentChecks.checkedView(scale, shape, RuntimeShapeOps.shape(scale), checks.checkedZero());
    }

    private static Tensor matrixOutputScalar(Tensor parameter) {
        var shape = parameter.descriptor().shape();
        if (!shape.isRanked()) return runtimeMatrixScalar(parameter);
        return shape.rank() == 1
                ? scalarFromVector(parameter, "QLinearMatMul output scale and zero point must be scalar")
                : scalarParameter(parameter);
    }

    private static Tensor runtimeMatrixScalar(Tensor parameter) {
        var one = Tensor.scalar(ScalarValue.int64(1));
        var rank = RuntimeShapeOps.extent(RuntimeShapeOps.shape(parameter), 0);
        // Use a nonempty checked shape so an all-singleton matrix cannot masquerade as a scalar.
        var width = ExtentChecks.checkedIndexZero(rank.greaterThan(one)).add(one);
        return RuntimeShapeOps.reshape(parameter, width.expandDims(0), true, Shape.of(1)).squeeze(0);
    }

    private static DataType requireMatMulScaleType(Tensor scale) {
        var descriptor = scale.descriptor();
        if (descriptor.hasLogicalFormat()) throw new IllegalArgumentException("QLinearMatMul scales require ordinary dtypes");
        return requireFloating(descriptor.dataType(), "QLinearMatMul scale");
    }

    private static EncodedDataType matrixFloat(Tensor value, Tensor zeroPoint) {
        if (!value.descriptor().hasSameElementType(zeroPoint.descriptor())) {
            throw new IllegalArgumentException("QLinearMatMul zero point must match the quantized element type");
        }
        return matrixFloat(value);
    }

    private static EncodedDataType matrixFloat(Tensor value) {
        EncodedDataType format = value.descriptor().encodedDataType().orElse(null);
        if (format == null) {
            requireByte(value);
        } else if (!requireQuantizedFloat(format)) {
            throw new IllegalArgumentException("QLinearMatMul requires FP8, int8, or uint8 values");
        }
        return format;
    }

    private static Tensor realMatrix(Tensor data, Tensor zeroPoint, EncodedDataType format, boolean left) {
        if (format == null) return cast(centerMatrix(data, zeroPoint, left), DataType.FLOAT32);
        Tensor offset = matrixParameter(cast(zeroPoint, DataType.FLOAT32), data, left);
        return matrixShape(cast(data, DataType.FLOAT32).sub(offset), data);
    }

    private static Tensor matrixQuotient(Tensor accum, Tensor a, Tensor aScale, Tensor b, Tensor bScale, Tensor scale) {
        Shape leftShape = a.descriptor().shape(), rightShape = b.descriptor().shape();
        Tensor leftScale = matrixParameter(cast(aScale, DataType.FLOAT32), a, true);
        Tensor rightScale = matrixParameter(cast(bScale, DataType.FLOAT32), b, false);
        Tensor product = accum;
        Tensor sizes = null;
        if (leftShape.isRanked() && rightShape.isRanked()) {
            if (rightShape.rank() == 1 && leftScale.descriptor().shape().rank() > 0) leftScale = leftScale.squeeze(-1);
            if (leftShape.rank() == 1 && rightScale.descriptor().shape().rank() > 1) rightScale = rightScale.squeeze(-2);
        } else {
            // Native MatMul has already removed any vector axes. Reinsert them for row/column
            // scale broadcasting, then restore the ordinary MatMul result shape.
            sizes = RuntimeShapeOps.shape(accum);
            product = promoteMatrixProduct(accum, sizes, a, b);
        }
        Tensor quotient = product.mul(leftScale.mul(rightScale).div(scale));
        return sizes == null ? matrixShape(quotient, accum) : RuntimeShapeOps.reshape(quotient, sizes, true);
    }

    private static Tensor promoteMatrixProduct(Tensor accum, Tensor sizes, Tensor a, Tensor b) {
        var one = Tensor.scalar(ScalarValue.int64(1));
        var leftVector = RuntimeShapeOps.extent(RuntimeShapeOps.shape(a), 0).equalTo(one);
        var rightVector = RuntimeShapeOps.extent(RuntimeShapeOps.shape(b), 0).equalTo(one);
        var rank = RuntimeShapeOps.extent(sizes, 0);
        var promotedRank = rank.add(leftVector.cast(DataType.INT64)).add(rightVector.cast(DataType.INT64));
        var axes = RuntimeShapeOps.iota(promotedRank);
        var row = axes.equalTo(promotedRank.sub(ScalarValue.int64(2)));
        var column = axes.equalTo(promotedRank.sub(one));
        var shiftColumn = column.logicalAnd(leftVector);
        var synthetic = row.logicalAnd(leftVector).logicalOr(column.logicalAnd(rightVector));
        var indices = Tensor.where(synthetic, rank, axes.sub(shiftColumn.cast(DataType.INT64)));
        var promoted = Tensor.concat(0, sizes, one.expandDims(0)).gather(indices, 0);
        return RuntimeShapeOps.reshape(accum, promoted, true);
    }

    private static Tensor matrixShape(Tensor value, Tensor reference) {
        // A checked parameter may broadcast but cannot change the operand or product extent.
        var shape = reference.descriptor().shape();
        return value.descriptor().shape().equals(shape) ? value
                : RuntimeShapeOps.reshape(value, RuntimeShapeOps.shape(reference), true, shape);
    }

    private static Tensor finish(Tensor quotient, Tensor zeroPoint, NarrowInteger format) {
        // At least float32 is necessary to represent uint16 bounds and the independent integer addition.
        Tensor rounded = quotient.descriptor().dataType() == DataType.FLOAT64
                ? quotient.round().cast(DataType.FLOAT32)
                : cast(quotient, DataType.FLOAT32).round();
        Tensor shifted = zeroPoint == null ? rounded : rounded.add(zeroPoint);
        return narrowCast(shifted.maximum(ScalarValue.float32(format.minValue()))
                .minimum(ScalarValue.float32(format.maxValue())), format);
    }

    private static Tensor narrowCast(Tensor input, NarrowInteger format) {
        return new TensorProducer(new IndexOperation.NarrowIntegerCast(format), List.of(input)).output(0);
    }

    private static Tensor encode(Tensor input, EncodedDataType format, boolean saturate) {
        return new TensorProducer(new IndexOperation.EncodedCast(null, format, null, saturate,
                IndexOperation.CastRounding.NEAREST), List.of(input)).output(0);
    }

    private static boolean requireQuantizedFloat(EncodedDataType format) {
        if (format == null) throw new IllegalArgumentException("Expected a quantized low float format");
        return switch (format) {
            case FLOAT8E4M3FN, FLOAT8E4M3FNUZ, FLOAT8E5M2, FLOAT8E5M2FNUZ -> true;
            case FLOAT4E2M1, FLOAT6E2M3, FLOAT6E3M2 -> false;
            default -> throw new IllegalArgumentException("Unsupported quantized low float format: " + format);
        };
    }

    private static Tensor decodeScale(Tensor scale) {
        return scale.descriptor().encodedDataType().orElse(null) == EncodedDataType.FLOAT8E8M0
                ? cast(scale, DataType.FLOAT32) : scale;
    }

    private static void requireFloatZeroPoint(Tensor zeroPoint, EncodedDataType format) {
        if (zeroPoint == null) return;
        if (zeroPoint.descriptor().encodedDataType().orElse(null) != format) {
            throw new IllegalArgumentException("Zero point must have the matching logical floating-point format");
        }
    }

    private static Tensor cast(Tensor input, DataType type) {
        var descriptor = input.descriptor();
        return descriptor.dataType() == type && !descriptor.hasLogicalFormat() ? input : input.cast(type);
    }

    private static DataType requireFloating(DataType type, String role) {
        if (type != DataType.FLOAT32 && type != DataType.FLOAT16 && type != DataType.BFLOAT16) {
            throw new IllegalArgumentException(role + " must use float32, float16, or bfloat16");
        }
        return type;
    }

    private static DataType requireDivisionType(Tensor tensor, String role) {
        var descriptor = tensor.descriptor();
        DataType type = descriptor.dataType();
        if (descriptor.hasLogicalFormat()) throw new IllegalArgumentException(role + " requires an ordinary dtype");
        return type == DataType.INT32 ? type : requireFloating(type, role);
    }

    private static void requireZeroPoint(Tensor zeroPoint, NarrowInteger format) {
        if (zeroPoint != null && zeroPoint.descriptor().narrowInteger().orElse(null) != format) {
            throw new IllegalArgumentException("Zero point must have the matching logical integer format");
        }
    }

    private static void requireSameShape(Tensor scale, Tensor zeroPoint) {
        Shape scaleShape = scale.descriptor().shape(), zeroShape = zeroPoint.descriptor().shape();
        if (!scaleShape.isRanked() || !zeroShape.isRanked() || scaleShape.rank() != zeroShape.rank()) {
            throw new IllegalArgumentException("Scale and zero point must have the same ranked shape");
        }
        for (int axis = 0; axis < scaleShape.rank(); axis++) {
            requireExtent(scaleShape.dimension(axis), zeroShape.dimension(axis), "Scale and zero point shape mismatch");
        }
    }

    private static void requireExtent(Dimension expected, Dimension actual, String message) {
        if (expected instanceof StaticDimension && actual instanceof StaticDimension && !expected.equals(actual)) {
            throw new IllegalArgumentException(message + ": expected " + expected + ", got " + actual);
        }
    }

    private static Tensor scalarParameter(Tensor parameter) {
        Shape shape = parameter.descriptor().shape();
        if (!shape.isRanked()) return null;
        if (shape.rank() == 0) return parameter;
        return shape.rank() == 1 && shape.dimension(0).equals(ONE) ? parameter.squeeze(0) : null;
    }

    private static Tensor scalarFromVector(Tensor vector, String mismatch) {
        var width = vector.descriptor().shape().dimension(0);
        requireExtent(ONE, width, mismatch);
        if (width.equals(ONE)) return vector.squeeze(0);
        return RuntimeShapeOps.reshape(vector, Tensor.full(Shape.of(0), ScalarValue.int64(0)), true, Shape.scalar());
    }

    private static Parameters parameters(Tensor data, Tensor scale, Tensor zeroPoint, DataType zeroType,
                                         int axis, int blockSize) {
        if (blockSize < 0) throw new IllegalArgumentException("Quantization block size cannot be negative");
        var input = data.descriptor().shape();
        Shape scaleShape = scale.descriptor().shape();
        if (zeroPoint != null) zeroPoint = cast(zeroPoint, zeroType);
        if (!scaleShape.isRanked() || zeroPoint != null && !zeroPoint.descriptor().shape().isRanked()) {
            if (blockSize > 0 && !scaleShape.equals(Shape.scalar()))
                return runtimeBlockedParameters(data, scale, zeroPoint, axis, blockSize);
            var vectors = runtimeParameterVectors(scale, zeroPoint);
            if (scaleShape.equals(Shape.scalar()))
                return new Parameters(scale, scalarFromVector(vectors.zeroPoint(), "Scalar quantization needs one zero point"));
            scale = vectors.scale();
            scaleShape = scale.descriptor().shape();
            zeroPoint = vectors.zeroPoint();
        }
        if (zeroPoint != null) {
            var zeroShape = zeroPoint.descriptor().shape();
            // Layout applies to the decoded arithmetic parameter, not to its packed logical lanes.
            if (scaleShape.equals(Shape.scalar()) && zeroShape.isRanked() && zeroShape.rank() == 1)
                zeroPoint = scalarFromVector(zeroPoint, "Scalar quantization needs one zero point");
            requireSameShape(scale, zeroPoint);
        }
        if (scaleShape.rank() == 0) return new Parameters(scale, zeroPoint);
        if (blockSize == 0 && scaleShape.rank() == 1 && scaleShape.dimension(0).equals(ONE)) {
            return new Parameters(scale.squeeze(0), zeroPoint == null ? null : scalarFromVector(zeroPoint, "Scalar quantization needs one zero point"));
        }
        if (blockSize == 0 && scaleShape.rank() != 1) throw new IllegalArgumentException("Per-axis scale must be a vector");
        if (!input.isRanked()) {
            if (blockSize == 0) return runtimeAxisParameters(data, scale, zeroPoint, axis);
            int rank = scaleShape.rank();
            // Blocked layout fixes the data rank to the scale rank. Check the
            // shape vector's length before interpreting any of its extents.
            var length = Tensor.full(Shape.of(1), ScalarValue.int64(rank));
            var sizes = RuntimeShapeOps.reshape(RuntimeShapeOps.shape(data), length, true, Shape.of(rank));
            data = RuntimeShapeOps.reshape(data, sizes, true);
            input = data.descriptor().shape();
        } else if (blockSize == 0 && (axis < -input.rank() || axis >= input.rank())) {
            return new Parameters(scalarFromVector(scale, "Quantization axis is outside the input rank"),
                    zeroPoint == null ? null : scalarFromVector(zeroPoint, "Scalar quantization needs one zero point"));
        }
        axis = input.normalizeAxis(axis);
        Dimension extent = input.dimension(axis);
        if (blockSize == 0) {
            requireExtent(extent, scaleShape.dimension(0), "Per-axis scale length mismatch");
            return axisParameters(data, scale, zeroPoint, axis);
        }
        if (input.rank() != scaleShape.rank()) {
            throw new IllegalArgumentException("Blocked scale must have the same rank as the input");
        }
        var dimensions = input.dimensions().toArray(Dimension[]::new);
        dimensions[axis] = DimensionExpressions.ceilingDivide(extent, blockSize);
        var target = Shape.ofDimensions(dimensions);
        if (!scaleShape.equals(target) || zeroPoint != null && !zeroPoint.descriptor().shape().equals(target)) {
            var checks = new ExtentChecks(Dimension::equals);
            var sizes = new Tensor[input.rank()];
            for (int i = 0; i < sizes.length; i++) {
                sizes[i] = i == axis ? blockCount(data, axis, blockSize, dimensions[axis]) : RuntimeShapeOps.extent(data, i);
                checks.match(scale, i, dimensions[i], sizes[i], "Blocked scale shape mismatch at axis " + i);
                if (zeroPoint != null)
                    checks.match(zeroPoint, i, dimensions[i], sizes[i], "Blocked zero point shape mismatch at axis " + i);
            }
            var actual = Tensor.stack(0, sizes);
            scale = ExtentChecks.checkedView(scale, target, actual, checks.checkedZero());
            if (zeroPoint != null) zeroPoint = ExtentChecks.checkedView(zeroPoint, target, actual, null);
        }
        if (blockSize == 1 || extent.equals(ZERO)) return new Parameters(scale, zeroPoint);
        // Gathering at floor(coordinate / blockSize) covers the partial final block without padding.
        Tensor coordinates = extent.isStatic() ? Tensor.iota(Shape.ofDimensions(extent), 0, DataType.INT64)
                : RuntimeShapeOps.iota(RuntimeShapeOps.extent(data, axis), Shape.ofDimensions(extent));
        Tensor indices = blockIndices(coordinates, blockSize);
        return new Parameters(scale.gather(indices, axis), zeroPoint == null ? null : zeroPoint.gather(indices, axis));
    }

    private static Parameters runtimeBlockedParameters(Tensor data, Tensor scale, Tensor zeroPoint, int axis, int blockSize) {
        var input = data.descriptor().shape();
        var extents = RuntimeShapeOps.shape(data);
        var rank = RuntimeShapeOps.extent(extents, 0);
        var position = Tensor.scalar(ScalarValue.int64(axis));
        if (axis < 0) position = rank.add(position);
        var width = RuntimeShapeOps.extent(data, axis);
        var axes = RuntimeShapeOps.iota(rank, extents.descriptor().shape());
        var expected = Tensor.where(axes.equalTo(position), blockCount(width, blockSize), extents);
        var target = Shape.unranked();
        Shape indexShape = null;
        if (input.isRanked()) {
            int normalized = input.normalizeAxis(axis);
            var dimensions = input.dimensions().toArray(Dimension[]::new);
            indexShape = Shape.ofDimensions(dimensions[normalized]);
            dimensions[normalized] = DimensionExpressions.ceilingDivide(dimensions[normalized], blockSize);
            target = Shape.ofDimensions(dimensions);
        }
        var length = rank.expandDims(0);
        scale = runtimeBlockedParameter(scale, length, expected, target);
        if (zeroPoint != null) zeroPoint = runtimeBlockedParameter(zeroPoint, length, expected, target);
        if (blockSize == 1) return new Parameters(scale, zeroPoint);
        var coordinates = indexShape == null ? RuntimeShapeOps.iota(width) : RuntimeShapeOps.iota(width, indexShape);
        var indices = blockIndices(coordinates, blockSize);
        return new Parameters(scale.gather(indices, axis), zeroPoint == null ? null : zeroPoint.gather(indices, axis));
    }

    private static Tensor runtimeBlockedParameter(Tensor parameter, Tensor length, Tensor expected, Shape target) {
        // Reshaping the shape vector checks its length before comparing extents.
        var sizes = RuntimeShapeOps.reshape(RuntimeShapeOps.shape(parameter), length, true, expected.descriptor().shape());
        var mismatch = sizes.notEqualTo(expected).cast(DataType.INT64).sum(0)
                .notEqualTo(Tensor.scalar(ScalarValue.int64(0)));
        return ExtentChecks.checkedView(parameter, target, expected, ExtentChecks.checkedIndexZero(mismatch));
    }

    /** Normalize a runtime scalar or vector to the existing per-axis path, without flattening other ranks. */
    private static Parameters runtimeParameterVectors(Tensor scale, Tensor zeroPoint) {
        var declared = scale.descriptor().shape();
        if (declared.isRanked() && declared.rank() > 1)
            throw new IllegalArgumentException("Per-axis scale must be a vector");
        var sizes = RuntimeShapeOps.shape(scale);
        var rank = RuntimeShapeOps.extent(sizes, 0);
        var one = Tensor.scalar(ScalarValue.int64(1));
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var checks = new ExtentChecks(Dimension::equals);
        if (!declared.isRanked()) checks.reject(rank.greaterThan(one));
        if (zeroPoint != null) {
            var zeroRank = RuntimeShapeOps.extent(RuntimeShapeOps.shape(zeroPoint), 0);
            var scalarWithVector = rank.equalTo(zero).logicalAnd(zeroRank.equalTo(one));
            checks.reject(rank.notEqualTo(zeroRank).logicalAnd(scalarWithVector.logicalNot()));
        }
        var width = sizes.prod(0).expandDims(0);
        var guard = checks.checkedZero();
        if (guard != null) width = width.add(guard);
        var vector = RuntimeShapeOps.reshape(scale, width, true);
        // Reshaping to the same width also checks the zero point's element count.
        return new Parameters(vector, zeroPoint == null ? null
                : RuntimeShapeOps.reshape(zeroPoint, width, true, vector.descriptor().shape()));
    }

    private static Parameters axisParameters(Tensor data, Tensor scale, Tensor zeroPoint, int axis) {
        var input = data.descriptor().shape();
        var source = scale.descriptor().shape();
        var target = Shape.ofDimensions(input.dimension(axis));
        if (!source.equals(target) || zeroPoint != null && !zeroPoint.descriptor().shape().equals(source)) {
            var checks = new ExtentChecks(Dimension::equals);
            var width = RuntimeShapeOps.extent(scale, 0);
            if (!source.equals(target)) {
                // A runtime singleton is still the accepted per-tensor vector.
                // Otherwise the direction is scale -> data, not an ONNX Expand
                // that could instead enlarge a length-one input axis.
                var singleton = Tensor.scalar(ScalarValue.int64(1));
                checks.reject(width.notEqualTo(singleton).logicalAnd(width.notEqualTo(RuntimeShapeOps.extent(data, axis))));
            }
            if (zeroPoint != null)
                checks.match(zeroPoint, 0, source.dimension(0), width, "Scale and zero point shape mismatch");
            var sizes = width.expandDims(0);
            scale = ExtentChecks.checkedView(scale, source, sizes, checks.checkedZero());
            if (zeroPoint != null) zeroPoint = ExtentChecks.checkedView(zeroPoint, source, sizes, null);
            if (!source.equals(target)) {
                scale = scale.expand(target);
                if (zeroPoint != null) zeroPoint = zeroPoint.expand(target);
            }
        }
        return new Parameters(alignAxis(scale, input.rank(), axis),
                zeroPoint == null ? null : alignAxis(zeroPoint, input.rank(), axis));
    }

    private static Parameters runtimeAxisParameters(Tensor data, Tensor scale, Tensor zeroPoint, int axis) {
        var dimensions = RuntimeShapeOps.shape(data);
        var rank = RuntimeShapeOps.extent(dimensions, 0);
        var one = Tensor.scalar(ScalarValue.int64(1));
        var width = RuntimeShapeOps.extent(scale, 0);
        var scalar = width.equalTo(one);
        var position = axis < 0 ? rank.add(ScalarValue.int64(axis)) : Tensor.scalar(ScalarValue.int64(axis));
        var inBounds = position.greaterOrEqual(Tensor.scalar(ScalarValue.int64(0))).logicalAnd(position.lessThan(rank));
        // The sentinel avoids reading an extent from a scalar or invalid axis.
        var index = Tensor.where(inBounds.logicalAnd(scalar.logicalNot()), position, rank);
        var expected = Tensor.concat(0, dimensions, one.expandDims(0)).gather(index, 0);
        var checks = new ExtentChecks(Dimension::equals);
        checks.reject(scalar.logicalNot().logicalAnd(inBounds.logicalNot().logicalOr(width.notEqualTo(expected))));
        var source = scale.descriptor().shape();
        if (zeroPoint != null)
            checks.match(zeroPoint, 0, source.dimension(0), width, "Scale and zero point shape mismatch");
        scale = ExtentChecks.checkedView(scale, source, width.expandDims(0), checks.checkedZero());
        var sizes = Tensor.where(RuntimeShapeOps.iota(rank).equalTo(position), width, one);
        return new Parameters(RuntimeShapeOps.reshape(scale, sizes, true),
                zeroPoint == null ? null : RuntimeShapeOps.reshape(zeroPoint, sizes, true));
    }

    private static Tensor blockCount(Tensor data, int axis, int size, Dimension expected) {
        var fixed = expected.staticSize();
        if (fixed.isPresent()) return Tensor.scalar(ScalarValue.int64(fixed.getAsLong()));
        return blockCount(RuntimeShapeOps.extent(data, axis), size);
    }

    private static Tensor blockCount(Tensor extent, int size) {
        if (size == 1) return extent;
        var quotient = new TensorProducer(new ElementwiseOperation.PositiveIntDivide(size), List.of(extent)).output(0);
        // quotient * size <= extent; this ceil division cannot overflow near Long.MAX_VALUE.
        return quotient.add(extent.notEqualTo(quotient.mul(ScalarValue.int64(size))).cast(DataType.INT64));
    }

    private static Tensor blockIndices(Tensor coordinates, int size) {
        return new TensorProducer(new ElementwiseOperation.PositiveIntDivide(size), List.of(coordinates)).output(0);
    }

    private static Tensor alignAxis(Tensor vector, int rank, int axis) {
        if (axis == rank - 1) return vector;
        Dimension[] dimensions = new Dimension[rank - axis];
        Arrays.fill(dimensions, ONE);
        dimensions[0] = vector.descriptor().shape().dimension(0);
        return vector.reshape(Shape.ofDimensions(dimensions));
    }

    private static NarrowInteger requireByte(Tensor tensor) {
        NarrowInteger format = tensor.descriptor().narrowInteger().orElse(null);
        if (format != NarrowInteger.INT8 && format != NarrowInteger.UINT8) {
            throw new IllegalArgumentException("Quantized matmul requires int8 or uint8 values");
        }
        return format;
    }

    private static Tensor centerMatrix(Tensor matrix, Tensor zeroPoint, boolean left) {
        requireZeroPoint(zeroPoint, requireByte(matrix));
        Tensor values = cast(matrix, DataType.INT32);
        return zeroPoint == null ? values
                : matrixShape(values.sub(matrixParameter(cast(zeroPoint, DataType.INT32), matrix, left)), matrix);
    }

    private static Tensor matrixParameter(Tensor parameter, Tensor operand, boolean left) {
        Tensor scalar = scalarParameter(parameter);
        if (scalar != null) return scalar;
        Shape shape = parameter.descriptor().shape();
        var matrix = operand.descriptor().shape();
        if (matrix.isRanked() && matrix.rank() == 1) {
            if (!shape.isRanked()) return runtimeMatrixScalar(parameter);
            if (shape.rank() == 1)
                return scalarFromVector(parameter, "Quantized matmul vector operand requires a scalar parameter");
        }
        if (matrix.isRanked() && (matrix.rank() == 0 || shape.isRanked() && shape.rank() > matrix.rank())) {
            throw new IllegalArgumentException("Invalid quantized matmul row or column parameter rank");
        }
        if (!shape.isRanked() || !matrix.isRanked()) return runtimeMatrixParameter(parameter, operand, left);
        if (shape.rank() == 1 && left) {
            parameter = parameter.expandDims(-1);
            shape = parameter.descriptor().shape();
        }
        int offset = matrix.rank() - shape.rank();
        int contract = matrix.rank() - (left ? 1 : 2);
        ExtentChecks checks = null;
        Shape refined = shape;
        for (int axis = 0; axis < shape.rank(); axis++) {
            var dimension = shape.dimension(axis);
            if (dimension.equals(ONE)) continue;
            int sourceAxis = offset + axis;
            boolean contracted = sourceAxis == contract;
            var expected = contracted ? ONE : matrix.dimension(sourceAxis);
            if (dimension.equals(expected)) continue;
            String message = contracted ? "Quantized matmul parameters must be constant along the contracted axis"
                    : "Quantized matmul parameter shape mismatch";
            requireExtent(expected, dimension, message);
            if (checks == null) checks = new ExtentChecks(Dimension::equals);
            var actual = RuntimeShapeOps.extent(parameter, axis);
            var one = Tensor.scalar(ScalarValue.int64(1));
            checks.reject(contracted ? actual.notEqualTo(one)
                    : actual.notEqualTo(one).logicalAnd(actual.notEqualTo(RuntimeShapeOps.extent(operand, sourceAxis))));
            if (contracted) {
                var dimensions = shape.dimensions().toArray(Dimension[]::new);
                dimensions[axis] = ONE;
                refined = Shape.ofDimensions(dimensions);
            }
        }
        return checks == null ? parameter : ExtentChecks.checkedView(parameter, refined, RuntimeShapeOps.shape(parameter), checks.checkedZero());
    }

    private static Tensor runtimeMatrixParameter(Tensor parameter, Tensor operand, boolean left) {
        var source = RuntimeShapeOps.shape(parameter);
        var target = RuntimeShapeOps.shape(operand);
        var sourceRank = RuntimeShapeOps.extent(source, 0);
        var rank = RuntimeShapeOps.extent(target, 0);
        var axes = RuntimeShapeOps.iota(rank, target.descriptor().shape());
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var one = Tensor.scalar(ScalarValue.int64(1));
        var indices = axes.add(sourceRank).sub(rank);
        if (left) {
            // A left parameter of rank one names rows, except on a vector where it must be scalar.
            var row = sourceRank.equalTo(one).logicalAnd(rank.greaterThan(one));
            indices = indices.add(row.cast(DataType.INT64));
        }
        var inBounds = indices.greaterOrEqual(zero).logicalAnd(indices.lessThan(sourceRank));
        var aligned = Tensor.concat(0, source, one.expandDims(0))
                .gather(Tensor.where(inBounds, indices, sourceRank), 0);
        var contract = rank.sub(ScalarValue.int64(left ? 1 : 2)).maximum(zero);
        var invalid = aligned.notEqualTo(one).logicalAnd(axes.equalTo(contract).logicalOr(aligned.notEqualTo(target)))
                .any(0).logicalOr(sourceRank.greaterThan(rank)).logicalOr(rank.lessThan(one));
        var matrix = operand.descriptor().shape();
        var view = Shape.unranked();
        if (matrix.isRanked()) {
            // With a known operand rank, keep the contracted dimension statically squeezable.
            var dimensions = new Dimension[matrix.rank()];
            int contracted = matrix.rank() - (left ? 1 : 2);
            Arrays.setAll(dimensions, axis -> axis == contracted ? ONE : DimensionExpressions.unknown(0, Optional.empty()));
            view = Shape.ofDimensions(dimensions);
        }
        return ExtentChecks.checkedView(parameter, view, aligned, ExtentChecks.checkedIndexZero(invalid));
    }

    private record Parameters(Tensor scale, Tensor zeroPoint) {}
}
