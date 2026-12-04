package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.CastRounding;
import io.github.pho001.synaptik.tensor.ops.QuantizationOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.xla.XlaBackend;
import org.junit.jupiter.api.Test;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

import static io.github.pho001.synaptik.tensor.dtype.EncodedDataType.*;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LowFloatExecutionTest {
    @Test
    void signedFormatsKeepExactMidpointsZerosAndSpecialCodes() {
        Shape shape = Shape.of(11);
        Tensor input = Tensor.input(DataType.FLOAT64, shape);
        record Format(EncodedDataType type, int[] codes, int positiveMax, double max, int overflow, int negativeOverflow) {}
        var formats = List.of(
                new Format(FLOAT8E4M3FN, new int[]{0, 128, 128, 56, 57, 58, 127}, 126, 448, 127, 255),
                new Format(FLOAT8E4M3FNUZ, new int[]{0, 0, 0, 64, 65, 66, 128}, 127, 240, 128, 128),
                new Format(FLOAT8E5M2, new int[]{0, 128, 129, 60, 60, 61, 126}, 123, 57344, 124, 252),
                new Format(FLOAT8E5M2FNUZ, new int[]{0, 0, 130, 64, 64, 65, 128}, 127, 57344, 128, 128),
                new Format(FLOAT4E2M1, new int[]{0, 8, 8, 2, 2, 2, 8}, 7, 6, 7, 15),
                new Format(FLOAT6E2M3, new int[]{0, 32, 32, 8, 9, 10, 32}, 31, 7.5, 31, 63),
                new Format(FLOAT6E3M2, new int[]{0, 32, 32, 12, 12, 13, 32}, 31, 28, 31, 63));
        var outputs = new ArrayList<Tensor>();
        for (var format : formats) {
            Tensor saturated = encode(input, format.type, true, CastRounding.NEAREST);
            outputs.add(saturated);
            outputs.add(encode(input, format.type, false, CastRounding.NEAREST));
            outputs.add(saturated.cast(DataType.FLOAT64));
        }
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(outputs, Map.of(input, HostValue.doubles(shape,
                    0, -0.0, -0x1p-16, 1.0625, Math.nextUp(1.0625), 1.1875,
                    1e6, -1e6, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY, Double.NaN)));
            for (int i = 0; i < formats.size(); i++) {
                var f = formats.get(i);
                int[] sat = results.get(i * 3).toIntArray(), unsat = results.get(i * 3 + 1).toIntArray();
                double[] decoded = results.get(i * 3 + 2).toDoubleArray();
                int negativeMax = f.positiveMax | (1 << (f.type.bitWidth() - 1));
                assertArrayEquals(codes(f.codes, f.positiveMax, negativeMax), sat, f.type.name());
                assertArrayEquals(codes(f.codes, f.overflow, f.negativeOverflow), unsat, f.type.name());
                assertEquals(f.max, decoded[6]);
                assertEquals(-f.max, decoded[7]);
                assertEquals(f.codes[1] == 0 ? 0L : Long.MIN_VALUE, Double.doubleToRawLongBits(decoded[1]));
                if (f.type.bitWidth() == 8) assertTrue(Double.isNaN(decoded[10]), f.type.name());
                else assertEquals(Long.MIN_VALUE, Double.doubleToRawLongBits(decoded[10]), f.type.name());
            }
        }
    }

    @Test
    void e8m0RoundingUsesMagnitudeAndSaturatesOnlyFiniteOverflow() {
        Shape shape = Shape.of(13);
        Tensor input = Tensor.input(DataType.FLOAT64, shape);
        Tensor up = encode(input, FLOAT8E8M0, false, CastRounding.UP);
        Tensor down = encode(input, FLOAT8E8M0, false, CastRounding.DOWN);
        Tensor nearest = encode(input, FLOAT8E8M0, false, CastRounding.NEAREST);
        Tensor saturate = encode(input, FLOAT8E8M0, true, CastRounding.UP);
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(List.of(up, down, nearest, saturate, nearest.cast(DataType.FLOAT64)),
                    Map.of(input, HostValue.doubles(shape, -0.0, 0, -1, -1.25, 1.5, Math.nextDown(1.5),
                            0x1p127, Math.nextUp(0x1p127), 0x1p128, Double.POSITIVE_INFINITY, Double.NaN,
                            0x1p-127, Math.nextUp(0x1p-127))));
            assertArrayEquals(new int[]{0, 0, 127, 128, 128, 128, 254, 255, 255, 255, 255, 0, 1}, results.get(0).toIntArray());
            assertArrayEquals(new int[]{0, 0, 127, 127, 127, 127, 254, 254, 255, 255, 255, 0, 0}, results.get(1).toIntArray());
            assertArrayEquals(new int[]{0, 0, 127, 127, 128, 127, 254, 254, 255, 255, 255, 0, 0}, results.get(2).toIntArray());
            assertArrayEquals(new int[]{0, 0, 127, 128, 128, 128, 254, 254, 254, 255, 255, 0, 1}, results.get(3).toIntArray());
            assertArrayEquals(new double[]{0x1p-127, 0x1p-127, 1, 1, 2, 1, 0x1p127, 0x1p127,
                    Double.NaN, Double.NaN, Double.NaN, 0x1p-127, 0x1p-127}, results.get(4).toDoubleArray());
        }
    }

    @Test
    void quantizationUsesLowFloatZeroPointsDecodedScalesAndRequestedPrecision() {
        Shape dataShape = Shape.of(5), blockShape = Shape.of(3);
        Tensor data = Tensor.input(DataType.FLOAT32, dataShape);
        Tensor scaleValues = Tensor.input(DataType.FLOAT32, blockShape);
        Tensor zeroValues = Tensor.input(DataType.FLOAT32, blockShape);
        Tensor scale = encode(scaleValues, FLOAT8E8M0, true, CastRounding.UP);
        Tensor zero = encode(zeroValues, FLOAT4E2M1, true, CastRounding.NEAREST);
        Tensor quantized = QuantizationOps.quantizeLowFloat(data, scale, zero, FLOAT4E2M1, -1, 2, null, true);
        Tensor dequantized = QuantizationOps.dequantizeLowFloat(quantized, scale, zero, -1, 2, null);
        assertEquals(new TensorDescriptor(FLOAT4E2M1, dataShape), quantized.descriptor());
        assertEquals(new TensorDescriptor(DataType.FLOAT32, dataShape), dequantized.descriptor());

        Tensor halfScale = Tensor.scalar(ScalarValue.float16(1));
        Tensor half = QuantizationOps.quantizeLowFloat(scalar(1.0626f), halfScale, null, FLOAT8E4M3FN, 0, 0, null, true);
        Tensor single = QuantizationOps.quantizeLowFloat(scalar(1.0626f), halfScale, null, FLOAT8E4M3FN, 0, 0, DataType.FLOAT32, true);
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(List.of(quantized, dequantized, half, single), Map.of(
                    data, HostValue.floats(dataShape, 2, 4, 8, 16, 16),
                    scaleValues, HostValue.floats(blockShape, 2, 4, 8),
                    zeroValues, HostValue.floats(blockShape, 1, -1, .5f)));
            assertArrayEquals(new int[]{4, 5, 2, 5, 4}, results.get(0).toIntArray());
            assertArrayEquals(new float[]{2, 4, 8, 16, 12}, results.get(1).toFloatArray());
            assertArrayEquals(new int[]{56}, results.get(2).toIntArray());
            assertArrayEquals(new int[]{57}, results.get(3).toIntArray());
        }
    }

    @Test
    void matrixProductsCanMixIntegerAndFp8OperandsAndResults() {
        Shape left = Shape.of(1, 2), right = Shape.of(2, 1);
        Tensor values = Tensor.input(DataType.FLOAT32, left);
        Tensor integers = Tensor.input(DataType.INT32, right);
        Tensor leftFloat = encode(values, FLOAT8E4M3FN, true, CastRounding.NEAREST);
        Tensor rightByte = narrow(integers, NarrowInteger.INT8);
        Tensor leftFloatZero = encode(scalar(0), FLOAT8E4M3FN, true, CastRounding.NEAREST);
        Tensor rightZero = narrow(Tensor.scalar(ScalarValue.int32(3)), NarrowInteger.INT8);
        Tensor outputFloatZero = encode(scalar(0), FLOAT8E5M2, true, CastRounding.NEAREST);
        Tensor outputByteZero = narrow(Tensor.scalar(ScalarValue.int32(3)), NarrowInteger.UINT8);
        Tensor scale = scalar(.5f);
        Tensor fp8 = QuantizationOps.qLinearLowFloatMatMul(leftFloat, scale, leftFloatZero, rightByte, scale, rightZero,
                scale, outputFloatZero);
        Tensor byteOutput = QuantizationOps.qLinearLowFloatMatMul(leftFloat, scale, leftFloatZero, rightByte, scale, rightZero,
                scale, outputByteZero);
        Tensor leftByte = narrow(values.mul(ScalarValue.float32(2)).cast(DataType.INT32), NarrowInteger.UINT8);
        Tensor leftByteZero = narrow(Tensor.scalar(ScalarValue.int32(0)), NarrowInteger.UINT8);
        Tensor fp8FromBytes = QuantizationOps.qLinearLowFloatMatMul(leftByte, scale, leftByteZero, rightByte, scale,
                rightZero, scale, outputFloatZero);
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(List.of(fp8, byteOutput, fp8FromBytes), Map.of(
                    values, HostValue.floats(left, .5f, 1.5f), integers, HostValue.ints(right, 5, 9)));
            assertArrayEquals(new int[]{0x45}, results.get(0).toIntArray());
            assertArrayEquals(new int[]{8}, results.get(1).toIntArray());
            assertArrayEquals(new int[]{0x49}, results.get(2).toIntArray());
        }
    }

    private static int[] codes(int[] base, int high, int low) {
        return new int[]{base[0], base[1], base[2], base[3], base[4], base[5], high, low, high, low, base[6]};
    }

    private static Tensor scalar(float value) {
        return Tensor.scalar(ScalarValue.float32(value));
    }

    private static Tensor encode(Tensor x, EncodedDataType type, boolean saturate, CastRounding rounding) {
        return new TensorProducer(new IndexOperation.EncodedCast(null, type, null, saturate, rounding), List.of(x)).output(0);
    }

    private static Tensor narrow(Tensor x, NarrowInteger format) {
        return new TensorProducer(new IndexOperation.NarrowIntegerCast(format), List.of(x)).output(0);
    }
}
