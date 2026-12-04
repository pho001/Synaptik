package io.github.pho001.synaptik.xla.internal;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class PjrtClientTest {
    @Test
    void executesStrictDoubleArithmeticNonfiniteValuesAndPredicateBytes() {
        String module = """
                module {
                  func.func public @main(%a: tensor<4xf64>, %b: tensor<4xf64>) -> (tensor<4xf64>, tensor<4xi1>, tensor<4xf32>) {
                    %sum = stablehlo.add %a, %b : tensor<4xf64>
                    %eq = stablehlo.compare EQ, %a, %a, FLOAT : (tensor<4xf64>, tensor<4xf64>) -> tensor<4xi1>
                    %narrow = stablehlo.convert %sum : (tensor<4xf64>) -> tensor<4xf32>
                    return %sum, %eq, %narrow : tensor<4xf64>, tensor<4xi1>, tensor<4xf32>
                  }
                }
                """;
        var f64 = new TensorDescriptor(DataType.FLOAT64, Shape.of(4));
        var f32 = new TensorDescriptor(DataType.FLOAT32, Shape.of(4));
        var bool = new TensorDescriptor(DataType.BOOL, Shape.of(4));
        double precise = 0x1.0000000000001p40;
        byte[] left = doubles(precise, Double.NaN, Double.POSITIVE_INFINITY, -0.0);
        byte[] right = doubles(0, 0, Double.NEGATIVE_INFINITY, -0.0);
        byte[] original = left.clone();
        var result = PjrtClient.execute(module, List.of(f64, f64), List.of(f64, bool, f32), List.of(left, right));
        var sum = nativeBuffer(result.get(0));
        assertEquals(precise, sum.getDouble());
        assertTrue(Double.isNaN(sum.getDouble()));
        assertTrue(Double.isNaN(sum.getDouble()));
        assertEquals(Double.doubleToRawLongBits(-0.0), sum.getLong());
        assertArrayEquals(new byte[]{1, 0, 1, 1}, result.get(1));
        var narrow = nativeBuffer(result.get(2));
        assertEquals((float) precise, narrow.getFloat());
        assertTrue(Float.isNaN(narrow.getFloat()));
        assertTrue(Float.isNaN(narrow.getFloat()));
        assertEquals(Float.floatToRawIntBits(-0.0f), narrow.getInt());
        assertArrayEquals(original, left, "Caller-owned host input must never be donated or mutated");
    }

    @Test
    void preservesExplicitBfloatRoundingBoundary() {
        String module = """
                module {
                  func.func public @main(%a: tensor<2xf32>) -> tensor<2xf32> {
                    %narrow = stablehlo.convert %a : (tensor<2xf32>) -> tensor<2xbf16>
                    %wide = stablehlo.convert %narrow : (tensor<2xbf16>) -> tensor<2xf32>
                    return %wide : tensor<2xf32>
                  }
                }
                """;
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        byte[] input = ByteBuffer.allocate(8).order(ByteOrder.nativeOrder())
                .putFloat(1.00390625f).putFloat(1.01171875f).array();
        var output = nativeBuffer(PjrtClient.execute(module, List.of(descriptor), List.of(descriptor), List.of(input)).get(0));
        assertEquals(1.0f, output.getFloat());
        assertEquals(1.015625f, output.getFloat());
    }

    @Test
    void executesTypedNegationAcrossEveryFrontendDtype() {
        for (var dtype : DataType.values()) {
            String element = switch (dtype) {
                case FLOAT64 -> "f64";
                case FLOAT32 -> "f32";
                case BFLOAT16 -> "bf16";
                case FLOAT16 -> "f16";
                case FLOAT8_E4M3 -> "f8E4M3FN";
                case FLOAT8_E5M2 -> "f8E5M2";
                case INT32 -> "i32";
                case INT64 -> "i64";
                case BOOL -> "i1";
            };
            String type = "tensor<2x" + element + ">";
            String operation = dtype == DataType.BOOL ? "not" : "negate";
            String module = "module { func.func public @main(%a: " + type + ") -> " + type
                    + " { %v = stablehlo." + operation + " %a : " + type + " return %v : " + type + " } }";
            var descriptor = new TensorDescriptor(dtype, Shape.of(2));
            var input = new byte[2 * dtype.bitWidth() / 8];
            var expected = new byte[input.length];
            if (dtype == DataType.BOOL) {
                input[1] = 1; expected[0] = 1;
            } else if (dtype == DataType.INT32) {
                nativeBuffer(input).putInt(1).putInt(-2);
                nativeBuffer(expected).putInt(-1).putInt(2);
            } else if (dtype == DataType.INT64) {
                nativeBuffer(input).putLong(1).putLong(-2);
                nativeBuffer(expected).putLong(-1).putLong(2);
            } else {
                int width = dtype.bitWidth() / 8;
                int signByte = ByteOrder.nativeOrder() == ByteOrder.LITTLE_ENDIAN ? width - 1 : 0;
                input[width + signByte] = (byte) 0x80;
                expected[signByte] = (byte) 0x80;
            }
            assertArrayEquals(expected, PjrtClient.execute(module, List.of(descriptor), List.of(descriptor),
                    List.of(input)).get(0), dtype.name());
        }
    }

    @Test
    void readsTransposedResultsInRowMajorHostOrder() {
        String module = """
                module {
                  func.func public @main(%a: tensor<2x3xi32>) -> tensor<3x2xi32> {
                    %t = stablehlo.transpose %a, dims = [1, 0] : (tensor<2x3xi32>) -> tensor<3x2xi32>
                    return %t : tensor<3x2xi32>
                  }
                }
                """;
        var input = new TensorDescriptor(DataType.INT32, Shape.of(2, 3));
        var output = new TensorDescriptor(DataType.INT32, Shape.of(3, 2));
        var bytes = ByteBuffer.allocate(24).order(ByteOrder.nativeOrder());
        for (int i = 1; i <= 6; i++) bytes.putInt(i);
        var actual = nativeBuffer(PjrtClient.execute(module, List.of(input), List.of(output), List.of(bytes.array())).get(0));
        for (int value : new int[]{1, 4, 2, 5, 3, 6}) assertEquals(value, actual.getInt());
    }

    @Test
    void rejectsInvalidMlirThroughTheNativeCompilerAndCanCompileAfterFailure() {
        assertThrows(IllegalArgumentException.class, () -> PjrtClient.verify("""
                module {
                  func.func public @main(%a: tensor<2xf32>) -> tensor<3xf32> {
                    return %a : tensor<2xf32>
                  }
                }
                """));
        String valid = "module { func.func public @main(%a: tensor<f64>) -> tensor<f64> {"
                + " %two = stablehlo.constant dense<2.0> : tensor<f64>"
                + " %v = stablehlo.multiply %a, %two : tensor<f64> return %v : tensor<f64> } }";
        var scalar = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        assertEquals(42.0, nativeBuffer(PjrtClient.execute(valid, List.of(scalar), List.of(scalar),
                List.of(doubles(21))).getFirst()).getDouble());
    }

    @Test
    void handlesEmptyAndScalarTransfersAndChecksDeclaredSizes() {
        for (var shape : List.of(Shape.scalar(), Shape.of(0))) {
            String type = shape.rank() == 0 ? "tensor<i64>" : "tensor<0xi64>";
            String module = "module { func.func public @main(%a: " + type + ") -> " + type
                    + " { %v = stablehlo.negate %a : " + type + " return %v : " + type + " } }";
            var descriptor = new TensorDescriptor(DataType.INT64, shape);
            byte[] bytes = shape.rank() == 0 ? nativeBuffer(new byte[8]).putLong(Long.MIN_VALUE + 1).array() : new byte[0];
            byte[] result = PjrtClient.execute(module, List.of(descriptor), List.of(descriptor), List.of(bytes)).getFirst();
            if (shape.rank() == 0) assertEquals(Long.MAX_VALUE, nativeBuffer(result).getLong());
            else assertArrayEquals(new byte[0], result);
        }
        var scalar = new TensorDescriptor(DataType.INT64, Shape.scalar());
        String valid = "module { func.func public @main(%a: tensor<i64>) -> tensor<i64> {"
                + " %v = stablehlo.negate %a : tensor<i64> return %v : tensor<i64> } }";
        assertThrows(IllegalArgumentException.class, () -> PjrtClient.execute(valid, List.of(scalar),
                List.of(scalar), List.of(new byte[16])));
    }

    @Test
    void executesFiniteDoubleArithmeticReductionDotAndConvolution() {
        String module = """
                module {
                  func.func public @main(%a: tensor<2xf64>, %b: tensor<2xf64>) -> (tensor<2xf64>, tensor<f64>, tensor<f64>, tensor<1x1x1xf64>) {
                    %product = stablehlo.multiply %a, %b : tensor<2xf64>
                    %zero = stablehlo.constant dense<0.0> : tensor<f64>
                    %sum = "stablehlo.reduce"(%product, %zero) ({
                    ^bb0(%x: tensor<f64>, %y: tensor<f64>):
                      %z = stablehlo.add %x, %y : tensor<f64>
                      stablehlo.return %z : tensor<f64>
                    }) {dimensions = array<i64: 0>} : (tensor<2xf64>, tensor<f64>) -> tensor<f64>
                    %dot = "stablehlo.dot_general"(%a, %b) {
                      dot_dimension_numbers = #stablehlo.dot<lhs_contracting_dimensions = [0], rhs_contracting_dimensions = [0]>,
                      precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
                    } : (tensor<2xf64>, tensor<2xf64>) -> tensor<f64>
                    %lhs = stablehlo.reshape %a : (tensor<2xf64>) -> tensor<1x1x2xf64>
                    %rhs = stablehlo.reshape %b : (tensor<2xf64>) -> tensor<1x1x2xf64>
                    %conv = "stablehlo.convolution"(%lhs, %rhs) {
                      dimension_numbers = #stablehlo.conv<[b, f, 0]x[o, i, 0]->[b, f, 0]>,
                      window_strides = array<i64: 1>, padding = dense<0> : tensor<1x2xi64>,
                      lhs_dilation = array<i64: 1>, rhs_dilation = array<i64: 1>,
                      window_reversal = array<i1: false>,
                      batch_group_count = 1 : i64, feature_group_count = 1 : i64,
                      precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]
                    } : (tensor<1x1x2xf64>, tensor<1x1x2xf64>) -> tensor<1x1x1xf64>
                    return %product, %sum, %dot, %conv : tensor<2xf64>, tensor<f64>, tensor<f64>, tensor<1x1x1xf64>
                  }
                }
                """;
        var vector = new TensorDescriptor(DataType.FLOAT64, Shape.of(2));
        var scalar = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var convolution = new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 1, 1));
        var result = PjrtClient.execute(module, List.of(vector, vector),
                List.of(vector, scalar, scalar, convolution),
                List.of(doubles(1.25, -3.0), doubles(2.0, 0.5)));
        var product = nativeBuffer(result.get(0));
        assertEquals(2.5, product.getDouble());
        assertEquals(-1.5, product.getDouble());
        for (int i = 1; i < result.size(); i++) {
            assertEquals(1.0, nativeBuffer(result.get(i)).getDouble());
        }
    }

    private static ByteBuffer nativeBuffer(byte[] bytes) { return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()); }

    private static byte[] doubles(double... values) {
        var bytes = ByteBuffer.allocate(values.length * Double.BYTES).order(ByteOrder.nativeOrder());
        for (double value : values) bytes.putDouble(value);
        return bytes.array();
    }
}
