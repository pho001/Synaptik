package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TrigonometricLoweringTest {
    @Test
    void nativeFloat64AndFloat32ValuesAndWeightedHigherDerivativesMatchTheAnalyticFunctions() {
        for (DataType type : List.of(DataType.FLOAT64, DataType.FLOAT32)) {
            double[] points = {-10000, -Math.PI, -Math.PI / 2, -0.25, -0.0, 0.0,
                    0.25, Math.PI / 2 + 1e-10, Math.PI, 10000};
            Tensor x = Tensor.input(type, Shape.of(2, 5));
            Tensor seed = Tensor.input(type, x.descriptor().shape());
            Tensor sine = x.sin(), cosine = x.cos();
            Tensor sineGradient = sine.mul(seed).sum().backward().get(x);
            Tensor cosineGradient = cosine.mul(seed).sum().backward().get(x);
            List<Tensor> outputs = List.of(sine, cosine, sineGradient, cosineGradient,
                    sineGradient.sum().backward().get(x), cosineGradient.sum().backward().get(x));
            StableHloModule module = lower(List.of(x, seed), outputs);
            assertTrue(module.text().contains("stablehlo.sine"));
            assertTrue(module.text().contains("stablehlo.cosine"));
            assertFalse(module.text().contains("stablehlo.convert"));
            for (var descriptor : module.outputs()) assertEquals(x.descriptor(), descriptor);
            double[] weights = {-2, -1, 0, 0.5, 1, 2, -0.5, 3, 4, -3};
            List<byte[]> physical = NativeExecution.execute(module, List.of(pack(type, points), pack(type, weights)));
            double tolerance = type == DataType.FLOAT64 ? 2e-12 : 3e-6;
            for (int output = 0; output < outputs.size(); output++) {
                ByteBuffer actual = nativeBuffer(physical.get(module.forwardResults().get(output)));
                for (int i = 0; i < points.length; i++) {
                    double point = type == DataType.FLOAT32 ? (float) points[i] : points[i];
                    double expected = switch (output) {
                        case 0 -> Math.sin(point);
                        case 1 -> Math.cos(point);
                        case 2 -> weights[i] * Math.cos(point);
                        case 3, 4 -> -weights[i] * Math.sin(point);
                        case 5 -> -weights[i] * Math.cos(point);
                        default -> throw new AssertionError();
                    };
                    assertEquals(expected, read(actual, type), tolerance, type + " output " + output + " index " + i);
                }
            }
        }
    }

    @Test
    void nativeTrigonometryRetainsTinyInputsSignedZerosAndExceptionalDomains() {
        for (DataType type : List.of(DataType.FLOAT64, DataType.FLOAT32)) {
            double tiny = type == DataType.FLOAT64 ? 1e-200 : (double) 1e-30f;
            double[] points = {-0.0, 0.0, -tiny, tiny, Double.NEGATIVE_INFINITY,
                    Double.POSITIVE_INFINITY, Double.NaN};
            Tensor x = Tensor.input(type, Shape.of(points.length));
            Tensor sine = x.sin(), cosine = x.cos();
            var outputs = List.of(sine, cosine, sine.sum().backward().get(x), cosine.sum().backward().get(x));
            StableHloModule module = lower(List.of(x), outputs);
            List<byte[]> physical = NativeExecution.execute(module, List.of(pack(type, points)));
            for (int output = 0; output < outputs.size(); output++) {
                ByteBuffer actual = nativeBuffer(physical.get(module.forwardResults().get(output)));
                for (int i = 0; i < points.length; i++) {
                    double value = read(actual, type);
                    if (i >= 4) {
                        assertTrue(Double.isNaN(value), type + " output " + output + " index " + i);
                    } else {
                        double expected = switch (output) {
                            case 0 -> Math.sin(points[i]);
                            case 1, 2 -> Math.cos(points[i]);
                            case 3 -> -Math.sin(points[i]);
                            default -> throw new AssertionError();
                        };
                        double ulp = type == DataType.FLOAT64 ? Math.ulp(expected) : Math.ulp((float) expected);
                        assertEquals(expected, value, 2 * ulp, type + " output " + output + " index " + i);
                        if (output == 0 && i < 2) {
                            assertEquals(Double.doubleToRawLongBits(points[i]), Double.doubleToRawLongBits(value));
                        }
                    }
                }
            }
        }
    }

    @Test
    void nativeLowFloatingTrigonometryAndGradientsPreserveDeclaredDtypes() {
        double[] points = {-1, -0.5, 0, 0.5, 1};
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16,
                DataType.FLOAT8_E4M3, DataType.FLOAT8_E5M2)) {
            Tensor x = Tensor.input(type, Shape.of(points.length));
            Tensor sine = x.sin(), cosine = x.cos();
            var outputs = List.of(sine, cosine, sine.sum().backward().get(x), cosine.sum().backward().get(x));
            StableHloModule module = lower(List.of(x), outputs);
            for (var descriptor : module.outputs()) assertEquals(x.descriptor(), descriptor);
            List<byte[]> physical = NativeExecution.execute(module, List.of(pack(type, points)));
            double tolerance = switch (type) {
                case FLOAT16 -> 0.001;
                case BFLOAT16 -> 0.008;
                case FLOAT8_E4M3 -> 0.063;
                case FLOAT8_E5M2 -> 0.126;
                default -> throw new AssertionError();
            };
            for (int output = 0; output < outputs.size(); output++) {
                ByteBuffer actual = nativeBuffer(physical.get(module.forwardResults().get(output)));
                for (double point : points) {
                    double expected = switch (output) {
                        case 0 -> Math.sin(point);
                        case 1, 2 -> Math.cos(point);
                        case 3 -> -Math.sin(point);
                        default -> throw new AssertionError();
                    };
                    assertEquals(expected, read(actual, type), tolerance, type + " output " + output);
                }
            }
        }
    }

    private static StableHloModule lower(List<Tensor> inputs, List<Tensor> outputs) {
        return StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs)));
    }

    private static ByteBuffer nativeBuffer(byte[] bytes) {
        return ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
    }

    private static byte[] pack(DataType type, double[] values) {
        ByteBuffer buffer = ByteBuffer.allocate(values.length * (type.bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (double value : values) {
            switch (type) {
                case FLOAT64 -> buffer.putDouble(value);
                case FLOAT32 -> buffer.putFloat((float) value);
                case FLOAT16 -> buffer.putShort(Float16Bits.fromFloat((float) value));
                case BFLOAT16 -> buffer.putShort(BFloat16Bits.fromFloat((float) value));
                case FLOAT8_E4M3 -> buffer.put(Float8E4M3Bits.fromFloat((float) value));
                case FLOAT8_E5M2 -> buffer.put(Float8E5M2Bits.fromFloat((float) value));
                default -> throw new AssertionError(type);
            }
        }
        return buffer.array();
    }

    private static double read(ByteBuffer buffer, DataType type) {
        return switch (type) {
            case FLOAT64 -> buffer.getDouble();
            case FLOAT32 -> buffer.getFloat();
            case FLOAT16 -> Float16Bits.toFloat(buffer.getShort());
            case BFLOAT16 -> BFloat16Bits.toFloat(buffer.getShort());
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat(buffer.get());
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat(buffer.get());
            default -> throw new AssertionError(type);
        };
    }
}
