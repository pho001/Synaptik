package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.ScaledDotProductAttentionParameters;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class WorkingPrecisionRegressionTest {
    private static final double[] KEYS = {-1, .25, 1.5};
    private static final double[] VALUES = {.5, 1, .25, -.5, 1.5, .25, -1, 2, -1, .5, 1, -.25};
    private static final double[] OUTPUT_SEED = {.7f, 1.1f, 1.3f, 1.7f};
    private static final double[] WEIGHT_SEED = {.3f, -.7f, 1.1f};

    @Test void attentionKeepsWorkingProbabilitiesForOutputJointAndWeightOnlyCotangents() {
        for (DataType type : List.of(DataType.FLOAT32, DataType.FLOAT16, DataType.BFLOAT16)) {
            for (int mode = 0; mode < 4; mode++) {
                boolean includeWeights = mode != 3, outputSeed = mode != 2, weightSeed = mode == 1 || mode == 2;
                Tensor q = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
                Tensor k = Tensor.input(DataType.FLOAT32, Shape.of(3, 1));
                Tensor v = Tensor.input(DataType.FLOAT32, Shape.of(3, 4));
                Tensor dy = Tensor.input(DataType.FLOAT32, Shape.of(1, 4));
                Tensor dw = Tensor.input(DataType.FLOAT32, Shape.of(1, 3));
                var attention = new TensorProducer(new NeuralOperation.ScaledDotProductAttention(
                        new ScaledDotProductAttentionParameters(Optional.empty(), false), includeWeights),
                        List.of(q.cast(type), k.cast(type), v.cast(type)));
                Tensor loss = outputSeed ? attention.output(0).cast(DataType.FLOAT32).mul(dy).sum()
                        : attention.output(1).cast(DataType.FLOAT32).mul(dw).sum();
                if (mode == 1) loss = loss.add(attention.output(1).cast(DataType.FLOAT32).mul(dw).sum());
                var forward = new ArrayList<Tensor>();
                forward.add(attention.output(0).cast(DataType.FLOAT32));
                if (includeWeights) forward.add(attention.output(1).cast(DataType.FLOAT32));
                var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.withGradients(
                        forward, loss, List.of(q, k, v)).withInputs(List.of(q, k, v, dy, dw))));
                var result = NativeExecution.execute(module, List.of(floats(1), floats(KEYS), floats(VALUES), floats(OUTPUT_SEED), floats(WEIGHT_SEED)));
                var expected = attentionOracle(type, outputSeed, weightSeed);
                assertArrayEquals(expected.get(0), readFloats(result.get(module.forwardResults().getFirst())), 2e-5, type + " output");
                if (includeWeights) assertArrayEquals(expected.get(1), readFloats(result.get(module.forwardResults().get(1))), 2e-5, type + " weights");
                for (int target = 0; target < 3; target++) {
                    assertArrayEquals(expected.get(target + 2), readFloats(result.get(module.gradients().get(target).resultIndex())),
                            2e-5, type + " mode=" + mode + " target=" + target);
                }
                assertEquals(type, attention.output(0).descriptor().dataType());
            }
        }
    }

    @Test void lowAttentionKeepsMaskedNanPaddingInactiveThroughSharedPrimalsAndHigherDerivatives() {
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16)) {
            Tensor q = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
            Tensor k = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
            Tensor v = Tensor.input(DataType.FLOAT32, Shape.of(2, 1));
            Tensor mask = Tensor.input(DataType.BOOL, Shape.of(2, 2));
            var attention = q.cast(type).scaledDotProductAttentionWithWeights(k.cast(type), v.cast(type), mask);
            Tensor loss = attention.output().cast(DataType.FLOAT32).sum()
                    .add(attention.weights().cast(DataType.FLOAT32).mul(attention.weights().cast(DataType.FLOAT32)).sum());
            var gradients = loss.backward();
            Tensor mixed = gradients.get(v).sum().backward().get(q);
            var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.fromGradients(
                    List.of(attention.output().cast(DataType.FLOAT32), attention.weights().cast(DataType.FLOAT32), mixed),
                    gradients, List.of(q, k, v)).withInputs(List.of(q, k, v, mask))));
            var actual = NativeExecution.execute(module, List.of(floats(.5, Double.NaN), floats(1, Double.NaN),
                    floats(2, Double.NaN), new byte[]{1, 0, 0, 0}));
            assertArrayEquals(new double[]{2, 0}, readFloats(actual.get(module.forwardResults().get(0))), 1e-6);
            assertArrayEquals(new double[]{1, 0, 0, 0}, readFloats(actual.get(module.forwardResults().get(1))), 1e-6);
            assertArrayEquals(new double[]{0, 0}, readFloats(actual.get(module.forwardResults().get(2))), 1e-6);
            assertArrayEquals(new double[]{0, 0}, readFloats(actual.get(module.gradients().get(0).resultIndex())), 1e-6);
            assertArrayEquals(new double[]{0, 0}, readFloats(actual.get(module.gradients().get(1).resultIndex())), 1e-6);
            assertArrayEquals(new double[]{1, 0}, readFloats(actual.get(module.gradients().get(2).resultIndex())), 1e-6);
        }
    }

    @Test void fusedActivationsKeepWorkingPrecisionThroughFirstAndSecondDerivatives() {
        double[] values = {-3, -1.5, -.5, -.125, 0, .125, .5, 1.5, 3};
        double[] seeds = {.7f, 1.1f, 1.3f, 1.7f, .9f, .7f, 1.1f, 1.3f, 1.7f};
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16)) {
            for (Activation activation : Activation.values()) {
                Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(values.length));
                Tensor seed = Tensor.input(DataType.FLOAT32, Shape.of(values.length));
                Tensor output = activation.apply(x.cast(type));
                Tensor first = output.cast(DataType.FLOAT32).mul(seed).sum().backward().get(x);
                Tensor second = first.sum().backward().get(x);
                var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(
                        List.of(output.cast(DataType.FLOAT32), first, second)).withInputs(List.of(x, seed))));
                var actual = NativeExecution.execute(module, List.of(floats(values), floats(seeds)));
                double[] expectedOutput = new double[values.length], expectedFirst = new double[values.length], expectedSecond = new double[values.length];
                for (int i = 0; i < values.length; i++) {
                    double value = round(type, values[i]), upstream = round(type, seeds[i]);
                    expectedOutput[i] = round(type, activation.value(value));
                    expectedFirst[i] = round(type, upstream * activation.derivative(value));
                    // Independent scalar difference of the analytic first derivative, not AD of the framework graph.
                    double h = 1e-4;
                    expectedSecond[i] = round(type, upstream * (activation.derivative(value + h) - activation.derivative(value - h)) / (2 * h));
                }
                assertArrayEquals(expectedOutput, readFloats(actual.get(0)), 2e-5, type + " " + activation + " forward");
                assertArrayEquals(expectedFirst, readFloats(actual.get(1)), 2e-5, type + " " + activation + " first derivative");
                assertArrayEquals(expectedSecond, readFloats(actual.get(2)), 2e-5, type + " " + activation + " second derivative");
                assertEquals(type, output.descriptor().dataType());
                assertEquals(DataType.FLOAT32, first.descriptor().dataType());
            }
        }
    }

    @Test void lowActivationDerivativesRetainInfinityAndNanSelection() {
        for (DataType type : List.of(DataType.FLOAT16, DataType.BFLOAT16)) {
            Tensor x = Tensor.input(DataType.FLOAT32, Shape.of(4));
            var derivatives = new ArrayList<Tensor>();
            for (Activation activation : Activation.values()) derivatives.add(activation.apply(x.cast(type)).cast(DataType.FLOAT32).sum().backward().get(x));
            var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(derivatives).withInputs(List.of(x))));
            var actual = NativeExecution.execute(module, List.of(floats(Double.NEGATIVE_INFINITY, 0, Double.POSITIVE_INFINITY, Double.NaN)));
            for (byte[] derivative : actual) assertArrayEquals(new double[]{0, .5, 1, Double.NaN}, readFloats(derivative), 1e-6);
        }
    }

    private static List<double[]> attentionOracle(DataType type, boolean outputSeed, boolean weightSeed) {
        double[] p = new double[3], output = new double[4], dp = new double[3], dq = new double[1], dk = new double[3], dv = new double[12];
        double denominator = 0;
        for (int j = 0; j < 3; j++) denominator += p[j] = Math.exp(KEYS[j] - KEYS[2]);
        for (int j = 0; j < 3; j++) {
            p[j] /= denominator;
            dp[j] = weightSeed ? round(type, WEIGHT_SEED[j]) : 0;
            for (int c = 0; c < 4; c++) {
                output[c] += p[j] * VALUES[j * 4 + c];
                double upstream = outputSeed ? round(type, OUTPUT_SEED[c]) : 0;
                dp[j] += upstream * VALUES[j * 4 + c];
                dv[j * 4 + c] = round(type, p[j] * upstream);
            }
        }
        double center = 0;
        for (int j = 0; j < 3; j++) center += p[j] * dp[j];
        for (int j = 0; j < 3; j++) {
            double ds = p[j] * (dp[j] - center);
            dq[0] += ds * KEYS[j];
            dk[j] = round(type, ds);
        }
        dq[0] = round(type, dq[0]);
        for (int c = 0; c < 4; c++) output[c] = round(type, output[c]);
        for (int j = 0; j < 3; j++) p[j] = round(type, p[j]);
        return List.of(output, p, dq, dk, dv);
    }

    private enum Activation {
        GELU, GELU_TANH, SILU;

        Tensor apply(Tensor x) {
            return switch (this) {
                case GELU -> x.gelu();
                case GELU_TANH -> x.geluTanhApproximation();
                case SILU -> x.silu();
            };
        }

        double value(double x) {
            return switch (this) {
                case GELU -> x * cdf(x);
                case GELU_TANH -> .5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + .044715 * x * x * x)));
                case SILU -> x / (1 + Math.exp(-x));
            };
        }

        double derivative(double x) {
            return switch (this) {
                case GELU -> cdf(x) + x * Math.exp(-.5 * x * x) / Math.sqrt(2 * Math.PI);
                case GELU_TANH -> {
                    double t = Math.tanh(Math.sqrt(2 / Math.PI) * (x + .044715 * x * x * x));
                    yield .5 * (1 + t) + .5 * x * (1 - t * t) * Math.sqrt(2 / Math.PI) * (1 + 3 * .044715 * x * x);
                }
                case SILU -> {
                    double sigmoid = 1 / (1 + Math.exp(-x));
                    yield sigmoid * (1 + x * (1 - sigmoid));
                }
            };
        }
    }

    /** Independent Simpson integration of the normal density, avoiding the backend's erf approximant. */
    private static double cdf(double x) {
        int intervals = 512;
        double h = Math.abs(x) / intervals, integral = 1 + Math.exp(-.5 * x * x);
        for (int i = 1; i < intervals; i++) integral += (i % 2 == 0 ? 2 : 4) * Math.exp(-.5 * i * h * i * h);
        return .5 + Math.copySign(h * integral / (3 * Math.sqrt(2 * Math.PI)), x);
    }

    private static double round(DataType type, double value) {
        ScalarValue scalar = CastValueConversions.convert(ScalarValue.float64(value), type);
        return switch (type) {
            case FLOAT16 -> Float16Bits.toFloat(scalar.float16Bits());
            case BFLOAT16 -> BFloat16Bits.toFloat(scalar.bfloat16Bits());
            case FLOAT32 -> scalar.float32Value();
            default -> throw new AssertionError(type);
        };
    }

    private static byte[] floats(double... values) {
        var buffer = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (double value : values) buffer.putFloat((float) value);
        return buffer.array();
    }

    private static double[] readFloats(byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer();
        double[] result = new double[buffer.remaining()];
        for (int i = 0; i < result.length; i++) result[i] = buffer.get();
        return result;
    }
}
