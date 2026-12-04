package io.github.pho001.synaptik.xla.execution;

import io.github.pho001.synaptik.runtime.DeviceBuffer;
import io.github.pho001.synaptik.xla.XlaBackend;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.LossReduction;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.stablehlo.StableHloLowering;
import org.junit.jupiter.api.Test;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class AutocastExecutionTest {
    private static final List<DataType> LOW_TYPES = List.of(DataType.FLOAT16, DataType.BFLOAT16);

    @Test
    void rawLinearIncludesBiasInLowPrecisionButNamedLossAndParameterGradientsStayFloat32() {
        for (var lowType : LOW_TYPES) {
            Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(1, 2));
            Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(1, 2));
            Tensor bias = Tensor.input(DataType.FLOAT32, Shape.of(1));
            Tensor target = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
            List<Tensor> forward = Autocast.to(lowType).call(() -> {
                Tensor output = input.linear(weight, bias);
                return List.of(output, output.meanSquaredError(target, LossReduction.MEAN));
            });
            var graph = GraphCapture.capture(CaptureRequest.withGradients(forward, forward.get(1), List.of(weight, bias))
                    .withInputs(List.of(input, weight, bias, target)));
            try (var runtime = XlaBackend.open();
                 var function = runtime.compile(StableHloLowering.lower(graph));
                 var x = runtime.upload(input.descriptor(), pack(DataType.FLOAT32, 1, 2));
                 var w = runtime.upload(weight.descriptor(), pack(DataType.FLOAT32, 256, 128));
                 var b = runtime.upload(bias.descriptor(), pack(DataType.FLOAT32, .125));
                 var y = runtime.upload(target.descriptor(), pack(DataType.FLOAT32, 0));
                 var result = function.execute(List.of(x, w, b, y))) {
                // 512 + .125 rounds to 512 in both low formats. An F32 bias must not re-promote it.
                assertEquals(lowType, result.forwardOutputs().get(0).descriptor().dataType());
                assertArrayEquals(new double[]{512}, unpack(result.forwardOutputs().get(0)), 0, lowType.name());
                assertEquals(DataType.FLOAT32, result.forwardOutputs().get(1).descriptor().dataType());
                // Squaring in F16 would overflow, even though the affine output is representable.
                assertArrayEquals(new double[]{262144}, unpack(result.forwardOutputs().get(1)), 0, lowType.name());
                assertEquals(DataType.FLOAT32, result.gradient(0, 0).descriptor().dataType());
                assertEquals(DataType.FLOAT32, result.gradient(0, 1).descriptor().dataType());
                assertArrayEquals(new double[]{1024, 2048}, unpack(result.gradient(0, 0)), 0, lowType.name());
                assertArrayEquals(new double[]{1024}, unpack(result.gradient(0, 1)), 0, lowType.name());
            }
        }
    }

    @Test
    void typedAffineLayerNormWidensItsOperandsAndPreservesSmallEpsilon() {
        for (var lowType : LOW_TYPES) {
            Tensor input = Tensor.input(lowType, Shape.of(1, 2));
            Tensor scale = Tensor.input(lowType, Shape.of(2));
            Tensor bias = Tensor.input(lowType, Shape.of(2));
            // Original scalar admission stays intact: F16 accepts F32 epsilon, BF16 its own type.
            float epsilon = lowType == DataType.BFLOAT16
                    ? BFloat16Bits.toFloat(BFloat16Bits.fromFloat(1e-8f)) : 1e-8f;
            ScalarValue typedEpsilon = lowType == DataType.BFLOAT16
                    ? ScalarValue.bfloat16(epsilon) : ScalarValue.float32(epsilon);
            Tensor output = Autocast.to(lowType).call(() ->
                    input.layerNorm(Shape.of(2), scale, bias, typedEpsilon));
            var graph = GraphCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of(input, scale, bias)));
            double halfDifference = 1.0 / 256;
            double normalized = halfDifference / Math.sqrt(halfDifference * halfDifference + epsilon);
            try (var runtime = XlaBackend.open();
                 var function = runtime.compile(StableHloLowering.lower(graph));
                 var x = runtime.upload(input.descriptor(), pack(lowType, 1, 1 + 1.0 / 128));
                 var s = runtime.upload(scale.descriptor(), pack(lowType, 2, .5));
                 var b = runtime.upload(bias.descriptor(), pack(lowType, .25, -.125));
                 var result = function.execute(List.of(x, s, b))) {
                assertEquals(DataType.FLOAT32, result.forwardOutputs().getFirst().descriptor().dataType());
                assertArrayEquals(new double[]{.25 - 2 * normalized, -.125 + .5 * normalized},
                        unpack(result.forwardOutputs().getFirst()), 2e-6, lowType.name());
            }
        }
    }

    @Test
    void float64AffineAndSensitiveLossKeepBitsUnavailableInFloat32() {
        for (var lowType : LOW_TYPES) {
            Tensor input = Tensor.input(DataType.FLOAT64, Shape.of(1, 1));
            Tensor weight = Tensor.input(DataType.FLOAT64, Shape.of(1, 1));
            Tensor bias = Tensor.input(DataType.FLOAT64, Shape.of(1));
            Tensor target = Tensor.input(DataType.FLOAT64, Shape.of(1, 1));
            List<Tensor> forward = Autocast.to(lowType).call(() -> {
                Tensor output = input.linear(weight, bias);
                return List.of(output, output.meanSquaredError(target, LossReduction.MEAN));
            });
            var graph = GraphCapture.capture(CaptureRequest.withGradients(forward, forward.get(1), List.of(weight))
                    .withInputs(List.of(input, weight, bias, target)));
            double precise = 1 + 0x1.0p-40;
            double expected = precise + 0x1.0p-42;
            try (var runtime = XlaBackend.open();
                 var function = runtime.compile(StableHloLowering.lower(graph));
                 var x = runtime.upload(input.descriptor(), pack(DataType.FLOAT64, 1));
                 var w = runtime.upload(weight.descriptor(), pack(DataType.FLOAT64, precise));
                 var b = runtime.upload(bias.descriptor(), pack(DataType.FLOAT64, 0x1.0p-42));
                 var y = runtime.upload(target.descriptor(), pack(DataType.FLOAT64, 0));
                 var result = function.execute(List.of(x, w, b, y))) {
                for (var output : result.forwardOutputs()) assertEquals(DataType.FLOAT64, output.descriptor().dataType());
                assertArrayEquals(pack(DataType.FLOAT64, expected), result.forwardOutputs().get(0).toHost());
                assertArrayEquals(new double[]{expected * expected}, unpack(result.forwardOutputs().get(1)), 1e-15);
                assertEquals(DataType.FLOAT64, result.gradient(0, 0).descriptor().dataType());
                assertArrayEquals(new double[]{2 * expected}, unpack(result.gradient(0, 0)), 1e-15);
            }
        }
    }

    @Test
    void gradAndBackwardCalledInsideAutocastDoNotRetargetAnExistingFloat32Forward() {
        for (var lowType : LOW_TYPES) {
            Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
            Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
            Tensor loss = input.matmul(weight).sum(); // Deliberately built outside autocast.
            List<Tensor> derivatives = Autocast.to(lowType).call(() -> List.of(
                    Autograd.grad(loss, weight), loss.backward().get(weight)));
            var graph = GraphCapture.capture(CaptureRequest.forward(derivatives).withInputs(List.of(input, weight)));
            try (var runtime = XlaBackend.open();
                 var function = runtime.compile(StableHloLowering.lower(graph));
                 var x = runtime.upload(input.descriptor(), pack(DataType.FLOAT32, 100000));
                 var w = runtime.upload(weight.descriptor(), pack(DataType.FLOAT32, 2));
                 var result = function.execute(List.of(x, w))) {
                for (var derivative : result.forwardOutputs()) {
                    assertEquals(DataType.FLOAT32, derivative.descriptor().dataType());
                    // F16 would overflow and BF16 would round to 99840 before the final F32 cast.
                    assertArrayEquals(new double[]{100000}, unpack(derivative), 0, lowType.name());
                }
            }
        }
    }

    @Test
    void float64BiasPreservesTheFloat32ProductBeforeTheWideAddition() {
        for (var lowType : LOW_TYPES) {
            Tensor input = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
            Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
            Tensor bias = Tensor.input(DataType.FLOAT64, Shape.of(1));
            Tensor output = Autocast.to(lowType).call(() -> input.linear(weight, bias));
            var graph = GraphCapture.capture(CaptureRequest.forward(List.of(output))
                    .withInputs(List.of(input, weight, bias)));
            float precise = 1 + 0x1.0p-20f;
            double addition = 0x1.0p-42;
            try (var runtime = XlaBackend.open();
                 var function = runtime.compile(StableHloLowering.lower(graph));
                 var x = runtime.upload(input.descriptor(), pack(DataType.FLOAT32, precise));
                 var w = runtime.upload(weight.descriptor(), pack(DataType.FLOAT32, .125));
                 var b = runtime.upload(bias.descriptor(), pack(DataType.FLOAT64, addition));
                 var result = function.execute(List.of(x, w, b))) {
                assertEquals(DataType.FLOAT64, result.forwardOutputs().getFirst().descriptor().dataType());
                assertArrayEquals(new double[]{precise * .125 + addition},
                        unpack(result.forwardOutputs().getFirst()), 0, lowType.name());
            }
        }
    }

    private static byte[] pack(DataType type, double... values) {
        var bytes = ByteBuffer.allocate(values.length * (type.bitWidth() / 8)).order(ByteOrder.nativeOrder());
        for (double value : values) {
            switch (type) {
                case FLOAT64 -> bytes.putDouble(value);
                case FLOAT32 -> bytes.putFloat((float) value);
                case FLOAT16 -> bytes.putShort(Float.floatToFloat16((float) value));
                case BFLOAT16 -> bytes.putShort(BFloat16Bits.fromFloat((float) value));
                default -> throw new IllegalArgumentException("Unsupported test dtype " + type);
            }
        }
        return bytes.array();
    }

    private static double[] unpack(DeviceBuffer buffer) {
        var bytes = ByteBuffer.wrap(buffer.toHost()).order(ByteOrder.nativeOrder());
        DataType type = buffer.descriptor().dataType();
        var result = new double[bytes.remaining() / (type.bitWidth() / 8)];
        for (int i = 0; i < result.length; i++) result[i] = switch (type) {
            case FLOAT64 -> bytes.getDouble();
            case FLOAT32 -> bytes.getFloat();
            case FLOAT16 -> Float.float16ToFloat(bytes.getShort());
            case BFLOAT16 -> Float.intBitsToFloat(Short.toUnsignedInt(bytes.getShort()) << 16);
            default -> throw new IllegalArgumentException("Unsupported test dtype " + type);
        };
        return result;
    }
}
