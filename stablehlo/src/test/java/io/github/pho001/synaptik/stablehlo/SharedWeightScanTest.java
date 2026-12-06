package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import java.util.List;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class SharedWeightScanTest {
    @Test
    void sharedWeightAdjointsContractRowsWithoutMixingScanCoordinates() {
        Tensor step = input(2, 3, 4), formalWeight = input(4, 2);
        Tensor sequence = input(2, 2, 3, 4), weight = input(4, 2);
        Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2));
        var body = new ScanBody(List.of(), List.of(step), List.of(formalWeight),
                List.of(), List.of(step.matmul(formalWeight)));
        var scan = Scan.apply(List.of(), List.of(sequence), List.of(weight), lengths,
                0, List.of(OptionalInt.of(0)), body, false);
        Tensor output = scan.outputs().getFirst();
        Tensor loss = output.mul(output).sum();
        var first = loss.backward();
        Tensor dw = first.get(weight), dx = first.get(sequence);
        var second = dw.sum().backward();
        var captured = GraphCapture.capture(CaptureRequest.forward(
                List.of(loss, dw, dx, second.get(weight), second.get(sequence)))
                .withInputs(List.of(sequence, weight, lengths)));
        var module = StableHloLowering.lower(captured);
        double[] values = filled(48, 1);
        Arrays.fill(values, 24, 36, Double.NaN);
        byte[] limits = ByteBuffer.allocate(16).order(ByteOrder.nativeOrder())
                .putLong(1).putLong(2).array();
        var result = NativeExecution.execute(module, List.of(bytes(values), bytes(filled(8, 1)), limits));
        assertArrayEquals(new double[]{288}, read(result.get(0)), 1e-10);
        assertArrayEquals(filled(8, 72), read(result.get(1)), 1e-10);
        double[] inputGradient = filled(48, 16);
        Arrays.fill(inputGradient, 24, 36, 0);
        assertArrayEquals(inputGradient, read(result.get(2)), 1e-10);
        assertArrayEquals(filled(8, 72), read(result.get(3)), 1e-10);
        double[] mixed = filled(48, 32);
        Arrays.fill(mixed, 24, 36, 0);
        assertArrayEquals(mixed, read(result.get(4)), 1e-10);
    }

    @Test
    void reverseScanContractsSharedWeightsAcrossFullBlocksAndTail() {
        int time = 35, batch = 2;
        var x = Tensor.input(DataType.FLOAT32, Shape.of(time, batch, 1));
        var w = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
        var u = Tensor.input(DataType.FLOAT32, Shape.of(1, 1));
        var h0 = Tensor.input(DataType.FLOAT32, Shape.of(batch, 1));
        var h = Tensor.input(h0.descriptor());
        var step = Tensor.input(h0.descriptor());
        var recurrent = Tensor.input(u.descriptor());
        var next = step.add(h.matmul(recurrent));
        var body = new ScanBody(List.of(h), List.of(step), List.of(recurrent), List.of(next), List.of(next));
        var sequence = Scan.apply(List.of(h0), List.of(x.matmul(w)), List.of(u), body, false).outputs().getFirst();
        var gradient = sequence.mul(sequence).sum().backward();
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(gradient.get(w), gradient.get(u)))
                .withInputs(List.of(x, w, u, h0)));

        float[] data = new float[time * batch];
        for (int i = 0; i < data.length; i++) data[i] = ((i * 3) % 17 - 8) / 16f;
        double dw = 0, du = 0;
        for (int b = 0; b < batch; b++) {
            double state = 0, dxw = 0, dhu = 0;
            for (int t = 0; t < time; t++) {
                double input = data[t * batch + b];
                dhu = state + 0.25 * dhu;
                state = 0.5 * input + 0.25 * state;
                dxw = input + 0.25 * dxw;
                dw += 2 * state * dxw;
                du += 2 * state * dhu;
            }
        }
        var result = NativeExecution.execute(StableHloLowering.lower(captured),
                List.of(floatBytes(data), floatBytes(0.5f), floatBytes(0.25f), floatBytes(0, 0)));
        assertArrayEquals(new double[]{dw, du}, new double[]{readFloat(result.get(0)), readFloat(result.get(1))}, 2e-6);
    }

    private static byte[] floatBytes(float... values) {
        var buffer = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (float value : values) buffer.putFloat(value);
        return buffer.array();
    }

    private static float readFloat(byte[] value) {
        return ByteBuffer.wrap(value).order(ByteOrder.nativeOrder()).getFloat();
    }

    @Test
    void jointAliasedRootsPreserveMaskedInvariantViewAndMixedDerivatives() {
        for (boolean reverse : List.of(false, true)) {
            Tensor initial = input(3, 1), sequence = input(2, 3, 2), weight = input(1, 2);
            Tensor lengths = Tensor.input(DataType.INT64, Shape.of(3));
            Tensor h = input(3, 1), x = input(3, 2), w = input(1, 2);
            Tensor next = h.add(x.matmul(w.transpose()));
            var body = new ScanBody(List.of(h), List.of(x), List.of(w),
                    List.of(next), List.of(next, next));
            var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(weight), lengths,
                    1, List.of(OptionalInt.of(0)), body, reverse);
            Tensor loss = scan.outputs().get(0).sum().mul(Tensor.scalar(ScalarValue.float64(2)))
                    .add(scan.outputs().get(1).sum().mul(Tensor.scalar(ScalarValue.float64(3))))
                    .add(scan.finalCarry().getFirst().sum().mul(Tensor.scalar(ScalarValue.float64(7))));
            var gradients = loss.backward();
            Tensor dw = gradients.get(weight), mixed = dw.sum().backward().get(sequence);
            var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(
                    List.of(loss, gradients.get(initial), gradients.get(sequence), dw, mixed))
                    .withInputs(List.of(initial, sequence, weight, lengths))));
            byte[] limits = ByteBuffer.allocate(24).order(ByteOrder.nativeOrder())
                    .putLong(0).putLong(1).putLong(2).array();
            var actual = NativeExecution.execute(module, List.of(bytes(new double[]{1, 2, 3}),
                    bytes(new double[]{Double.NaN, Double.POSITIVE_INFINITY, 2, 3, 4, 5,
                            Double.NEGATIVE_INFINITY, Double.NaN, Double.NaN, Double.POSITIVE_INFINITY, 6, 7}),
                    bytes(new double[]{2, 3}), limits));
            assertArrayEquals(new double[]{reverse ? 1075 : 1025}, read(actual.get(0)), 1e-10);
            assertArrayEquals(new double[]{7, 12, 17}, read(actual.get(1)), 1e-10);
            assertArrayEquals(reverse
                    ? new double[]{0, 0, 24, 36, 24, 36, 0, 0, 0, 0, 34, 51}
                    : new double[]{0, 0, 24, 36, 34, 51, 0, 0, 0, 0, 24, 36},
                    read(actual.get(2)), 1e-10);
            assertArrayEquals(reverse ? new double[]{174, 215} : new double[]{164, 205},
                    read(actual.get(3)), 1e-10);
            assertArrayEquals(reverse
                    ? new double[]{0, 0, 12, 12, 12, 12, 0, 0, 0, 0, 17, 17}
                    : new double[]{0, 0, 12, 12, 17, 17, 0, 0, 0, 0, 12, 12},
                    read(actual.get(4)), 1e-10);
        }
    }

    @Test
    void lengthAwareScanRejectsContractionsBetweenDifferentRows() {
        Tensor step = input(2, 3);
        Tensor gram = new TensorProducer(new LinearOperation.Contract(List.of(1), List.of(1)),
                List.of(step, step)).output(0);
        var body = new ScanBody(List.of(), List.of(step), List.of(), List.of(), List.of(gram));
        assertThrows(IllegalArgumentException.class, () -> Scan.apply(List.of(),
                List.of(input(2, 2, 3)), List.of(), Tensor.input(DataType.INT64, Shape.of(2)),
                0, List.of(OptionalInt.of(0)), body, false));
    }

    private static Tensor input(long... shape) { return Tensor.input(DataType.FLOAT64, Shape.of(shape)); }
    private static double[] filled(int count, double value) {
        double[] result = new double[count];
        Arrays.fill(result, value);
        return result;
    }
    private static byte[] bytes(double[] values) {
        var buffer = ByteBuffer.allocate(values.length * Double.BYTES).order(ByteOrder.nativeOrder());
        for (double value : values) buffer.putDouble(value);
        return buffer.array();
    }
    private static double[] read(byte[] bytes) {
        var buffer = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asDoubleBuffer();
        double[] result = new double[buffer.remaining()];
        buffer.get(result);
        return result;
    }
}
