package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class SpatialScanAdjointTest {
    @Test
    void maskedSpatialStepsPreserveFirstAndMixedDerivativesInBothDirections() {
        for (boolean reverse : List.of(false, true)) {
            Tensor initial = Tensor.input(DataType.FLOAT64, Shape.of(2, 1, 1, 1));
            Tensor sequence = Tensor.input(DataType.FLOAT64, Shape.of(2, 2, 1, 1, 1));
            Tensor weight = Tensor.input(DataType.FLOAT64, Shape.of(1, 1, 1, 1));
            Tensor lengths = Tensor.input(DataType.INT64, Shape.of(2));
            Tensor h = Tensor.input(initial.descriptor()), x = Tensor.input(initial.descriptor());
            Tensor w = Tensor.input(weight.descriptor());
            Tensor next = h.add(x.conv2d(w, Conv2dAttrs.defaults())
                    .maxPool2d(new MaxPool2dAttrs(1, 1, 1, 1, 0, 0, 1, 1, false)));
            var scan = Scan.apply(List.of(initial), List.of(sequence), List.of(weight), lengths, 1,
                    List.of(OptionalInt.of(0)),
                    new ScanBody(List.of(h), List.of(x), List.of(w), List.of(next), List.of(next)), reverse);
            Tensor last = scan.finalCarry().getFirst();
            var gradients = last.sum().backward();
            Tensor dw = gradients.get(weight);
            Tensor mixed = dw.sum().backward().get(sequence);
            var module = StableHloLowering.lower(GraphCapture.capture(CaptureRequest.forward(
                    List.of(last, gradients.get(sequence), dw, mixed))
                    .withInputs(List.of(initial, sequence, weight, lengths))));
            var result = NativeExecution.execute(module, List.of(doubles(-0.0, 1),
                    doubles(Double.NaN, 2, Double.NaN, 3), doubles(.5), longs(0, 2)));
            assertArrayEquals(new double[]{-0.0, 3.5}, numbers(result.get(0)));
            assertArrayEquals(new double[]{0, .5, 0, .5}, numbers(result.get(1)));
            assertArrayEquals(new double[]{5}, numbers(result.get(2)));
            assertArrayEquals(new double[]{0, 1, 0, 1}, numbers(result.get(3)));
        }
    }

    private static byte[] doubles(double... values) {
        var bytes = ByteBuffer.allocate(values.length * Double.BYTES).order(ByteOrder.nativeOrder());
        for (double value : values) bytes.putDouble(value);
        return bytes.array();
    }

    private static byte[] longs(long... values) {
        var bytes = ByteBuffer.allocate(values.length * Long.BYTES).order(ByteOrder.nativeOrder());
        for (long value : values) bytes.putLong(value);
        return bytes.array();
    }

    private static double[] numbers(byte[] values) {
        var buffer = ByteBuffer.wrap(values).order(ByteOrder.nativeOrder()).asDoubleBuffer();
        double[] result = new double[buffer.remaining()];
        buffer.get(result);
        return result;
    }
}
