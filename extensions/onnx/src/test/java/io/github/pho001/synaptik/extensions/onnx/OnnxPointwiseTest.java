package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxPointwiseTest {
    @Test void nativeBitwiseRoundTripRetainsSignedHighBitsAndBroadcasting(@TempDir Path directory) throws Exception {
        var left = Tensor.input(DataType.INT64, Shape.of(2, 1));
        var right = Tensor.input(DataType.INT64, Shape.of(3));
        var xor = new TensorProducer(ElementwiseOperation.Bitwise.XOR, List.of(left, right)).output(0);
        var inverted = new TensorProducer(ElementwiseOperation.Bitwise.NOT, List.of(xor)).output(0);
        var values = List.of(HostValue.longs(Shape.of(2, 1), Long.MIN_VALUE, -2),
                HostValue.longs(Shape.of(3), -1, 0, 0x4000000000000001L));
        long[] expected = {Long.MIN_VALUE, Long.MAX_VALUE, 0x3ffffffffffffffeL, -2, 1, 0x4000000000000000L};
        for (var model : roundTrip(directory, List.of(left, right), List.of(inverted), 18)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    var output = session.run(values).getFirst();
                    assertEquals(Shape.of(2, 3), output.descriptor().shape(), provider);
                    assertArrayEquals(expected, output.toLongArray(), provider);
                }
            }
        }
    }

    @Test void nativeBfloat16RoundTripRetainsTieEvenAndTheSignOfZero(@TempDir Path directory) throws Exception {
        var shape = Shape.of(6);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var round = input.cast(DataType.BFLOAT16).round();
        var values = List.of(HostValue.floats(shape, -2.5f, -1.5f, -0.5f, 0.5f, 1.5f, 2.5f));
        int[] expected = {0xc0000000, 0xc0000000, 0x80000000, 0, 0x40000000, 0x40000000};
        for (var model : roundTrip(directory, List.of(input), List.of(round.cast(DataType.FLOAT32)), 22)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    var output = session.run(values).getFirst().toFloatArray();
                    int[] bits = new int[output.length];
                    for (int i = 0; i < bits.length; i++) bits[i] = Float.floatToRawIntBits(output[i]);
                    assertArrayEquals(expected, bits, provider);
                }
            }
        }
    }

    @Test void nativeBitCastAndShiftRetainRawValuesThroughSerializationAndExport(@TempDir Path directory) throws Exception {
        var shape = Shape.of(4);
        var input = Tensor.input(DataType.INT64, shape);
        var counts = Tensor.input(DataType.INT64, shape);
        var cast = new TensorProducer(new ElementwiseOperation.BitCast(DataType.FLOAT64), List.of(input)).output(0);
        var shift = new TensorProducer(ElementwiseOperation.NumericBinary.SHIFT_RIGHT, List.of(input, counts)).output(0);
        long[] bits = {Long.MIN_VALUE, 0x7ff8000000001234L, -1L, 0x0000000000000001L};
        var values = List.of(HostValue.longs(shape, bits), HostValue.longs(shape, 64, -1, 63, 0));
        for (var model : roundTrip(directory, List.of(input, counts), List.of(cast, shift), 28)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    var result = session.run(values);
                    var actual = result.getFirst().toDoubleArray();
                    for (int i = 0; i < bits.length; i++)
                        assertEquals(bits[i], Double.doubleToRawLongBits(actual[i]), provider);
                    assertArrayEquals(new long[]{-1, 0, -1, 1}, result.getLast().toLongArray(), provider);
                }
            }
        }
    }

    @Test void nativePowerDerivativeKeepsIntegerExponentParity(@TempDir Path directory) throws Exception {
        var shape = Shape.of(5);
        var base = Tensor.input(DataType.FLOAT64, shape);
        var exponent = Tensor.input(DataType.INT64, shape);
        var power = new TensorProducer(ElementwiseOperation.NumericBinary.POWER, List.of(base, exponent)).output(0);
        var derivative = power.sum().backward().get(base);
        long even = 1L << 53;
        var values = List.of(HostValue.doubles(shape, -1, -1, -1, 0, 0),
                HostValue.longs(shape, even + 1, even, Long.MIN_VALUE, 0, 1));
        for (var model : roundTrip(directory, List.of(base, exponent), List.of(derivative), 17)) {
            for (String provider : List.of("xla", "iree")) {
                try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                     var session = Execution.on(runtime).load(model).compileInference()) {
                    assertArrayEquals(new double[]{0x1p53, -0x1p53, 0x1p63, 0, 1},
                            session.run(values).getFirst().toDoubleArray(), 0, provider);
                }
            }
        }
    }

    private static List<ModelArtifact> roundTrip(Path directory, List<Tensor> inputs, List<Tensor> outputs,
                                                 int opset) throws Exception {
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        var nativeModel = new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()),
                StateSnapshot.of(schema, Map.of()));
        var serialized = directory.resolve("pointwise.synmodel");
        Artifacts.save(serialized, nativeModel);
        var loaded = Artifacts.loadCurrent(serialized);
        var exported = directory.resolve("pointwise.onnx");
        Onnx.write(exported, loaded);
        assertEquals(opset, ModelProto.parseFrom(Files.readAllBytes(exported)).getOpsetImport(0).getVersion());
        return List.of(loaded, Onnx.read(exported));
    }
}
