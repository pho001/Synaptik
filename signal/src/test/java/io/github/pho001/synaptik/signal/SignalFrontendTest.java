package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.SignalGeneratorOps.Window;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class SignalFrontendTest {
    private static final List<String> PROVIDERS = List.of("xla", "iree");

    @TempDir Path directory;

    @Test void runtimeAxisAndLengthCanChangeWithinOneSession() throws Exception {
        var shape = Shape.of(2, 3, 1);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var axis = Tensor.input(DataType.INT64, Shape.scalar());
        var length = Tensor.input(DataType.INT32, Shape.scalar());
        var spectrum = Fourier.transform(input, axis, length, Fourier.Mode.FORWARD);
        var path = directory.resolve("fourier.synmodel");
        Artifacts.save(path, model(List.of(input, axis, length), List.of(spectrum)));
        var saved = Artifacts.loadCurrent(path);
        var ones = HostValue.floats(shape, 1, 1, 1, 1, 1, 1);
        var alongBatch = List.of(ones, scalar(0), HostValue.ints(Shape.scalar(), 2));
        var paddedTime = List.of(ones, scalar(-2), HostValue.ints(Shape.scalar(), 4));
        for (var provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(saved).polymorphic().compileInference()) {
                floats(session.run(alongBatch).getFirst(), Shape.of(2, 3, 2),
                        2, 0, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0);
                floats(session.run(paddedTime).getFirst(), Shape.of(2, 4, 2),
                        3, 0, 0, -1, 1, 0, 0, 1, 3, 0, 0, -1, 1, 0, 0, 1);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(ones, scalar(-1), HostValue.ints(Shape.scalar(), 2))), provider);
                assertThrows(IllegalArgumentException.class,
                        () -> session.run(List.of(ones, scalar(0), HostValue.ints(Shape.scalar(), 0))), provider);
                floats(session.run(alongBatch).getFirst(), Shape.of(2, 3, 2),
                        2, 0, 2, 0, 2, 0, 0, 0, 0, 0, 0, 0);
            }
        }
    }

    @Test void irfftDefaultsToEvenLengthButAllowsAnExplicitOddLength() {
        var shape = Shape.of(2, 3, 2);
        var input = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(new StaticDimension(2), new DynamicDimension("bins"), new StaticDimension(2)));
        var axis = Tensor.input(DataType.INT64, Shape.scalar());
        var even = Fourier.transform(input, axis, null, Fourier.Mode.IRFFT);
        var odd = Fourier.transform(input, 1, 5, Fourier.Mode.IRFFT);
        var fixedAxis = Fourier.transform(input, 1, Fourier.Mode.IRFFT);
        var program = model(List.of(input, axis), List.of(even, odd, fixedAxis));
        var bins = HostValue.floats(shape, 4, 99, 0, 0, 4, 3, 4, 99, 0, 0, 4, 3);
        var oddSamples = new float[10];
        for (int i = 0; i < 5; i++) {
            double phase = 4 * Math.PI * i / 5;
            oddSamples[i] = oddSamples[5 + i] = (float) (0.8 + 1.6 * Math.cos(phase) - 1.2 * Math.sin(phase));
        }
        for (var provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(program).polymorphic().compileInference()) {
                var result = session.run(List.of(bins, scalar(-2)));
                floats(result.get(0), Shape.of(2, 4, 1), 2, 0, 2, 0, 2, 0, 2, 0);
                floats(result.get(1), Shape.of(2, 5, 1), oddSamples);
                floats(result.get(2), Shape.of(2, 4, 1), 2, 0, 2, 0, 2, 0, 2, 0);
                floats(session.run(List.of(bins, scalar(0))).getFirst(), Shape.of(2, 3, 1), 4, 0, 4, 0, 0, 0);
                var singleton = HostValue.floats(Shape.of(2, 1, 2), 4, 99, 4, 99);
                assertThrows(IllegalArgumentException.class, () -> session.run(List.of(singleton, scalar(0))), provider);
                floats(session.run(List.of(bins, scalar(-2))).get(2), Shape.of(2, 4, 1), 2, 0, 2, 0, 2, 0, 2, 0);
            }
        }
        assertThrows(IllegalArgumentException.class, () -> Fourier.transform(input, -1, Fourier.Mode.IRFFT));
        assertThrows(IllegalArgumentException.class, () -> Fourier.transform(input, 1, Fourier.Mode.RFFT));
        assertThrows(IllegalArgumentException.class, () -> Fourier.transform(
                Tensor.input(DataType.FLOAT32, Shape.of(1, 2)), 0, Fourier.Mode.IRFFT));
    }

    @Test void stftUsesCompleteFramesAndConsumesANativeWindow() {
        var shape = Shape.ofDimensions(new StaticDimension(1), new DynamicDimension("time"), new StaticDimension(1));
        var input = Tensor.input(DataType.FLOAT32, shape);
        var window = Signal.window(Window.HANN, 4, true, DataType.FLOAT32);
        var stft = Signal.stft(input, 2, window, null, true);
        var program = model(List.of(input), List.of(stft, window.sum()));
        for (var provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(program).polymorphic().compileInference()) {
                var result = session.run(List.of(HostValue.floats(Shape.of(1, 6, 1), 1, 2, 3, 4, 5, 6)));
                floats(result.get(0), Shape.of(1, 2, 3, 2), 6, 0, -3, 1, 0, 0, 10, 0, -5, 1, 0, 0);
                floats(result.get(1), Shape.scalar(), 2);
                floats(session.run(List.of(HostValue.floats(Shape.of(1, 3, 1), 1, 2, 3))).getFirst(),
                        Shape.of(1, 0, 3, 2));
            }
        }
    }

    @Test void dynamicWindowsAndCoincidentMelEdgesPreserveShapeAndLogicalType() {
        var length = Tensor.input(DataType.INT64, Shape.scalar());
        var periodic = Signal.window(Window.HANN, length, true, DataType.FLOAT32);
        var symmetric = Signal.window(Window.HANN, length, false, DataType.FLOAT32);
        var zero = Tensor.scalar(ScalarValue.float32(0));
        var weights = Signal.melWeightMatrix(integer(2), integer(4), integer(16_000), zero, zero, EncodedDataType.UINT32);
        var program = model(List.of(length), List.of(periodic, symmetric, weights));
        for (var provider : PROVIDERS) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider));
                 var session = Execution.on(runtime).load(program).polymorphic().compileInference()) {
                var empty = session.run(List.of(scalar(0)));
                floats(empty.get(0), Shape.of(0));
                floats(empty.get(1), Shape.of(0));
                var singleton = session.run(List.of(scalar(1)));
                floats(singleton.get(0), Shape.of(1), 0);
                assertTrue(Float.isNaN(singleton.get(1).toFloatArray()[0]), provider);
                var result = session.run(List.of(scalar(4)));
                floats(result.get(0), Shape.of(4), 0, 0.5f, 1, 0.5f);
                floats(result.get(1), Shape.of(4), 0, 0.75f, 0.75f, 0);
                var mel = result.get(2);
                assertEquals(Shape.of(3, 2), mel.descriptor().shape(), provider);
                assertEquals(EncodedDataType.UINT32, mel.descriptor().encodedDataType().orElseThrow(), provider);
                assertArrayEquals(new long[]{1, 1, 0, 0, 0, 0}, mel.data().toArray(ValueLayout.JAVA_LONG_UNALIGNED), provider);
            }
        }
    }

    private static ModelArtifact model(List<Tensor> inputs, List<Tensor> outputs) {
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        return new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
    }

    private static HostValue scalar(long value) { return HostValue.longs(Shape.scalar(), value); }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    private static void floats(HostValue actual, Shape shape, float... values) {
        assertEquals(shape, actual.descriptor().shape());
        assertArrayEquals(values, actual.toFloatArray(), 1e-6f);
    }
}
