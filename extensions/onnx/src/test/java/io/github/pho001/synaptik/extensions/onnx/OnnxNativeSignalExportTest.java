package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.signal.Fourier;
import io.github.pho001.synaptik.signal.Signal;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.SignalGeneratorOps.Window;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class OnnxNativeSignalExportTest {
    @Test void exportsNativeFourierAndWindowedFrames(@TempDir Path directory) throws Exception {
        var shape = Shape.of(1, 6, 1);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var dft = Fourier.transform(input, 1, 4, Fourier.Mode.FORWARD);
        var window = Signal.window(Window.HANN, 4, true, DataType.FLOAT32);
        var stft = Signal.stft(input, 2, window, null, true);
        var schema = new StateSchema(List.of());
        var request = CaptureRequest.forward(List.of(dft, stft, window.sum())).withInputs(List.of(input));
        var captured = StateCapture.capture(request, schema, Map.of(), Map.of());
        var program = new ModelProgram(captured, Optional.empty(), Map.of()).withPortNames(
                List.of("wave"), List.of("spectrum", "frames", "window_mass"));
        var nativeFile = directory.resolve("signal.synmodel");
        Artifacts.save(nativeFile, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var restored = Artifacts.loadCurrent(nativeFile);
        var portable = directory.resolve("signal.onnx");
        Onnx.write(portable, restored);
        var roundTrip = Onnx.read(portable);
        var samples = HostValue.floats(shape, 1, 2, 3, 4, 5, 6);
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(restored, roundTrip)) try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var actual = session.run(List.of(samples));
                    assertArrayEquals(new float[]{10, 0, -2, 2, -2, 0, -2, -2}, actual.getFirst().toFloatArray(), 1e-5f, provider);
                    assertArrayEquals(new float[]{6, 0, -3, 1, 0, 0, 10, 0, -5, 1, 0, 0}, actual.get(1).toFloatArray(), 1e-5f, provider);
                    assertArrayEquals(new float[]{2}, actual.getLast().toFloatArray(), 1e-6f, provider);
                }
            }
        }
        OnnxConformance.checkNativeExport(portable, "native-signal");
    }
}
