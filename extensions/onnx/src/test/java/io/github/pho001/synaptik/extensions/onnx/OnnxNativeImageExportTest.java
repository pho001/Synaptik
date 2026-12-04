package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.image.Resize;
import io.github.pho001.synaptik.image.ResizeOptions;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.ops.ResizeOps.Nearest;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.image.ResizeOptions.Aspect.STRETCH;
import static io.github.pho001.synaptik.image.ResizeOptions.Coordinates.ASYMMETRIC;
import static io.github.pho001.synaptik.image.ResizeOptions.Coordinates.HALF_PIXEL;
import static io.github.pho001.synaptik.image.ResizeOptions.Interpolation.CUBIC;
import static io.github.pho001.synaptik.image.ResizeOptions.Interpolation.LINEAR;
import static io.github.pho001.synaptik.image.ResizeOptions.Interpolation.NEAREST;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;

class OnnxNativeImageExportTest {
    @Test void preservesIntegerNearestTiesAndSeparateAntialiasFilters(@TempDir Path directory) throws Exception {
        var integers = Tensor.input(DataType.INT64, Shape.of(3));
        var image = Tensor.input(DataType.FLOAT64, Shape.of(4));
        var nearest = Resize.resize(integers, Resize.sizes(6), new ResizeOptions(NEAREST, ASYMMETRIC,
                Nearest.ROUND_PREFER_CEIL, STRETCH, false, false, -.75, 0));
        var linear = Resize.resize(image, Resize.sizes(2), new ResizeOptions(LINEAR, HALF_PIXEL,
                Nearest.FLOOR, STRETCH, true, true, -.75, 0));
        var cubic = Resize.resize(image, Resize.sizes(2), new ResizeOptions(CUBIC, HALF_PIXEL,
                Nearest.FLOOR, STRETCH, true, true, -.75, 0));
        var schema = new StateSchema(List.of());
        var request = CaptureRequest.forward(List.of(nearest, linear, cubic)).withInputs(List.of(integers, image));
        var captured = StateCapture.capture(request, schema, Map.of(), Map.of());
        var program = new ModelProgram(captured, Optional.empty(), Map.of()).withPortNames(
                List.of("integers", "image"), List.of("nearest", "linear", "cubic"));
        var nativePath = directory.resolve("resize.synmodel");
        Artifacts.save(nativePath, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        var artifact = Artifacts.loadCurrent(nativePath);
        var exported = directory.resolve("resize.onnx");
        Onnx.write(exported, artifact);
        var copy = Onnx.read(exported);
        long a = (1L << 56) + 1, b = Long.MIN_VALUE + 1, c = Long.MAX_VALUE;
        var inputs = List.of(HostValue.longs(Shape.of(3), a, b, c), HostValue.doubles(Shape.of(4), 0, 4, 0, 4));
        for (var provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(artifact, copy)) try (var session = Execution.on(runtime).load(model).compileInference()) {
                    var results = session.run(inputs);
                    assertArrayEquals(new long[]{a, b, b, c, c, c}, results.get(0).toLongArray(), provider);
                    assertArrayEquals(new double[]{12.0 / 7, 16.0 / 7}, results.get(1).toDoubleArray(), 1e-12, provider);
                    assertArrayEquals(new double[]{396.0 / 245, 584.0 / 245}, results.get(2).toDoubleArray(), 1e-12, provider);
                }
            }
        }
        OnnxConformance.checkNativeExport(exported, "native-resize");
    }
}
