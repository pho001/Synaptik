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
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

class OnnxLinearAlgebraTest {
    @TempDir Path directory;

    @Test void nativeLinearOperationsSurviveArtifactAndOnnxRoundTrips() throws Exception {
        var shape = Shape.of(2, 2);
        var a = Tensor.input(DataType.INT32, shape);
        var b = Tensor.input(DataType.INT64, shape);
        var matrix = b.cast(DataType.FLOAT32);
        var nativeModel = model(List.of(a, b), List.of(
                a.matmul(b), Tensor.einsum("ab,ac->bc", a, b),
                Tensor.einsum("ii->i", b), matrix.determinant()));
        var artifact = directory.resolve("linear.synmodel");
        Artifacts.save(artifact, nativeModel);
        var saved = Artifacts.load(artifact);
        var interchange = directory.resolve("linear.onnx");
        Onnx.write(interchange, saved);
        check(List.of(saved, Onnx.read(interchange)),
                List.of(HostValue.ints(shape, 1, 2, 3, 4), HostValue.longs(shape, 0, 5, 2, 3)),
                List.of(HostValue.longs(shape, 4, 11, 8, 27), HostValue.longs(shape, 6, 14, 8, 22),
                        HostValue.longs(Shape.of(2), 0, 3), HostValue.floats(Shape.scalar(), -10)));
    }

    @Test void determinantAndDiagonalAdjointsWorkAtSingularMatrices() throws Exception {
        var shape = Shape.of(2, 2);
        var matrix = Tensor.input(DataType.FLOAT32, shape);
        var determinant = Autograd.grad(matrix.determinant(), matrix);
        var trace = Autograd.grad(Tensor.einsum("ii->", matrix), matrix);
        check(List.of(model(List.of(matrix), List.of(determinant, trace))),
                List.of(HostValue.floats(shape, 1, 2, 2, 4)),
                List.of(HostValue.floats(shape, 4, -2, -2, 1), HostValue.floats(shape, 1, 0, 0, 1)));
    }

    private static ModelArtifact model(List<Tensor> inputs, List<Tensor> outputs) {
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(inputs), schema, Map.of(), Map.of());
        return new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of()));
    }

    private static void check(List<ModelArtifact> models, List<HostValue> inputs, List<HostValue> expected) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : models) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        var actual = session.run(inputs);
                        assertEquals(expected.size(), actual.size(), provider);
                        for (int i = 0; i < expected.size(); i++) {
                            String location = provider + " output " + i;
                            assertEquals(expected.get(i).descriptor(), actual.get(i).descriptor(), location);
                            assertArrayEquals(expected.get(i).data().toArray(ValueLayout.JAVA_BYTE),
                                    actual.get(i).data().toArray(ValueLayout.JAVA_BYTE), location);
                        }
                    }
                }
            }
        }
    }
}
