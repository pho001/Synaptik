import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;

final class StudioZipSmoke {
    private static final Shape INPUT = Shape.of(2, 1);

    public static void main(String[] args) throws Exception {
        switch (args[0]) {
            case "prepare" -> prepare(Path.of(args[1]));
            case "verify" -> {
                for (int i = 1; i < args.length; i++) verify(Path.of(args[i]));
            }
            default -> throw new IllegalArgumentException("Expected prepare or verify");
        }
    }

    private static void prepare(Path dir) throws Exception {
        var input = Tensor.input(DataType.FLOAT32, INPUT);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(input.mul(input))).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of());
        var onnx = dir.resolve("square.onnx");
        Onnx.write(onnx, new ModelArtifact(program, StateSnapshot.of(schema, Map.of())));
        Artifacts.save(dir.resolve("square.synmodel"), Onnx.read(onnx));
        BatchFiles.save(dir.resolve("inputs.synbatches"),
                List.of(new TrainingBatch(List.of(HostValue.floats(INPUT, 2, 3)), 2)));
    }

    private static void verify(Path output) throws Exception {
        try (var batches = BatchFiles.open(output)) {
            var batch = batches.peek();
            if (batch == null || batch.inputs().size() != 1) throw new AssertionError("Missing prediction: " + output);
            var value = batch.inputs().getFirst();
            if (!value.descriptor().shape().equals(INPUT) || !Arrays.equals(new float[]{4, 9}, value.toFloatArray())) {
                throw new AssertionError("Wrong prediction: " + output);
            }
            batches.advance();
            if (batches.peek() != null) throw new AssertionError("Extra prediction: " + output);
        }
        System.out.println(output.getFileName() + ": bundled runtime predicted [4.0, 9.0]");
    }
}
