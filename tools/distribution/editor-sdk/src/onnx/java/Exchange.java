import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import java.nio.file.Path;
import java.util.Map;

public class Exchange {
    public static void main(String[] args) throws Exception {
        var path = Path.of("scores.onnx");
        if (args[0].equals("importModel")) {
            var a = Onnx.read(path);
            var metadata = a.program().metadata().orElseThrow().withApplicationProperties(Map.of("label", "local"));
            Artifacts.save(Path.of("a.synmodel"), new ModelArtifact(a.program().withMetadata(metadata), a.state()));
            return;
        }
        var b = Artifacts.load(Path.of("b.synmodel"));
        Onnx.write(path, b);
        var result = Onnx.read(path);
        assert result.program().portNames().equals(b.program().portNames());
        var metadata = result.program().metadata().orElseThrow();
        assert "portable".equals(metadata.properties().get("label"));
        assert metadata.applicationProperties().isEmpty();
        var graph = result.program().inference().graph();
        var nodes = result.program().annotations().orElseThrow().nodes();
        var described = nodes.entrySet().stream()
                .filter(entry -> entry.getValue().document().equals("Clip negative scores")).toList();
        assert described.size() == 1 && described.getFirst().getValue().name().equals("rectify");
        var activation = graph.graph().nodes().get(described.getFirst().getKey());
        assert activation.outputs().contains(graph.forwardOutputs().getFirst());
        NativeEdit.check(result, Math.tanh(1));
    }
}
