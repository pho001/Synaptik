import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;

public class NativeEdit {
    public static void main(String[] args) throws Exception {
        for (String type : List.of("extensions/onnx/Onnx", "extensions/studio/TuiApplication",
                "extensions/workbench/WorkbenchWindow")) {
            assert ClassLoader.getSystemResource("io/github/pho001/synaptik/" + type + ".class") == null : type;
        }
        assert ClassLoader.getSystemResource("com/google/protobuf/Message.class") == null;
        var a = Artifacts.load(Path.of("a.synmodel"));
        check(a, 1);
        var revision = ModelRevision.open(a);
        var activation = revision.definition().children().stream()
                .filter(use -> use.layer().name().equals("activation")).findFirst().orElseThrow();
        var id = activation.useId().orElseThrow();
        var tanh = Model.builder().precision(revision.authoredSource().orElseThrow().precision())
                .inputExact(activation.layer().inputs().getFirst()).tanh().build();
        var edited = revision.withUseName(id, "rectify")
                .withBlockBeforeUse(id, 0, "smooth", tanh, 0, List.of()).build(true).artifact();
        var path = Path.of("b.synmodel");
        Artifacts.save(path, a);
        Artifacts.save(path, edited);
        var b = Artifacts.load(path);
        assert a.program().portNames().equals(b.program().portNames());
        assert a.state().schema().equals(b.state().schema());
        for (var entry : a.state().schema().entries())
            assert a.state().data(entry.name()).mismatch(b.state().data(entry.name())) == -1;
        assert "local".equals(b.program().metadata().orElseThrow().applicationProperties().get("label"));
        check(b, Math.tanh(1));
    }

    static void check(ModelArtifact model, double prediction) throws Exception {
        var input = List.of(HostValue.floats(Shape.of(1, 3), 1, 0, 0), HostValue.floats(Shape.scalar(), 7));
        for (var backend : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
                 var session = Execution.on(runtime).load(model).compileInference()) {
                var values = session.run(input);
                float[] output = values.getFirst().toFloatArray();
                assert output.length == 2 && Math.abs(output[0] - prediction) < 1e-6 && output[1] == 0;
                assert Arrays.equals(values.get(1).toFloatArray(), new float[]{1, -.5f});
                assert Arrays.equals(values.get(2).toFloatArray(), new float[]{7});
                System.out.println(backend + " " + Arrays.toString(output));
            }
        }
    }
}
