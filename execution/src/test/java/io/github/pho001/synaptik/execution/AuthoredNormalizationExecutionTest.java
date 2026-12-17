package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

class AuthoredNormalizationExecutionTest {
    @ParameterizedTest
    @ValueSource(strings = {"LayerNorm", "RMSNorm", "GroupNorm", "InstanceNorm"})
    void revisesTheSavedStabilizerWithUnchangedAffineState(String kind, @TempDir Path temp) throws IOException {
        var input = HostValue.floats(Shape.of(1, 2, 2), 1, 3, 5, 7);
        var builder = Model.builder().inputExact(input.descriptor()).named("normalize");
        var model = (switch (kind) {
            case "LayerNorm" -> builder.layerNorm(Shape.of(2), .125);
            case "RMSNorm" -> builder.rmsNorm(Shape.of(2), .125);
            case "GroupNorm" -> builder.groupNorm(1, .125);
            case "InstanceNorm" -> builder.instanceNorm(.125);
            default -> throw new AssertionError(kind);
        }).build();
        var original = temp.resolve("norm.synmodel");
        var state = model.initialState();
        Artifacts.save(original, ModelPreparation.inference(model, state));
        var revision = ModelRevision.open(Artifacts.load(original));
        var use = revision.definition().children().getFirst();
        var id = use.useId().orElseThrow();
        assertThrows(IllegalArgumentException.class, () -> revision.withNormalizationEpsilon(id, 0));
        var path = temp.resolve("norm-edited.synmodel");
        Artifacts.save(path, revision.withNormalizationEpsilon(id, kind.equals("GroupNorm") ? 4 : 3).build(true).artifact());
        var saved = Artifacts.load(path);
        var restored = ModelRevision.open(saved).definition().children().getFirst();
        assertEquals(id, restored.useId().orElseThrow());
        for (var entry : state.schema().entries())
            assertEquals(-1L, state.data(entry.name()).mismatch(saved.state().data(entry.name())));
        float[] expected = switch (kind) {
            case "GroupNorm" -> new float[]{-1f, -1f / 3, 1f / 3, 1f};
            case "RMSNorm" -> new float[]{(float) (1 / Math.sqrt(8)), (float) (3 / Math.sqrt(8)),
                    (float) (5 / Math.sqrt(40)), (float) (7 / Math.sqrt(40))};
            default -> new float[]{-.5f, .5f, -.5f, .5f};
        };
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(saved).compileInference()) {
            assertArrayEquals(expected, session.run(List.of(input)).getFirst().toFloatArray(), 1e-6f);
        }
    }
}
