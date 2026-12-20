package gusty;

import io.github.pho001.synaptik.artifact.*;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.model.*;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class ConvertGustyTest {
    @Test void retainsForecastWeightsAndPredictionsWhileResizingAnAuthoredCopy(@TempDir Path temp) throws Exception {
        var authored = Files.copy(Path.of("examples/gusty/forecast.synmodel"), temp.resolve("authored.synmodel"));
        var saved = Artifacts.load(authored);
        var resized = temp.resolve("resized.synmodel");
        ConvertGusty.main(new String[]{authored.toString(), resized.toString(), "3"});
        var tooSmall = temp.resolve("batch-one.synmodel");
        var refusal = assertThrows(IllegalArgumentException.class,
                () -> ConvertGusty.main(new String[]{authored.toString(), tooSmall.toString(), "1"}));
        assertTrue(refusal.getMessage().contains("batchNormTraining"), refusal::getMessage);
        assertFalse(Files.exists(tooSmall));
        var reopened = Artifacts.load(resized);
        assertTrue(reopened.program().source().isPresent());
        assertEquals(saved.program().inputNames(), reopened.program().inputNames());
        assertEquals(saved.program().outputNames(), reopened.program().outputNames());
        assertEquals(saved.state().schema(), reopened.state().schema());
        for (var entry : saved.state().schema().entries())
            assertEquals(-1L, saved.state().data(entry.name()).mismatch(reopened.state().data(entry.name())), entry.name());
        try (var runtime = Runtimes.open();
             var before = Execution.on(runtime).load(saved).compileInference();
             var after = Execution.on(runtime).load(reopened).compileInference()) {
            // Pulse each branch in a distinct example. The historical batch has a leading unpulsed row.
            var expected = before.run(forecastInputs(saved, 1)).getFirst().toFloatArray();
            var actual = after.run(forecastInputs(reopened, 0)).getFirst().toFloatArray();
            int row = expected.length / 4;
            assertEquals(3 * row, actual.length);
            assertArrayEquals(Arrays.copyOfRange(expected, row, expected.length), actual, 1e-5f);
        }
    }

    private static List<HostValue> forecastInputs(ModelArtifact artifact, int firstPulsedRow) {
        var types = artifact.program().inputTypes();
        return List.of(pulse(types.get(0), firstPulsedRow, 1), pulse(types.get(1), firstPulsedRow + 1, -2),
                pulse(types.get(2), firstPulsedRow + 2, 3));
    }

    private static HostValue pulse(ValueType type, int row, float value) {
        var shape = ((ValueType.Tensor) type).descriptor().shape();
        int steps = Math.toIntExact(shape.dimension(1).staticSize().orElseThrow());
        int features = Math.toIntExact(shape.dimension(2).staticSize().orElseThrow());
        var values = new float[Math.toIntExact(shape.elementCount())];
        values[((row + 1) * steps - 1) * features] = value;
        return HostValue.floats(shape, values);
    }

    @Test void refusesToReplaceTheInputOrAnExistingOutput(@TempDir Path temp) throws IOException {
        var source = Files.copy(Path.of("examples/gusty/forecast.synmodel"), temp.resolve("source.synmodel"));
        var version = Artifacts.versionToken(source);
        for (var destination : List.of(source, Files.copy(source, temp.resolve("existing.synmodel")))) {
            assertThrows(IOException.class, () -> ConvertGusty.main(new String[]{source.toString(), destination.toString()}));
            assertEquals(version, Artifacts.versionToken(destination));
        }
    }
}
