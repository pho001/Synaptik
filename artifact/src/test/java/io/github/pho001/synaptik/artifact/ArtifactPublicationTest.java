package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.*;

class ArtifactPublicationTest {
    @Test void savingWithNoGuardDiffersFromCreatingAndReplacingAnExactVersion(@TempDir Path directory) throws IOException {
        var path = directory.resolve("model.synmodel");
        var first = Model.builder().input(DataType.FLOAT32, 1).relu().build();
        var second = Model.builder().input(DataType.FLOAT32, 1).tanh().build();
        var relu = ModelPreparation.inference(first, first.initialState());
        var tanh = ModelPreparation.inference(second, second.initialState());
        var initial = Artifacts.replace(path, null, relu);
        assertThrows(IOException.class, () -> Artifacts.replace(path, null, tanh));
        var current = Artifacts.save(path, Optional.empty(), tanh);
        assertNotEquals(initial, current);
        var bytes = Files.readAllBytes(path);
        assertThrows(IOException.class, () -> Artifacts.save(path, Optional.of(initial), relu));
        assertArrayEquals(bytes, Files.readAllBytes(path));
        var updated = Artifacts.save(path, Optional.of(current), relu, ArtifactLimits.defaults());
        assertEquals(initial, updated);
        assertEquals(current, Artifacts.save(path, Optional.of(updated), tanh));
    }
}
