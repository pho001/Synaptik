package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class RunPublicationTest {
    private static final Shape MATRIX = Shape.of(1, 1);
    @TempDir Path directory;

    @Test void pendingWithoutAVersionIsDistinctFromNoPublication() {
        var pending = new RunPublication(Optional.empty(), false, Optional.empty(),
                Optional.of(new RunPublication.PendingBestSave(Optional.empty())), false, Optional.empty());
        assertTrue(pending.pendingBestSave().isPresent());
        assertTrue(pending.expectedBestVersion().isEmpty());
        assertFalse(RunPublication.empty().pendingBestSave().isPresent());
        var token = Optional.of("a".repeat(64));
        var guarded = pending.withBestVersion(token);
        assertEquals(token, guarded.expectedBestVersion());
        assertTrue(guarded.bestDestinationVersion().isEmpty());
        assertEquals(token, RunPublication.empty().withBestVersion(token).expectedBestVersion());
        assertThrows(IllegalArgumentException.class, () -> new RunPublication(Optional.empty(), false,
                Optional.empty(), pending.pendingBestSave(), true, Optional.empty()));
    }

    @Test void savingAnOpenedRunCannotReplaceAContinuationOnlyAdvance() throws Exception {
        var path = directory.resolve("run.synmodel");
        RunFiles.save(path, fixture(directory));
        var opened = RunFiles.load(path);
        var winner = opened.withConfiguration(Map.of("training.data", "@/training.synbatches", "owner", "newer writer"));
        RunFiles.save(path, winner);
        var expected = Files.readAllBytes(path);
        var old = opened.withConfiguration(Map.of("training.data", "@/training.synbatches", "owner", "stale writer"));
        var rejected = assertThrows(IOException.class, () -> RunFiles.save(path, old, RunCheckpointLimits.defaults()));
        assertTrue(rejected.getMessage().contains("changed on disk"), rejected::getMessage);
        assertArrayEquals(expected, Files.readAllBytes(path));
        assertEquals("newer writer", RunFiles.load(path).configuration().get("owner"));
    }

    @Test void streamedContinuationCannotBeSavedUnderAnImplicitNewBase() throws Exception {
        Path origin = Files.createDirectory(directory.resolve("origin"));
        Path source = origin.resolve("run.synmodel");
        RunFiles.save(source, fixture(origin));
        byte[] bytes = Files.readAllBytes(source);
        var admitted = Artifacts.readFrom(new ByteArrayInputStream(bytes), bytes.length, ArtifactLimits.defaults());
        var run = RunFiles.decode(admitted).orElseThrow();
        Path copy = Files.createDirectory(directory.resolve("copy")).resolve("resumed.synmodel");
        var rejected = assertThrows(IOException.class, () -> RunFiles.save(copy, run));
        assertTrue(rejected.getMessage().contains("no known document directory"), rejected::getMessage);
        assertFalse(Files.exists(copy));
        RunFiles.save(copy, RunFiles.rebase(run, source, copy));
        var restored = RunFiles.load(copy);
        assertEquals("@/../origin/training.synbatches", restored.configuration().get("training.data"));
        assertTrue(Files.isSameFile(origin.resolve("training.synbatches"),
                RunFiles.resolvePath(restored.configuration(), "training.data", copy)));
        assertEquals(run.source(), restored.source());
    }

    private static RunCheckpoint fixture(Path root) throws IOException {
        var x = HostValue.floats(MATRIX, 1);
        var y = HostValue.floats(MATRIX, 0);
        var data = root.resolve("training.synbatches");
        BatchFiles.save(data, List.of(new TrainingBatch(List.of(x, y), 1)));
        var model = Model.builder().inputExact(x.descriptor()).linear(1, false).build();
        var objective = new ModelPreparation.Objective(0, y.descriptor(), (prediction, truth) -> {
            var error = prediction.sub(truth);
            return error.mul(error).sum();
        }, Map.of());
        var artifact = ModelPreparation.training(model, model.initialState(), objective, Optional.empty(),
                new Sgd(.125), false, Optional.empty());
        try (var source = BatchFiles.open(data)) {
            return new RunCheckpoint(artifact, RunOptions.epochs(2), source.snapshot(),
                    new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0))
                    .withConfiguration(Map.of("training.data", "@/training.synbatches"));
        }
    }
}
