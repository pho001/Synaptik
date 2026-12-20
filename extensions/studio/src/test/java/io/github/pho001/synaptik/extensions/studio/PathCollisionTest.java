package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class PathCollisionTest {
    @TempDir Path directory;

    @Test void headlessPredictionRejectsDirectoryAliasWithoutChangingRealDataset() throws Exception {
        Path real = Files.createDirectory(directory.resolve("real"));
        Path alias = Files.createSymbolicLink(directory.resolve("alias"), real);
        Path modelFile = directory.resolve("tiny.synmodel");
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.of(2));
        var model = Model.define(PrecisionPolicy.FLOAT64, List.of(descriptor), new StateSchema(List.of()), Map.of(),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().add(inputs.getFirst())));
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults()); var session = Execution.on(runtime).inference(model).compile()) {
            session.save(modelFile);
        }
        Path data = real.resolve("inputs.synbatches");
        BatchFiles.save(data, List.of(new TrainingBatch(List.of(HostValue.doubles(Shape.of(2), 3, -4)), 2)));
        byte[] originalData = Files.readAllBytes(data);
        byte[] originalModel = Files.readAllBytes(modelFile);

        Path predictions = real.resolve("predictions.synbatches");
        assertEquals(0, launch("predict", "--model", modelFile.toString(), "--data", data.toString(),
                "--output", predictions.toString(), "--headless"));
        try (var output = BatchFiles.open(predictions)) {
            assertArrayEquals(new double[] {6, -8}, output.peek().inputs().getFirst().toDoubleArray());
        }
        assertTrue(Files.isSameFile(data, alias.resolve(data.getFileName())));
        assertEquals(2, launch("predict", "--model", modelFile.toString(), "--data", data.toString(),
                "--output", alias.resolve(data.getFileName()).toString(), "--headless"));
        assertArrayEquals(originalData, Files.readAllBytes(data));
        assertArrayEquals(originalModel, Files.readAllBytes(modelFile));
    }

    @Test void everyOrdinaryInputRoleRejectsDirectoryAliasesForEveryExport() throws Exception {
        Path real = Files.createDirectory(directory.resolve("inputs"));
        Path alias = Files.createSymbolicLink(directory.resolve("aliases"), real);
        for (String name : List.of("model", "data", "validation", "run", "pipeline", "validation-pipeline")) {
            Files.writeString(real.resolve(name), name);
        }
        for (boolean resume : List.of(false, true)) {
            for (boolean pipeline : List.of(false, true)) {
                var args = sourceArguments(real, resume, pipeline);
                for (int i = 2; i < args.size(); i += 2) {
                    Path input = Path.of(args.get(i));
                    byte[] original = Files.readAllBytes(input);
                    for (String output : List.of("--checkpoint", "--save-model", "--save-inference")) {
                        var collision = new ArrayList<>(args);
                        if (!resume) collision.addAll(List.of("--epochs", "1"));
                        collision.addAll(List.of(output, alias.resolve(input.getFileName()).toString()));
                        assertThrows(IllegalArgumentException.class, () -> CliOptions.parse(collision.toArray(String[]::new)));
                        assertArrayEquals(original, Files.readAllBytes(input));
                    }
                }
            }
        }
    }

    @Test void existingHardLinksAndFileSymlinksCannotAliasInputsOrOtherOutputs() throws Exception {
        Path original = Files.writeString(directory.resolve("original"), "preserve me");
        Path hardLink = Files.createLink(directory.resolve("hard-link"), original);
        Path symlink = Files.createSymbolicLink(directory.resolve("file-link"), original);
        for (Path alias : List.of(hardLink, symlink)) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("predict", "--model", directory.resolve("model").toString(),
                    "--data", original.toString(), "--output", alias.toString()));
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", directory.resolve("model").toString(),
                    "--data", directory.resolve("data").toString(), "--epochs", "1", "--checkpoint", original.toString(),
                    "--save-model", alias.toString()));
        }
        assertEquals("preserve me", Files.readString(original));
    }

    @Test void newDestinationsBehindDirectoryAliasesCannotCollideIncludingBestCheckpoint() throws Exception {
        Path real = Files.createDirectory(directory.resolve("exports"));
        Path alias = Files.createSymbolicLink(directory.resolve("exports-alias"), real);
        Path first = real.resolve("not-created/nested/result");
        Path second = alias.resolve("not-created/nested/result");
        var flags = List.of("--checkpoint", "--save-model", "--save-inference", "--best-checkpoint");
        for (int i = 0; i < flags.size(); i++) {
            for (int j = i + 1; j < flags.size(); j++) {
                var args = monitoredArguments();
                args.addAll(List.of(flags.get(i), first.toString(), flags.get(j), second.toString()));
                assertThrows(IllegalArgumentException.class, () -> CliOptions.parse(args.toArray(String[]::new)));
            }
        }
        assertFalse(Files.exists(real.resolve("not-created")));
        var legitimate = monitoredArguments();
        legitimate.addAll(List.of("--checkpoint", first.toString(), "--best-checkpoint", alias.resolve("different/result").toString()));
        assertDoesNotThrow(() -> CliOptions.parse(legitimate.toArray(String[]::new)));
        assertFalse(Files.exists(alias.resolve("different")));
    }

    @Test void bestCheckpointCannotAliasAnyDeclaredInput() throws Exception {
        Path real = Files.createDirectory(directory.resolve("protected"));
        Path alias = Files.createSymbolicLink(directory.resolve("protected-alias"), real);
        for (String name : List.of("model", "data", "validation", "pipeline", "validation-pipeline")) {
            Files.writeString(real.resolve(name), name);
        }
        for (boolean pipeline : List.of(false, true)) {
            var sources = sourceArguments(real, false, pipeline);
            for (int i = 2; i < sources.size(); i += 2) {
                Path input = Path.of(sources.get(i));
                var args = new ArrayList<>(sources);
                args.addAll(List.of("--epochs", "1", "--monitor", "loss", "--best-checkpoint", alias.resolve(input.getFileName()).toString()));
                assertThrows(IllegalArgumentException.class, () -> CliOptions.parse(args.toArray(String[]::new)));
                assertEquals(input.getFileName().toString(), Files.readString(input));
            }
        }
    }

    @Test void newCaseAliasesFollowActualFilesystemSensitivityWithoutCreatingDestinations() throws Exception {
        Path marker = Files.writeString(directory.resolve("case-marker"), "case sensitivity witness");
        Path alternate = directory.resolve("CASE-MARKER");
        boolean insensitive = Files.exists(alternate) && Files.isSameFile(marker, alternate);
        Path first = directory.resolve("new-directory/Result");
        Path second = directory.resolve("NEW-DIRECTORY/result");
        var args = monitoredArguments();
        args.addAll(List.of("--checkpoint", first.toString(), "--best-checkpoint", second.toString()));
        if (insensitive) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse(args.toArray(String[]::new)));
        } else {
            assertDoesNotThrow(() -> CliOptions.parse(args.toArray(String[]::new)));
        }
        assertFalse(Files.exists(first.getParent()));
        assertFalse(Files.exists(second.getParent()));
        assertEquals("case sensitivity witness", Files.readString(marker));
    }

    @Test void workerRechecksAliasesIntroducedAfterParsingBeforeAnyPredictionWrite() throws Exception {
        Path original = Files.writeString(directory.resolve("dataset"), "unchanged");
        Path destination = directory.resolve("later-alias");
        var options = CliOptions.parse("predict", "--model", directory.resolve("unused-model").toString(),
                "--data", original.toString(), "--output", destination.toString(), "--headless");
        Files.createSymbolicLink(destination, original);
        var workflow = new Workflow(options);
        workflow.start();
        try {
            workflow.awaitCleanup();
            assertEquals(2, workflow.exitCode(), workflow.status());
            assertEquals("unchanged", Files.readString(original));
        } finally { workflow.stop(); workflow.awaitCleanup(); }
    }

    private ArrayList<String> sourceArguments(Path root, boolean resume, boolean pipeline) {
        return new ArrayList<>(List.of(resume ? "resume" : "train", resume ? "--run" : "--model",
                root.resolve(resume ? "run" : "model").toString(), pipeline ? "--pipeline" : "--data",
                root.resolve(pipeline ? "pipeline" : "data").toString(), pipeline ? "--validation-pipeline" : "--validation-data",
                root.resolve(pipeline ? "validation-pipeline" : "validation").toString()));
    }

    private ArrayList<String> monitoredArguments() {
        var args = sourceArguments(directory, false, false);
        args.addAll(List.of("--epochs", "1", "--monitor", "loss"));
        return args;
    }

    private static int launch(String... args) {
        try (var output = new PrintStream(new ByteArrayOutputStream()); var error = new PrintStream(new ByteArrayOutputStream())) {
            return SynaptikStudio.launch(args, output, error);
        }
    }
}
