package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunPhase;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.Map;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

class PipelineWorkflowTest {
    @TempDir Path directory;

    @Test void exclusiveSourcesAndConfigOwnedSamplerControlsUseSharedParser() {
        var options = CliOptions.parse("train", "--model", "m", "--pipeline", "p", "--validation-pipeline", "v", "--epochs", "2", "--monitor", "loss");
        assertEquals(Path.of("p"), options.pipeline());
        assertEquals(Path.of("v"), options.validationPipeline());
        assertNull(options.data());
        for (String[] args : List.of(
                new String[] {"train", "--model", "m", "--epochs", "1"},
                new String[] {"train", "--model", "m", "--pipeline", "p", "--data", "d", "--epochs", "1"},
                new String[] {"train", "--model", "m", "--pipeline", "p", "--seed", "0", "--epochs", "1"},
                new String[] {"train", "--model", "m", "--pipeline", "p", "--shuffle", "--epochs", "1"},
                new String[] {"resume", "--run", "r", "--pipeline", "p", "--validation-data", "d", "--validation-pipeline", "v"},
                new String[] {"predict", "--model", "m", "--pipeline", "p", "--output", "o"})) {
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse(args));
        }
        for (String command : List.of("train", "resume")) {
            TuiForm form = new TuiForm(command);
            enter(form, "artifact");
            var editor = new ConfigurationEditor(form);
            editor.select(ConfigurationEditor.Section.DATA);
            editor.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, ' '), 1);
            editor.handle(new TuiConsole.Key(TuiConsole.Kind.DOWN, 0), 1);
            assertEquals("pipeline", editor.selectedName());
            editor.selectedValue("pipeline.properties");
            assertEquals(Path.of("pipeline.properties"), editor.options().pipeline());
            for (int rows = 6; rows <= 12; rows++) {
                var page = editor.frame(100, rows, "");
                assertTrue(page.lines().stream().anyMatch(line -> line.toString().startsWith("> Pipeline file")));
            }
        }
    }

    @Test void everyResolvedInputAndSymlinkAliasIsProtectedFromExports() throws Exception {
        Path sample = Files.writeString(directory.resolve("sample.txt"), "3");
        Path manifest = Files.writeString(directory.resolve("rows.tsv"), "sample.txt\t0\n");
        Path config = Files.writeString(directory.resolve("pipeline.properties"), numeric());
        var pipeline = PipelineConfig.load(config);
        for (Path input : List.of(config, manifest, sample)) {
            for (String outputFlag : List.of("--checkpoint", "--save-model", "--save-inference")) {
                if (input.equals(config)) {
                    assertThrows(IllegalArgumentException.class, () -> CliOptions.parse("train", "--model", "m", "--pipeline", config.toString(), "--epochs", "1", outputFlag, input.toString()));
                } else {
                    var options = CliOptions.parse("train", "--model", "m", "--pipeline", config.toString(), "--epochs", "1", outputFlag, input.toString());
                    assertThrows(IllegalArgumentException.class, () -> options.validateOutputs(pipeline.sourcePaths(), null));
                }
            }
        }
        Path alias = Files.createSymbolicLink(directory.resolve("alias.txt"), sample.getFileName());
        var options = CliOptions.parse("train", "--model", "m", "--pipeline", config.toString(), "--epochs", "1", "--checkpoint", alias.toString());
        assertThrows(IllegalArgumentException.class, () -> options.validateOutputs(pipeline.sourcePaths(), null));
        Files.writeString(directory.resolve("vocabulary.txt"), "a\n");
        Files.writeString(config, numeric().replace("reader=numeric", "reader=text").replace("numeric.dtype=FLOAT64\nnumeric.shape=1\n", "text.vocabulary=vocabulary.txt\ntext.length=2\ntext.padding=RIGHT\ntext.truncate=REJECT\n"));
        var text = PipelineConfig.load(config);
        var best = CliOptions.parse("train", "--model", "m", "--pipeline", config.toString(), "--validation-pipeline", config.toString(), "--epochs", "1", "--monitor", "loss", "--best-checkpoint", directory.resolve("vocabulary.txt").toString());
        assertThrows(IllegalArgumentException.class, () -> best.validateOutputs(text.sourcePaths(), best.monitor()));
    }

    @ParameterizedTest
    @ValueSource(strings = {"rows.tsv", "@/rows.tsv", "@@/rows.tsv"})
    void nativeWorkerSavesPausedPipelineAndResumesAuthoritativeSourceState(String manifest) throws Exception {
        Path modelFile = directory.resolve("model.synmodel");
        var model = Model.builder().input(DataType.FLOAT64, 1, 1)
                .linear(Tensor.input(DataType.FLOAT64, Shape.of(1, 1))).build();
        var initial = model.initialState(Map.of(model.parameters().getFirst(), HostValue.doubles(Shape.of(1, 1), 2).toByteArray()));
        try (var runtime = Runtimes.open(RuntimeConfiguration.defaults()); var training = Execution.on(runtime).training(model).initialState(initial)
                .objective(model.outputDescriptor(), (value, target) -> value.sub(target).mul(value.sub(target)).sum())
                .optimizer(new Sgd(.01)).compile()) {
            training.save(modelFile);
        }
        Files.writeString(directory.resolve("sample.txt"), "3");
        Files.createDirectories(directory.resolve(manifest).getParent());
        Files.writeString(directory.resolve(manifest), "sample.txt\t0\n");
        Path config = Files.writeString(directory.resolve("pipeline.properties"),
                numeric().replace("rows.tsv", manifest) + "prefetch=2\nseed=19\nshuffle=true\n");
        Path run = directory.resolve("run.synmodel");
        Workflow worker = new Workflow(CliOptions.parse("train", "--model", modelFile.toString(), "--pipeline", config.toString(), "--epochs", "2", "--start-paused", "--checkpoint", run.toString()));
        worker.start();
        try {
            await(() -> worker.snapshot() != null && worker.snapshot().phase() == RunPhase.PAUSED);
            assertEquals(run, worker.save('w').get(60, TimeUnit.SECONDS));
            var saved = RunFiles.load(run);
            assertEquals(0, saved.progress().completedBatches());
            assertEquals("2", saved.configuration().get("training.property.prefetch"));
            assertEquals("19", saved.configuration().get("training.property.seed"));
            worker.stop();
        } finally { worker.stop(); worker.awaitCleanup(); }
        Files.writeString(config, Files.readString(config).replace("prefetch=2", "prefetch=0").replace("seed=19", "seed=999").replace("shuffle=true", "shuffle=false"));
        Path resumed = directory.resolve("resumed.synmodel");
        Files.delete(config); // Resume uses frozen properties, retaining the original base for relative sample paths.
        Path copy = Files.createDirectory(directory.resolve("copy")).resolve("run.synmodel");
        RunFiles.save(copy, RunFiles.load(run));
        assertEquals(manifest, TrainingConfiguration.savedSource(RunFiles.load(copy), copy, false).frozen().get("manifest"));
        Workflow continuation = new Workflow(CliOptions.parse("resume", "--run", copy.toString(), "--checkpoint", resumed.toString(), "--headless"));
        continuation.start();
        try {
            await(continuation::done);
            assertEquals(0, continuation.exitCode(), continuation.status());
            assertEquals(2, RunFiles.load(resumed).progress().completedBatches());
            assertTrue(continuation.details().stream().anyMatch(line -> line.contains("prefetch=2")));
        } finally { continuation.stop(); continuation.awaitCleanup(); }
        Files.writeString(directory.resolve("sample.txt"), "99");
        assertThrows(IllegalArgumentException.class,
                () -> RunPreparation.open(CliOptions.parse("check", "--run", resumed.toString())));
    }

    private static String numeric() {
        return "reader=numeric\nmanifest=rows.tsv\nbatch.size=1\nbatch.last=REQUIRE_FULL\ntarget.dtype=FLOAT64\ntarget.shape=1\nnumeric.dtype=FLOAT64\nnumeric.shape=1\n";
    }
    private static void enter(TuiForm form, String text) {
        text.codePoints().forEach(cp -> form.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, cp)));
    }
    private static void await(BooleanSupplier condition) {
        assertTimeoutPreemptively(Duration.ofSeconds(90), () -> { while (!condition.getAsBoolean()) Thread.sleep(10); });
    }
}
