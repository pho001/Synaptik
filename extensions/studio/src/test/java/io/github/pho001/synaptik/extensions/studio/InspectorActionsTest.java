package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunPublication;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.io.IOException;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

/** Cold form admission and real save-as behavior, without opening a numerical owner. */
class InspectorActionsTest {
    @TempDir Path directory;

    @Test void inferenceOnlyInspectorRequiresSelectingAnotherModelBeforeTraining() {
        var document = ArtifactInspection.from(trainingModel().inferenceOnly(), null, "not a filesystem path");
        var options = CliOptions.parse("inspect", "--model", directory.resolve("inference.synmodel").toString());
        TuiForm form = TuiForm.forArtifact("train", options, document);
        form.value("data", directory.resolve("train.batches"));
        assertEquals("model", form.selectedName());
        assertEquals("", form.selectedValue());
        assertThrows(IllegalArgumentException.class, form::options);
        Path replacement = directory.resolve("training.synmodel");
        form.selectedValue(replacement.toString());
        assertEquals(replacement, form.options().model());
    }

    @Test void prefilledTrainingFormCanSwitchBothSourcesWithoutLeakingSamplerSettings() {
        Path model = directory.resolve("model.synmodel"), data = directory.resolve("data"), validation = directory.resolve("validation");
        var initial = CliOptions.parse("train", "--model", model.toString(), "--data", data.toString(),
                "--validation-data", validation.toString(), "--epochs", "7", "--seed", "43", "--shuffle", "--start-paused",
                "--checkpoint", directory.resolve("run.out").toString(), "--save-model", directory.resolve("model.out").toString(),
                "--save-inference", directory.resolve("inference.out").toString());
        TuiForm form = TuiForm.forArtifact("train", initial, ArtifactInspection.from(trainingModel(), null, "model"));
        assertEquals(initial.model(), form.options().model());
        assertEquals(initial.data(), form.options().data());
        form.focus("data");
        assertEquals("data", form.selectedName());
        form.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, 21));
        form.focus("pipeline");
        assertEquals("pipeline", form.selectedName());
        Path pipeline = directory.resolve("train.properties");
        form.selectedValue(pipeline.toString());
        form.focus("validation-data");
        form.selectedValue("");
        form.focus("validation-pipeline");
        Path evaluation = directory.resolve("validation.properties");
        form.selectedValue(evaluation.toString());
        var switched = form.options();
        assertEquals(pipeline, switched.pipeline());
        assertNull(switched.data());
        assertEquals(evaluation, switched.validationPipeline());
        assertNull(switched.validationData());
        assertEquals(0, switched.seed());
        assertFalse(switched.shuffle());
        assertEquals(7, switched.epochs());
        assertTrue(switched.startPaused());
        assertEquals(initial.checkpoint(), switched.checkpoint());
        assertEquals(initial.saveModel(), switched.saveModel());
        assertEquals(initial.saveInference(), switched.saveInference());
        form.focus("pipeline");
        form.selectedValue("");
        form.focus("data");
        form.selectedValue(data.toString());
        assertEquals(43, form.options().seed());
        assertTrue(form.options().shuffle());
    }

    @Test void savedRunPrefillsResumeButASeparateFreshPlanUsesOnlyTheModel() {
        var checkpoint = checkpoint();
        Path run = directory.resolve("saved.synmodel");
        var initial = CliOptions.parse("inspect", "--run", run.toString());
        var document = ArtifactInspection.from(checkpoint.model(), checkpoint, "arbitrary display title");
        TuiForm inspection = new TuiForm("inspect", initial);
        assertEquals("run", inspection.selectedName());
        assertEquals(run.toString(), inspection.selectedValue());
        TuiForm resume = TuiForm.forArtifact("resume", initial, document);
        resume.value("pipeline", directory.resolve("matching.properties"));
        assertEquals(run, resume.options().run());
        assertNull(resume.options().model());
        assertEquals("resume", resume.options().command());
        assertEquals("Completed epochs: 1 | target: 8 | remaining: 7", resume.epochSummary());
        var epochSummary = new io.github.pho001.synaptik.execution.run.EpochMetrics(2, checkpoint.metrics().training(),
                        Optional.empty(), OptionalDouble.empty());
        var completedMetrics = new io.github.pho001.synaptik.execution.run.RunMetrics(
                io.github.pho001.synaptik.execution.run.RunStage.TRAINING, checkpoint.metrics().training(), Optional.empty(),
                Optional.of(epochSummary),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                java.util.List.of(io.github.pho001.synaptik.execution.run.LossPoint.from(epochSummary)));
        var completed = new RunCheckpoint(checkpoint.model(), checkpoint.options(),
                new BatchSourceState("training-v1", "content-sha", 2, 3, new byte[0]), checkpoint.progress(), completedMetrics, Optional.empty(), Map.of(), RunPublication.empty());
        resume.rememberRun(completed);
        assertEquals("Completed epochs: 3 | target: 8 | remaining: 5", resume.epochSummary());
        resume.value("epochs", "9");
        assertEquals("Completed epochs: 3 | target: 9 | remaining: 6", resume.epochSummary());
        var editor = new ConfigurationEditor(resume);
        assertTrue(editor.frame(100, 20, "").lines().stream().anyMatch(line ->
                line.toString().contains("Completed epochs: 3 | target: 9 | remaining: 6")));
        assertTrue(editor.details().lines().contains(resume.epochSummary()));
        resume.value("epochs", "");
        assertEquals("Completed epochs: 3 | target: 8 | remaining: 5", resume.epochSummary());
        resume.value("epochs", "bad");
        assertTrue(resume.epochSummary().contains("target: invalid"));
        resume.value("run", directory.resolve("another.synmodel"));
        assertNull(resume.savedProgress(), "progress for a previous path must not appear for another checkpoint");

        TuiForm fresh = TuiForm.forArtifact("train", initial, document);
        fresh.value("data", directory.resolve("new.batches"));
        assertEquals(run, fresh.options().model());
        assertNull(fresh.options().run());
        assertEquals("train", fresh.options().command());
    }

    @Test void storedSaveAsWritesExactRunAndTrainingStateWhileInferenceDropsTraining() throws Exception {
        var checkpoint = checkpoint();
        Path input = directory.resolve("input.synmodel");
        RunFiles.save(input, checkpoint);
        var initial = CliOptions.parse("inspect", "--run", input.toString());
        var document = ArtifactInspection.load(null, input);
        byte[] before = Files.readAllBytes(input);
        Path run = directory.resolve("copy-run.synmodel"), model = directory.resolve("copy.synmodel"), inference = directory.resolve("inference.synmodel");
        assertEquals(run, document.saveAs(initial, 'w', run));
        assertEquals(model, document.saveAs(initial, 'm', model));
        assertEquals(inference, document.saveAs(initial, 'i', inference));
        var restored = RunFiles.load(run);
        assertEquals(checkpoint.options(), restored.options());
        assertEquals(checkpoint.progress(), restored.progress());
        assertEquals(checkpoint.source(), restored.source());
        var savedModel = Artifacts.load(model);
        assertTrue(savedModel.program().training().isPresent());
        assertTrue(RunFiles.decode(savedModel).isEmpty());
        assertArrayEquals(checkpoint.model().state().data("p").toArray(ValueLayout.JAVA_BYTE),
                savedModel.state().data("p").toArray(ValueLayout.JAVA_BYTE));
        var savedInference = Artifacts.load(inference);
        assertTrue(savedInference.program().training().isEmpty());
        assertTrue(RunFiles.decode(savedInference).isEmpty());
        assertArrayEquals(savedModel.state().data("p").toArray(ValueLayout.JAVA_BYTE),
                savedInference.state().data("p").toArray(ValueLayout.JAVA_BYTE));
        assertArrayEquals(before, Files.readAllBytes(input));
    }

    @Test void revisionSaveAsRebasesContinuationAndCanReplaceAnExistingFile() throws Exception {
        Path source = ExperimentFixture.checkpoint(directory);
        Path data = directory.resolve("source.synbatches");
        var checkpoint = RunFiles.load(source);
        var configuration = new HashMap<>(checkpoint.configuration());
        configuration.put("training.data", "@/" + data.getFileName());
        RunFiles.save(source, checkpoint.withConfiguration(configuration));

        var original = ArtifactInspection.open(source).document();
        byte[] sourceBytes = Files.readAllBytes(source);
        Path destination = directory.resolve("revisions/renamed.synmodel");
        var saved = ArtifactInspection.publishRevisionAs(destination, original.model(), source, original.version(), null);
        assertEquals(destination, saved.options().run());
        assertNull(saved.options().model());

        var restored = RunFiles.load(destination);
        assertEquals(data.toRealPath(), RunFiles.resolvePath(restored.configuration(), "training.data", destination));
        assertEquals(original.run().progress(), restored.progress());
        assertEquals(original.run().source(), restored.source());
        var publication = saved.document().run();
        assertEquals(restored.source(), publication.source());
        assertEquals(restored.publication().directory(), publication.publication().directory());
        assertEquals(restored.publication().opening(), publication.publication().opening());
        assertEquals(restored.publication().opening().orElseThrow().version(), saved.document().version());

        var replaced = ArtifactInspection.publishRevisionAs(
                destination, original.model().withoutRunSection(), source, original.version(), saved.document().version());
        assertNull(replaced.document().run());
        assertTrue(Artifacts.load(destination).runSection().isEmpty());
        assertArrayEquals(sourceBytes, Files.readAllBytes(source));
    }

    @Test void aLiveRunCannotReplaceItsMonitoredBestWithACopy() throws Exception {
        var best = directory.resolve("newdir/best.synmodel");
        var source = directory.resolve("active.synmodel");
        var data = ExperimentFixture.batches(directory.resolve("train.synbatches"), 3);
        var options = RunOptions.epochs(1).monitor(ValidationMonitor.minimize("loss").saveBest(best));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var train = BatchFiles.open(data); var valid = BatchFiles.open(data);
             var runner = TrainingRunner.create(Execution.on(runtime), ExperimentFixture.model(), train, valid, options)) {
            RunFiles.save(source, runner.checkpoint());
        }
        var original = ArtifactInspection.open(source);
        var document = original.document();
        assertFalse(Files.exists(best.getParent()));
        assertThrows(IOException.class, () -> document.saveAs(original.options(), 'w', best));
        assertFalse(Files.exists(best));
        Artifacts.save(best, ExperimentFixture.model());
        var version = Artifacts.open(best).version();
        assertThrows(IOException.class, () -> document.saveAs(original.options(), 'w', best));
        assertThrows(IOException.class, () -> ArtifactInspection.publishRevisionAs(
                best, document.model(), source, document.version(), version));
        assertEquals(version, Artifacts.open(best).version());
        assertNull(ArtifactInspection.publishRevisionAs(
                best, document.model().withoutRunSection(), source, document.version(), version).document().run());
    }

    @Test void aFileCreatedOrChangedAfterChoosingTheDestinationWins() throws Exception {
        var path = directory.resolve("race.synmodel");
        var model = ExperimentFixture.model();
        Files.writeString(path, "another writer");
        assertThrows(IOException.class, () -> ArtifactInspection.publishRevisionAs(path, model, null, null, null));
        var version = Artifacts.versionToken(path);
        Files.writeString(path, "changed");
        assertThrows(IOException.class, () -> ArtifactInspection.publishRevisionAs(path, model, null, null, version));
        assertEquals("changed", Files.readString(path));
    }

    @Test void storedSaveAsAcceptsTheOriginalDestinationAndRejectsMissingRunState() throws Exception {
        Path input = directory.resolve("model.synmodel"), alias = directory.resolve("same-model.synmodel");
        Artifacts.save(input, trainingModel());
        Files.createLink(alias, input);
        var options = CliOptions.parse("inspect", "--model", input.toString());
        var document = ArtifactInspection.from(Artifacts.load(input), null, "display caption, not a source path");
        byte[] before = Files.readAllBytes(input);
        var profile = io.github.pho001.synaptik.extensions.onnx.Onnx.ExportOptions.DEFAULT;
        assertThrows(IOException.class, () -> document.saveAs(options, 'm', input));
        assertEquals(input, document.saveAs(options, 'm', input, Artifacts.versionToken(input), profile).path());
        assertEquals(alias, document.saveAs(options, 'i', alias, Artifacts.versionToken(alias), profile).path());
        assertTrue(Artifacts.load(alias).program().training().isEmpty());
        Path nonexistent = directory.resolve("not-a-run.synmodel");
        assertThrows(IllegalArgumentException.class, () -> document.saveAs(options, 'w', nonexistent));
        assertFalse(Files.exists(nonexistent));
        assertArrayEquals(before, Files.readAllBytes(input));
    }

    @Test void storedSaveAsProtectsSavedBatchAndFrozenValidationPipelineInputs() throws Exception {
        Path run = ExperimentFixture.checkpoint(directory);
        Path batches = directory.resolve("source.synbatches");
        Path alias = Files.createLink(directory.resolve("batches-alias"), batches);
        Path sample = Files.writeString(directory.resolve("sample.txt"), "3");
        Path manifest = Files.writeString(directory.resolve("rows.tsv"), "sample.txt\t0\n");
        Path pipeline = Files.writeString(directory.resolve("validation.properties"), "changed on disk");
        var saved = RunFiles.load(run);
        var configuration = new HashMap<>(saved.configuration());
        configuration.put("validation.pipeline", pipeline.toString());
        Map.of("reader", "numeric", "manifest", "rows.tsv", "batch.size", "1", "batch.last", "REQUIRE_FULL",
                "target.dtype", "FLOAT64", "target.shape", "1", "numeric.dtype", "FLOAT64", "numeric.shape", "1")
                .forEach((key, value) -> configuration.put("validation.property." + key, value));
        RunFiles.save(run, saved.withConfiguration(configuration));
        var opened = ArtifactInspection.open(run);
        assertNull(opened.options().data());

        for (Path input : List.of(batches, alias, pipeline, manifest, sample)) {
            byte[] original = Files.readAllBytes(input);
            var failure = assertThrows(IllegalArgumentException.class,
                    () -> opened.document().saveAs(opened.options(), 'm', input));
            assertTrue(failure.getMessage().contains("overwrite"), failure.getMessage());
            assertArrayEquals(original, Files.readAllBytes(input));
        }
        Files.delete(manifest);
        Path exported = directory.resolve("fresh.synmodel");
        assertEquals(exported, opened.document().saveAs(opened.options(), 'm', exported));
        assertTrue(Artifacts.hasHeader(exported));
    }

    private static RunCheckpoint checkpoint() {
        return new RunCheckpoint(trainingModel(), RunOptions.epochs(8),
                new BatchSourceState("training-v1", "content-sha", 1, 0, new byte[]{9, 8, 7}),
                new RunProgress(3, 7, 123, OptionalDouble.of(1.25), 4.25, 3));
    }

    private static ModelArtifact trainingModel() {
        Tensor parameter = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("p", StateRole.PARAMETER, descriptor)));
        var optimizer = new Sgd(.1);
        var request = new TrainingRequest(parameter.mul(parameter), List.of(), schema, Map.of("p", parameter), List.of("p"));
        var step = TrainingStep.capture(request, optimizer);
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(parameter)).withInputs(List.of(parameter)),
                schema, Map.of("p", parameter), Map.of());
        byte[] raw = ByteBuffer.allocate(8).order(ByteOrder.nativeOrder()).putDouble(2).array();
        return new ModelArtifact(new ModelProgram(inference, Optional.of(step), Map.of()),
                step.initialState(StateSnapshot.of(schema, Map.of("p", raw))));
    }
}
