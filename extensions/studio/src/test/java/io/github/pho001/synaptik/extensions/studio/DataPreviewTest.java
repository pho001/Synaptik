package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchSourceState;
import io.github.pho001.synaptik.execution.run.MetricProgress;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunPublication;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunMetrics;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.execution.run.RunStage;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.ValidationProgress;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.Set;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class DataPreviewTest {
    @TempDir Path directory;

    @Test void independentFilePreviewPreservesLiveCursorSamplerAndExactInt64WithBoundedOutput() throws Exception {
        Path data = directory.resolve("large-integers.batch");
        BatchFiles.save(data, List.of(new TrainingBatch(List.of(
                HostValue.longs(Shape.of(4), 9007199254740993L, Long.MAX_VALUE, 17, 23)), 4)));
        try (var live = DataSources.open(data, null, false, 781, true)) {
            var before = live.source().snapshot();
            var batch = live.source().peek();
            var preview = DataPreview.load(data, null, null, null, false, 781, true, 2);
            String text = String.join("\n", preview.lines());
            assertTrue(text.contains("9007199254740993"));
            assertTrue(text.contains(Long.toString(Long.MAX_VALUE)));
            assertFalse(text.contains("= 17"));
            assertEquals(before, live.source().snapshot());
            assertSame(batch, live.source().peek());
            assertEquals(Set.of(data.toAbsolutePath()), live.paths());
            assertThrows(UnsupportedOperationException.class, () -> preview.lines().clear());
        }
        var mutable = new ArrayList<>(List.of("one"));
        var detached = new DataPreview.Preview(mutable);
        mutable.clear();
        assertEquals(List.of("one"), detached.lines());
    }

    @Test void restoredFilePreviewShowsCurrentBatchAndEofWithoutStartingAnEpoch() throws Exception {
        Path data = batches("cursor.batch", 11, 29);
        try (var source = BatchFiles.open(data, 37, true); var reopened = BatchFiles.open(data)) {
            source.peek();
            source.advance();
            reopened.restore(source.snapshot());
            var before = reopened.snapshot();
            long expected = source.peek().inputs().get(1).toLongArray()[0];
            assertTrue(String.join("\n", DataPreview.peek(reopened, List.of("values", "labels"), 1).lines())
                    .contains(Long.toString(expected)));
            assertEquals(before, reopened.snapshot());
            source.advance();
            reopened.restore(source.snapshot());
            var eof = reopened.snapshot();
            assertTrue(String.join("\n", DataPreview.peek(reopened, List.of(), 1).lines()).contains("EOF:"));
            assertEquals(eof, reopened.snapshot());
            assertNull(reopened.peek());
        }
    }

    @Test void restoredBucketedTextPreviewPreservesEveryChildCursorIncludingEof() throws Exception {
        write("vocabulary.txt", "alpha\nbeta\ngamma\n");
        write("a.txt", "alpha");
        write("b.txt", "alpha beta gamma");
        write("c.txt", "beta gamma");
        write("rows.tsv", "a.txt\t11\nb.txt\t29\nc.txt\t41\n");
        Path path = write("buckets.properties", common("text")
                + "text.vocabulary=vocabulary.txt\ntext.buckets=2,4\ntext.padding=RIGHT\ntext.truncate=REJECT\n"
                + "prefetch=2\nshuffle=true\nseed=13\n");
        var config = PipelineConfig.load(path);
        try (var original = config.open(); var restored = config.open()) {
            original.peek();
            original.advance();
            restored.restore(original.snapshot());
            var before = restored.snapshot();
            var expected = original.peek();
            List<String> lines = DataPreview.peek(restored, config.inputNames(), 4).lines();
            assertTrue(lines.containsAll(TensorValues.preview("input[0] token IDs", expected.inputs().getFirst(), 4)));
            assertEquals(before, restored.snapshot());
            assertArrayEquals(expected.inputs().getFirst().toByteArray(), restored.peek().inputs().getFirst().toByteArray());
            while (original.peek() != null) original.advance();
            restored.restore(original.snapshot());
            var eof = restored.snapshot();
            assertTrue(String.join("\n", DataPreview.peek(restored, config.inputNames(), 4).lines()).contains("EOF:"));
            assertEquals(eof, restored.snapshot());
        }
    }

    @Test void savedRunSelectsTrainingVersusValidationCursorAndRejectsChangedSource() throws Exception {
        Path data = batches("run-data.batch", 11, 29);
        Path checkpoint = directory.resolve("saved.synmodel");
        BatchSourceState training;
        BatchSourceState validation;
        try (var source = BatchFiles.open(data); var valid = BatchFiles.open(data)) {
            while (source.peek() != null) source.advance();
            training = source.snapshot();
            validation = valid.snapshot();
        }
        var metrics = new RunMetrics(RunStage.TRAINING, MetricProgress.empty(),
                Optional.of(new ValidationProgress(0, 2, 2, 0, 0, MetricProgress.empty(List.of("loss")))), Optional.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(),
                java.util.List.of());
        RunFiles.save(checkpoint, new RunCheckpoint(model(), RunOptions.epochs(2), training,
                new RunProgress(2, 2, 0, OptionalDouble.empty(), 0, 0), metrics, Optional.of(validation), Map.of(), RunPublication.empty()));
        byte[] savedBytes = Files.readAllBytes(checkpoint);
        String train = String.join("\n", DataPreview.load(data, null, null, checkpoint, false, 999, true, 1).lines());
        String valid = String.join("\n", DataPreview.load(data, null, null, checkpoint, true, 999, true, 1).lines());
        assertTrue(train.contains("EOF:"));
        assertFalse(valid.contains("EOF:"));
        assertTrue(valid.contains("batch=0/2"));
        assertTrue(valid.contains("11"));
        assertArrayEquals(savedBytes, Files.readAllBytes(checkpoint));
        assertEquals(training, RunFiles.load(checkpoint).source());
        assertEquals(validation, RunFiles.load(checkpoint).validationSource().orElseThrow());
        Path changed = batches("changed.batch", 17, 31);
        assertTrue(assertThrows(IllegalArgumentException.class,
                () -> DataPreview.load(changed, null, null, checkpoint, false, 0, false, 1))
                .getMessage().contains("restore saved preview source"));
        Path trainingOnly = directory.resolve("training-only.synmodel");
        RunFiles.save(trainingOnly, new RunCheckpoint(model(), RunOptions.epochs(2), training,
                new RunProgress(2, 2, 0, OptionalDouble.empty(), 0, 0)));
        assertTrue(assertThrows(IllegalArgumentException.class,
                () -> DataPreview.load(data, null, null, trainingOnly, true, 0, false, 1))
                .getMessage().contains("no validation source cursor"));
    }

    @Test void corruptionAndConcreteTargetMismatchFailRatherThanProduceAPreview() throws Exception {
        Path data = batches("valid.batch", 11, 29);
        Path artifact = directory.resolve("model.synmodel");
        Artifacts.save(artifact, model());
        Path wrong = directory.resolve("wrong-target.batch");
        BatchFiles.save(wrong, List.of(new TrainingBatch(List.of(HostValue.doubles(Shape.scalar(), 1),
                HostValue.doubles(Shape.scalar(), 2)), 1)));
        assertThrows(IllegalArgumentException.class,
                () -> DataPreview.load(wrong, null, artifact, null, false, 0, false, 1));
        Path inference = directory.resolve("inference.synmodel");
        Artifacts.save(inference, model().inferenceOnly());
        assertThrows(IllegalArgumentException.class,
                () -> DataPreview.load(data, null, inference, null, false, 0, false, 1));
        byte[] corrupt = Files.readAllBytes(data);
        corrupt[corrupt.length - 1] ^= 1;
        Files.write(data, corrupt);
        assertThrows(IOException.class, () -> DataPreview.load(data, null, null, null, false, 0, false, 1));
    }

    @Test void textPreviewShowsRawUnknownTextSeparatelyFromPaddedTokenIdsAndExactLabels() throws Exception {
        Path vocabulary = write("vocabulary.txt", "alpha\nbeta\n");
        String prefix = "alpha un\"k\\nown\u007f\nbeta\t\r ";
        String tail = "z".repeat(255 - prefix.length());
        Path sample = write("sample.txt", prefix + tail + "😀q");
        Path manifest = write("rows.tsv", "sample.txt\t9007199254740993\n");
        Path config = write("text.properties", common("text")
                + "text.vocabulary=vocabulary.txt\ntext.length=5\ntext.padding=LEFT\ntext.truncate=RIGHT\n"
                + "text.mask=true\ntext.lengths=true\nprefetch=2\nshuffle=true\nseed=17\n");
        try (var live = DataSources.open(null, config, false, 0, false)) {
            assertEquals(Set.of(config, manifest, vocabulary, sample), live.paths());
            assertThrows(UnsupportedOperationException.class, () -> live.paths().clear());
            var before = live.source().snapshot();
            var expected = live.source().peek().inputs();
            var preview = DataPreview.load(null, config, null, null, false, 0, false, 5);
            String text = String.join("\n", preview.lines());
            assertTrue(preview.source().stream().anyMatch(line -> line.contains("Vocabulary size=4")));
            assertTrue(preview.pipeline().contains("  raw text: \"alpha un\\\"k\\\\nown\\u007f\\nbeta\\t\\r "
                    + tail + "\" (truncated)"));
            assertTrue(preview.pipeline().contains("Source examples in manifest order (not current-batch membership):"));
            assertTrue(preview.pipeline().contains(
                    "  tokenizer=whitespace; Values shows token IDs for the current batch, not these manifest examples"));
            assertTrue(preview.values().stream().noneMatch(line -> line.contains("raw text")));
            assertTrue(text.contains("token IDs"));
            assertTrue(text.contains("token mask"));
            assertTrue(text.contains("token lengths"));
            assertTrue(text.contains("labels/targets"));
            assertTrue(text.contains("9007199254740993"));
            assertArrayEquals(new long[] {0, 2, 1, 3, 1}, expected.getFirst().toLongArray());
            assertEquals(before, live.source().snapshot());
            for (int i = 0; i < expected.size(); i++) {
                assertArrayEquals(expected.get(i).toByteArray(), live.source().peek().inputs().get(i).toByteArray());
            }
        }
    }

    @Test void preparedCharacterVocabularyIsVisibleBeforeTheModelIsCompatible() throws Exception {
        Path words = write("words.txt", "okno\nžába\n");
        var plan = TextSequences.plan(new TextSequences.Request(words, 1, false, 8, 4, directory.resolve("prepared")),
                () -> false, ignored -> {});
        var prepared = TextSequences.create(plan, () -> false, ignored -> {});
        Path inference = directory.resolve("inference.synmodel");
        Artifacts.save(inference, model().inferenceOnly());

        var options = CliOptions.parse("preview", "--data", prepared.batches().toString(), "--model", inference.toString());
        var preview = DataInspector.load(options, false).preview();
        assertTrue(preview.source().contains("Vocabulary size: 9 (includes PAD and UNK)"));
        assertTrue(preview.schema().getFirst().startsWith("Error: Training signature"));

        Files.writeString(prepared.vocabulary(), "id\tsymbol\tcode_point\n4\tx\tU+0078\n");
        var damaged = DataPreview.load(prepared.batches(), null, null, null, false, 0, false, 1);
        assertTrue(damaged.source().stream().anyMatch(line -> line.startsWith("Vocabulary size: unavailable")));
    }

    @Test void numericPreviewShowsCurrentBatchWithoutDecodingLaterManifestRows() throws Exception {
        Path first = write("first.txt", "987654321");
        Path later = write("later.txt", "not a number");
        write("rows.tsv", "first.txt\t7\nlater.txt\t9\n");
        Path config = write("numeric.properties", common("numeric") + "numeric.dtype=INT64\nnumeric.shape=\n");
        var preview = DataPreview.load(null, config, null, null, false, 0, false, 1);
        assertTrue(preview.values().stream().anyMatch(line -> line.contains("987654321")));
        assertTrue(preview.pipeline().contains("sample[0] " + first));
        assertTrue(preview.pipeline().contains("sample[1] " + later));
        assertTrue(preview.source().contains("Cursor and sampler state unchanged"));
    }

    @Test void imagePreviewShowsOriginalAndTransformedGeometryWithoutTouchingAugmentationState() throws Exception {
        var image = new BufferedImage(2, 1, BufferedImage.TYPE_INT_RGB);
        image.setRGB(0, 0, 0xff0000);
        image.setRGB(1, 0, 0x0000ff);
        Path firstSample = directory.resolve("z.png");
        Path secondSample = directory.resolve("a.png");
        ImageIO.write(image, "png", firstSample.toFile());
        Files.copy(firstSample, secondSample);
        Files.copy(firstSample, directory.resolve("m.png"));
        write("rows.tsv", "z.png\t7\na.png\t8\nm.png\t9\n");
        Path config = write("image.properties", common("image")
                + "image.layout=CHW\nimage.width=1\nimage.height=2\nimage.scale=1\nimage.offset=-0.5\n"
                + "image.flip.horizontal=0.5\nprefetch=2\nshuffle=true\nseed=37\n");
        try (var live = DataSources.open(null, config, false, 0, false)) {
            var before = live.source().snapshot();
            byte[] expected = live.source().peek().inputs().getFirst().toByteArray();
            var preview = DataPreview.load(null, config, null, null, false, 0, false, 2);
            assertEquals(preview, DataPreview.load(null, config, null, null, false, 0, false, 2));
            String header = "Source examples in manifest order (not current-batch membership):";
            int examplesStart = preview.pipeline().indexOf(header);
            assertTrue(examplesStart >= 0);
            assertEquals(List.of(header,
                    "sample[0] " + firstSample,
                    "  decoded image: 2x1; channels=4 ARGB8 sRGB; pipeline channels=3 RGB",
                    "  output: 1x2; layout=CHW; resize=true; scale=1.0; offset=-0.5; horizontal flip probability=0.5",
                    "sample[1] " + secondSample,
                    "  decoded image: 2x1; channels=4 ARGB8 sRGB; pipeline channels=3 RGB",
                    "  output: 1x2; layout=CHW; resize=true; scale=1.0; offset=-0.5; horizontal flip probability=0.5",
                    "Further source examples omitted (3 total)"), preview.pipeline().subList(examplesStart, preview.pipeline().size()));
            assertTrue(preview.values().stream().anyMatch(line -> line.contains("image pixels")));
            assertEquals(before, live.source().snapshot());
            assertArrayEquals(expected, live.source().peek().inputs().getFirst().toByteArray());
        }
        Files.writeString(firstSample, "not an image");
        assertThrows(IOException.class, () -> DataPreview.load(null, config, null, null, false, 0, false, 2));
    }

    @Test void previewLimitAndSourceAdmissionRejectAmbiguityWithoutOpeningInputs() {
        assertThrows(IllegalArgumentException.class, () -> DataSources.open(null, null, false, 0, false));
        assertThrows(IllegalArgumentException.class,
                () -> DataSources.open(Path.of("a"), Path.of("b"), false, 0, false));
        assertThrows(IllegalArgumentException.class,
                () -> DataPreview.load(Path.of("missing"), null, null, null, false, 0, false, 257));
    }

    private Path batches(String name, long... labels) throws IOException {
        Path path = directory.resolve(name);
        var batches = new ArrayList<TrainingBatch>();
        for (long label : labels) batches.add(new TrainingBatch(List.of(
                HostValue.doubles(Shape.scalar(), label), HostValue.longs(Shape.scalar(), label)), 1));
        BatchFiles.save(path, batches);
        return path;
    }

    private String common(String reader) {
        return "reader=" + reader + "\nmanifest=rows.tsv\nbatch.size=1\nbatch.last=REQUIRE_FULL\n"
                + "target.dtype=INT64\ntarget.shape=\n";
    }

    private Path write(String name, String content) throws IOException {
        return Files.writeString(directory.resolve(name), content);
    }

    private static ModelArtifact model() {
        var weight = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var total = Tensor.input(DataType.FLOAT64, Shape.scalar());
        var count = Tensor.input(DataType.INT64, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var parameters = Map.of("weight", weight);
        var state = StateSnapshot.of(schema, Map.of("weight", HostValue.doubles(Shape.scalar(), 1).toByteArray()));
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(weight)).withInputs(List.of(weight)),
                schema, parameters, Map.of());
        var request = new TrainingRequest(total.mul(weight), List.of(total, count), schema, parameters, List.of("weight"));
        var step = TrainingStep.capture(request, new Sgd(.01));
        var evaluationPorts = List.of(total, count);
        var evaluationGraph = StateCapture.capture(CaptureRequest.forward(evaluationPorts).withInputs(evaluationPorts),
                new StateSchema(List.of()), Map.of(), Map.of());
        var evaluation = new EvaluationProgram(evaluationGraph, List.of("loss"));
        return new ModelArtifact(new ModelProgram(inference, Optional.of(step), Map.of(), Optional.of(evaluation)), step.initialState(state));
    }
}
