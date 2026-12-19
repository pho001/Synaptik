package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.ManifestRow;
import io.github.pho001.synaptik.data.sampling.SplitOrder;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CancellationException;
import java.util.concurrent.atomic.AtomicBoolean;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class DataSplitsTest {
    @TempDir Path directory;
    @Test void randomPartitionSeparatesIndividualSamplesAndPreservesExactInputTargetPairs() throws Exception {
        Path source = batches("source", false);
        byte[] original = Files.readAllBytes(source);
        var plan = DataSplits.plan(request(source, false, "split", .4, List.of(0, 0)));
        assertEquals(6, plan.trainingSamples()); assertEquals(4, plan.validationSamples());
        var result = DataSplits.create(plan, () -> false, ignored -> {});
        var train = values(result.training()); var valid = values(result.validation());
        assertEquals(6, train.size());
        assertEquals(List.of(1L, 2L, 8L, 9L), valid);
        assertTrue(java.util.Collections.disjoint(train, valid));
        var all = new HashSet<>(train); all.addAll(valid); assertEquals(10, all.size());
        assertArrayEquals(original, Files.readAllBytes(source));
        var repeated = DataSplits.create(DataSplits.plan(request(source, false, "again", .4, List.of(0, 0))), () -> false, ignored -> {});
        assertEquals(valid, values(repeated.validation()));
        try (var data = BatchFiles.open(result.training())) {
            data.peek(); data.advance(); var saved = data.snapshot(); var expected = data.peek().inputs().getFirst().toByteArray();
            try (var resumed = BatchFiles.open(result.training())) {
                resumed.restore(saved); assertArrayEquals(expected, resumed.peek().inputs().getFirst().toByteArray());
            }
        }
    }
    @Test void nonLeadingSampleAxesAndOrderedSplitsPreserveTensorLayout() throws Exception {
        Path source = batches("sequence", true);
        var request = new DataSplits.Request(source, false, directory.resolve("ordered"), .4, 7, SplitOrder.ORDERED, List.of(1, 0));
        var result = DataSplits.create(DataSplits.plan(request), () -> false, ignored -> {});
        try (var valid = BatchFiles.open(result.validation())) {
            assertArrayEquals(new long[]{6,7,106,107,206,207}, valid.peek().inputs().getFirst().toLongArray());
            assertArrayEquals(new long[]{1006,1007}, valid.peek().inputs().getLast().toLongArray());
            assertArrayEquals(new long[]{3,2}, valid.inputSignatures().getFirst().getFirst().shape().toLongArray());
        }
    }
    @Test void ambiguousSampleAxisRequiresAnExplicitChoiceAndCountsAreReviewedAfterRounding() throws Exception {
        Path source = directory.resolve("ambiguous");
        BatchFiles.save(source, java.util.stream.IntStream.range(0, 5).mapToObj(i -> new TrainingBatch(List.of(HostValue.ints(Shape.of(2,2), i,i,i,i)), 2)).toList());
        assertTrue(assertThrows(java.io.IOException.class, () -> DataSplits.plan(request(source, false, "out", .3, List.of()))).getMessage().contains("Ambiguous"));
        var plan = DataSplits.plan(request(source, false, "out", .3, List.of(0)));
        assertEquals(4, plan.validationSamples()); assertEquals(6, plan.trainingSamples());
    }

    @Test void rejectsDifferentConcreteSignaturesBeforePlanningFixedLaneCopies() throws Exception {
        Path path = directory.resolve("variable.synbatches");
        var first = new TrainingBatch(List.of(HostValue.longs(Shape.of(2, 1), 1, 2)), 2);
        var second = new TrainingBatch(List.of(HostValue.longs(Shape.of(2, 2), 3, 4, 5, 6)), 2);
        BatchFiles.writeVariable(path, 2, List.of(first, second));
        var request = request(path, false, "split", .5, List.of(0));
        assertTrue(assertThrows(java.io.IOException.class, () -> DataSplits.plan(request)).getMessage().contains("one fixed batch signature"));
        assertFalse(Files.exists(request.destination()));
    }
    @Test void aRestorableSameSizedNativeRecordReplacementCannotEnterTheSplit() throws Exception {
        Path source = batches("split-source.synbatch", false);
        byte[] reviewed = Files.readAllBytes(source);
        var alternateBatches = new ArrayList<TrainingBatch>();
        try (var original = BatchFiles.open(source)) {
            for (TrainingBatch batch; (batch = original.peek()) != null; original.advance()) alternateBatches.add(batch);
        }
        alternateBatches.set(2, new TrainingBatch(List.of(HostValue.longs(Shape.of(2, 1), 44, 55),
                HostValue.longs(Shape.of(2), 1044, 1055)), 2));
        Path alternate = directory.resolve("alternate.synbatch");
        BatchFiles.save(alternate, alternateBatches);
        byte[] changed = Files.readAllBytes(alternate);
        assertEquals(reviewed.length, changed.length);

        var request = new DataSplits.Request(source, false, directory.resolve("native-split"), .4, 0,
                SplitOrder.ORDERED, List.of(0, 0));
        var plan = DataSplits.plan(request);
        var replaced = new AtomicBoolean();
        var failure = assertThrows(IOException.class, () -> DataSplits.create(plan, () -> false, progress -> {
            try {
                if (progress.completed() == 2 && replaced.compareAndSet(false, true)) Files.write(source, changed);
                // Without pinned record digests the tainted batch would be copied and this would hide it at final revalidation.
                if (progress.completed() == plan.trainingSamples()) Files.write(source, reviewed);
            } catch (IOException error) {
                throw new UncheckedIOException(error);
            }
        }));
        assertTrue(replaced.get());
        assertTrue(failure.getMessage().contains("Batch record 2 changed since split review"), failure::getMessage);
        assertUnpublished(plan);
    }

    @Test void splitReviewAcceptsEquivalentSettingsButRejectsDifferentBatchGeometry() throws Exception {
        Path source = pipeline();
        var request = new DataSplits.Request(source, true, directory.resolve("normalized-split"), .4, 41,
                SplitOrder.ORDERED, List.of());
        var plan = DataSplits.plan(request);
        String equivalent = Files.readString(source).replace("batch.size=1", "batch.size=01")
                .replace("target.shape=1", "target.shape=01").replace("seed=17", "seed=29\nprefetch=2");
        Files.writeString(source, equivalent.replace("batch.size=01", "batch.size=2"));
        assertThrows(IOException.class, () -> DataSplits.create(plan, () -> false, ignored -> {}));
        assertUnpublished(plan);

        Files.writeString(source, equivalent);
        assertEquals(plan.identity(), DataSplits.plan(request).identity());
        var result = DataSplits.create(plan, () -> false, ignored -> {});
        try (var training = PipelineConfig.load(result.training()).open();
             var validation = PipelineConfig.load(result.validation()).open()) {
            assertEquals(6, training.examplesPerEpoch());
            assertEquals(4, validation.examplesPerEpoch());
            assertArrayEquals(new long[]{6}, validation.peek().inputs().getFirst().toLongArray());
        }
    }

    @Test void physicalSplitIdentityDistinguishesVocabularyBytesWithTheSameTokenIds() throws Exception {
        Path source = bucketedText("REQUIRE_FULL", 1, 2, 1, 2, 1, 2, 1, 2);
        var request = new DataSplits.Request(source, true, directory.resolve("vocabulary-newlines"), .5, 0,
                SplitOrder.ORDERED, List.of());
        var review = DataSplits.plan(request);
        var vocabulary = directory.resolve("vocabulary.txt");
        try (var before = PipelineConfig.load(source).open()) {
            Files.writeString(vocabulary, Files.readString(vocabulary).replace("\n", "\r\n"));
            try (var after = PipelineConfig.load(source).open()) {
                after.restore(before.snapshot());
            }
        }
        var updated = DataSplits.plan(request);
        assertNotEquals(review.identity(), updated.identity());
        assertThrows(IOException.class, () -> DataSplits.create(review, () -> false, ignored -> {}));
        assertUnpublished(review);
        assertEquals(4, DataSplits.create(updated, () -> false, ignored -> {}).validationSamples());
    }

    @Test void pipelineCopiesRawSamplesAndCanBeReopenedWithoutTheOriginalCorpus() throws Exception {
        Path source = pipeline();
        var result = DataSplits.create(DataSplits.plan(request(source, true, "pipeline-split", .4, List.of())), () -> false, ignored -> {});
        assertEquals(14, result.files());
        assertEquals(List.of("1", "2", "8", "9"), manifestTargets(result.validation()));
        var config = PipelineConfig.load(result.training());
        assertEquals("true", config.configuration().get("shuffle"));
        assertEquals("false", PipelineConfig.load(result.validation()).configuration().get("shuffle"));
        for (int i = 0; i < 10; i++) Files.delete(directory.resolve("sample" + i));
        Files.delete(source); Files.delete(directory.resolve("rows.tsv"));
        try (var sourceData = config.open()) {
            sourceData.peek(); sourceData.advance(); var state = sourceData.snapshot();
            var expected = sourceData.peek().inputs().getFirst().toByteArray();
            try (var resumed = PipelineConfig.load(result.training()).open()) {
                resumed.restore(state); assertArrayEquals(expected, resumed.peek().inputs().getFirst().toByteArray());
            }
        }
    }
    @Test void textVocabularyAndImageAugmentationAreSeparatedWithTheRawFiles() throws Exception {
        Path text = pipeline();
        Files.writeString(directory.resolve("vocabulary.txt"), "hello\nworld\n");
        for (int i = 0; i < 10; i++) Files.writeString(directory.resolve("sample" + i), "hello world");
        Files.writeString(text, Files.readString(text).replace("reader=numeric", "reader=text")
                .replace("numeric.dtype=INT64\nnumeric.shape=1", "text.vocabulary=vocabulary.txt\ntext.length=3\ntext.padding=RIGHT\ntext.truncate=REJECT\ntext.mask=true\ntext.lengths=true"));
        var result = DataSplits.create(DataSplits.plan(request(text, true, "text-split", .4, List.of())), () -> false, ignored -> {});
        assertEquals(16, result.files());
        Files.delete(directory.resolve("vocabulary.txt"));
        try (var source = PipelineConfig.load(result.validation()).open()) {
            assertArrayEquals(new long[]{2,3,0}, source.peek().inputs().getFirst().toLongArray());
            assertEquals(4, source.inputSignatures().getFirst().size());
        }
        var image = new java.awt.image.BufferedImage(2,1,java.awt.image.BufferedImage.TYPE_INT_RGB);
        image.setRGB(0,0,0xff0000); image.setRGB(1,0,0x0000ff);
        var manifest = new StringBuilder();
        for (int i = 0; i < 4; i++) {
            var path = directory.resolve("image" + i + ".png"); javax.imageio.ImageIO.write(image, "PNG", path.toFile());
            manifest.append(path.getFileName()).append("\t0\n");
        }
        Files.writeString(directory.resolve("images.tsv"), manifest);
        Path config = directory.resolve("images.properties");
        Files.writeString(config, "reader=image\nmanifest=images.tsv\nbatch.size=1\nbatch.last=REQUIRE_FULL\ntarget.dtype=INT64\ntarget.shape=1\nimage.shape=3,1,2\nimage.layout=CHW\nimage.scale=1\nimage.offset=0\nimage.flip.horizontal=1\n");
        var images = DataSplits.create(DataSplits.plan(request(config, true, "image-split", .5, List.of())), () -> false, ignored -> {});
        assertEquals("1", PipelineConfig.load(images.training()).configuration().get("image.flip.horizontal"));
        assertEquals("0", PipelineConfig.load(images.validation()).configuration().get("image.flip.horizontal"));
    }
    @Test void cancellationAndSourceChangesNeverPublishPartialPairsOrTouchOriginals() throws Exception {
        Path source = pipeline(); byte[] original = Files.readAllBytes(directory.resolve("sample0"));
        var plan = DataSplits.plan(request(source, true, "cancelled", .4, List.of()));
        var cancel = new AtomicBoolean();
        assertThrows(CancellationException.class, () -> DataSplits.create(plan, cancel::get, progress -> cancel.set(true)));
        assertUnpublished(plan);
        assertArrayEquals(original, Files.readAllBytes(directory.resolve("sample0")));
        Files.writeString(directory.resolve("sample0"), "999");
        assertThrows(IOException.class, () -> DataSplits.create(plan, () -> false, ignored -> {}));
        assertUnpublished(plan);
    }

    @Test void restoredSameLengthSourceEditStillRejectsCopiedBytes() throws Exception {
        Path source = pipeline();
        Path laterSample = directory.resolve("sample9");
        byte[] original = Files.readAllBytes(laterSample);
        var restored = new AtomicBoolean();
        var plan = DataSplits.plan(request(source, true, "changed-during-copy", .4, List.of()));
        assertThrows(IOException.class, () -> DataSplits.create(plan, () -> false, progress -> {
            try {
                if (progress.completed() == 1) {
                    Files.writeString(laterSample, "8");
                    assertEquals(original.length, Files.size(laterSample));
                } else if (progress.completed() == plan.samples()) {
                    assertEquals("8", Files.readString(laterSample));
                    Files.write(laterSample, original);
                    restored.set(true);
                }
            } catch (IOException failure) {
                throw new UncheckedIOException(failure);
            }
        }));
        assertTrue(restored.get(), "Source bytes must be restored after the last sample is copied");
        assertArrayEquals(original, Files.readAllBytes(laterSample));
        assertUnpublished(plan);
        assertEquals(plan.identity(), DataSplits.plan(plan.request()).identity());
    }

    @Test void anAlreadyCopiedSampleChangedAtTheEndInvalidatesTheOriginalReview() throws Exception {
        Path config = pipeline();
        var plan = DataSplits.plan(request(config, true, "source-changed-after-copy", .4, List.of()));
        var failure = assertThrows(IOException.class, () -> DataSplits.create(plan, () -> false, progress -> {
            if (progress.completed() != plan.samples()) return;
            try {
                Files.writeString(directory.resolve("sample0"), "1");
            } catch (IOException error) {
                throw new UncheckedIOException(error);
            }
        }));
        assertEquals("Source changed since split review; review again", failure.getMessage());
        assertUnpublished(plan);
    }

    @Test void aGrowingSampleIsRejectedDuringCopyBeforeItCanBeReportedAsWritten() throws Exception {
        Path config = pipeline();
        Path growing = directory.resolve("sample1");
        var plan = DataSplits.plan(request(config, true, "grown-during-copy", .4, List.of()));
        var failure = assertThrows(IOException.class, () -> DataSplits.create(plan, () -> false, progress -> {
            assertEquals(1, progress.completed(), "The grown sample cannot be reported as copied");
            try {
                Files.writeString(growing, "11");
            } catch (IOException error) {
                throw new UncheckedIOException(error);
            }
        }));
        assertTrue(failure.getMessage().contains("Source grew since split review"), failure::getMessage);
        assertUnpublished(plan);
    }

    @Test void aGrowingVocabularyIsRejectedAgainstTheReviewedByteBudget() throws Exception {
        Path config = bucketedText("DROP", 1, 2, 1, 2, 1, 2, 1, 2);
        var plan = DataSplits.plan(request(config, true, "grown-vocabulary", .5, List.of()));
        var failure = assertThrows(IOException.class, () -> DataSplits.create(plan, () -> false, progress -> {
            if (progress.completed() != plan.samples()) return;
            try {
                Files.writeString(directory.resolve("vocabulary.txt"), "extra\n", java.nio.file.StandardOpenOption.APPEND);
            } catch (IOException error) {
                throw new UncheckedIOException(error);
            }
        }));
        assertTrue(failure.getMessage().contains("Source grew since split review"), failure::getMessage);
        assertUnpublished(plan);
    }

    @Test void overlongBucketSampleIsReportedBeforeLaterInvalidUtf8() throws Exception {
        Path config = bucketedText("REQUIRE_FULL", 1, 3, 2, 1);
        Files.write(directory.resolve("text2"), new byte[]{(byte) 0xff});
        var request = request(config, true, "invalid-bucket-sample", .5, List.of());
        var preview = assertThrows(IOException.class, () -> DataSplits.plan(request));
        assertTrue(preview.getMessage().contains("sample[1]"), preview::getMessage);
        var open = assertThrows(IllegalArgumentException.class, () -> PipelineConfig.load(config).open());
        assertTrue(open.getMessage().contains("Text sample exceeds largest bucket: 1"), open::getMessage);
        assertFalse(Files.exists(request.destination()));
    }

    @Test void previewRejectsOverlongFixedTextAtItsManifestIndex() throws Exception {
        Path config = bucketedText("REQUIRE_FULL", 1, 2, 3, 1);
        Files.writeString(config, Files.readString(config).replace("text.buckets=1,2", "text.length=2"));
        var request = new DataSplits.Request(config, true, directory.resolve("invalid-fixed-sample"),
                .5, 41, SplitOrder.ORDERED, List.of());
        var preview = assertThrows(IOException.class, () -> DataSplits.plan(request));
        assertTrue(preview.getMessage().contains("sample[2]"), preview::getMessage);
        assertTrue(preview.getMessage().contains("Text sample exceeds text.length: 2"), preview::getMessage);
        assertFalse(Files.exists(request.destination()));
    }

    private void assertUnpublished(DataSplits.Plan plan) throws IOException {
        assertFalse(Files.exists(plan.request().destination()));
        assertFalse(Files.exists(plan.training()));
        assertFalse(Files.exists(plan.validation()));
        try (var paths = Files.list(directory)) {
            assertFalse(paths.anyMatch(path -> path.getFileName().toString().startsWith(".synaptik-split-")));
        }
    }
    @Test void existingDestinationAndEmptyOrDiscardedPartitionsAreRejected() throws Exception {
        Path source = batches("source", false);
        Files.createDirectory(directory.resolve("exists"));
        assertThrows(java.io.IOException.class, () -> DataSplits.plan(request(source, false, "exists", .4, List.of(0,0))));
        assertThrows(java.io.IOException.class, () -> DataSplits.plan(request(source, false, "tiny", .01, List.of(0,0))));
        Path config = pipeline();
        Files.writeString(config, Files.readString(config).replace("batch.size=1", "batch.size=4").replace("REQUIRE_FULL", "DROP"));
        var dropping = request(config, true, "dropping", .4, List.of());
        assertThrows(IOException.class, () -> DataSplits.plan(dropping));
        assertFalse(Files.exists(dropping.destination()));
    }

    @Test void dropRejectsTwoThreeSamplePartitionsAtPreview() throws Exception {
        Path config = pipeline(6, 2, "DROP");
        var request = request(config, true, "odd-halves", .5, List.of());
        assertThrows(IOException.class, () -> DataSplits.plan(request));
        assertFalse(Files.exists(request.destination()));
    }

    @Test void previewChecksTailPolicyPerTextBucketNotJustPerPartition() throws Exception {
        for (String policy : List.of("REQUIRE_FULL", "DROP")) {
            Path config = bucketedText(policy, 1, 2, 1, 2);
            var request = new DataSplits.Request(config, true, directory.resolve("bucket-tails-" + policy),
                    .5, 41, SplitOrder.ORDERED, List.of());
            assertThrows(IOException.class, () -> DataSplits.plan(request), policy);
            assertFalse(Files.exists(request.destination()));
        }
    }

    @Test void seededTextSplitReopensWithExactPairsInEachWidthGroup() throws Exception {
        Path config = bucketedText("DROP", 1, 2, 1, 2, 1, 2, 1, 2);
        var plan = DataSplits.plan(request(config, true, "bucketed-split", .5, List.of()));
        assertEquals(4, plan.trainingSamples());
        assertEquals(4, plan.validationSamples());
        var result = DataSplits.create(plan, () -> false, ignored -> {});

        assertEquals(Map.of(1, List.of(0L, 6L), 2, List.of(3L, 5L)), textSamplesByWidth(result.training()));
        assertEquals(Map.of(1, List.of(2L, 4L), 2, List.of(1L, 7L)), textSamplesByWidth(result.validation()));
        assertEquals(List.of("100", "103", "105", "106"), manifestTargets(result.training()));
        assertEquals(List.of("101", "102", "104", "107"), manifestTargets(result.validation()));
    }

    @Test void fixedTextSplitPreviewMatchesPublishedPaddingTruncationAndTargets() throws Exception {
        assertTextSplitRows(false);
    }

    @Test void bucketedTextSplitPreviewMatchesPublishedPaddingTruncationAndTargets() throws Exception {
        assertTextSplitRows(true);
    }

    private void assertTextSplitRows(boolean bucketed) throws Exception {
        Files.writeString(directory.resolve("vocabulary.txt"), "a\nb\nc\nd\ne\n");
        var texts = List.of("a", "b", "a b c d", "e d c b", "c", "d", "b c d e", "d c b a");
        var manifest = new StringBuilder();
        for (int i = 0; i < texts.size(); i++) {
            Files.writeString(directory.resolve("text" + i), texts.get(i));
            manifest.append("text").append(i).append('\t').append(100 + i).append('\n');
        }
        Files.writeString(directory.resolve("text.tsv"), manifest);
        Path config = directory.resolve("text.properties");
        int shortWidth = bucketed ? 2 : 3;
        for (String side : List.of("LEFT", "RIGHT")) {
            Files.writeString(config, """
                    reader=text
                    manifest=text.tsv
                    batch.size=2
                    batch.last=DROP
                    target.dtype=INT64
                    target.shape=
                    text.vocabulary=vocabulary.txt
                    %s
                    text.padding=%s
                    text.truncate=%s
                    """.formatted(bucketed ? "text.buckets=2,3" : "text.length=3", side, side));
            var request = new DataSplits.Request(config, true, directory.resolve("split-" + side),
                    .5, 41, SplitOrder.ORDERED, List.of());
            var plan = DataSplits.plan(request);
            assertEquals(2, plan.batchSize());
            assertEquals(4, plan.trainingSamples());
            assertEquals(4, plan.validationSamples());
            assertEquals(Shape.of(2, shortWidth), plan.descriptors().getFirst().shape());

            var inspection = PipelineConfig.load(config).inspectForSplit(() -> false);
            var expectedWidths = new int[]{shortWidth, shortWidth, 3, 3, shortWidth, shortWidth, 3, 3};
            for (int i = 0; i < expectedWidths.length; i++) {
                assertEquals(expectedWidths[i], inspection.width(i), "manifest index " + i);
            }
            var result = DataSplits.create(plan, () -> false, ignored -> {});
            assertEquals(plan.trainingSamples(), result.trainingSamples());
            assertEquals(plan.validationSamples(), result.validationSamples());
            boolean left = side.equals("LEFT");
            assertPublishedTextRows(result.training(), Map.of(
                    100L, paddedToken(2, shortWidth, left), 101L, paddedToken(3, shortWidth, left),
                    102L, left ? new long[]{3, 4, 5} : new long[]{2, 3, 4},
                    103L, left ? new long[]{5, 4, 3} : new long[]{6, 5, 4}));
            assertPublishedTextRows(result.validation(), Map.of(
                    104L, paddedToken(4, shortWidth, left), 105L, paddedToken(5, shortWidth, left),
                    106L, left ? new long[]{4, 5, 6} : new long[]{3, 4, 5},
                    107L, left ? new long[]{4, 3, 2} : new long[]{5, 4, 3}));
        }
    }

    private static long[] paddedToken(long token, int width, boolean left) {
        if (width == 2) return left ? new long[]{0, token} : new long[]{token, 0};
        return left ? new long[]{0, 0, token} : new long[]{token, 0, 0};
    }

    private static void assertPublishedTextRows(Path path, Map<Long, long[]> expected) throws Exception {
        var remaining = new HashMap<>(expected);
        try (var source = PipelineConfig.load(path).open()) {
            assertEquals(4, source.examplesPerEpoch());
            assertEquals(2, source.batchesPerEpoch());
            for (var batch = source.peek(); batch != null; source.advance(), batch = source.peek()) {
                assertEquals(2, batch.examples());
                assertEquals(2, batch.inputs().size());
                var tokens = batch.inputs().getFirst();
                var targets = batch.inputs().getLast();
                assertEquals(Shape.of(2), targets.descriptor().shape());
                var ids = tokens.toLongArray();
                var labels = targets.toLongArray();
                for (int lane = 0; lane < labels.length; lane++) {
                    var row = remaining.remove(labels[lane]);
                    assertNotNull(row, "unexpected or repeated target " + labels[lane]);
                    int width = row.length;
                    assertEquals(Shape.of(2, width), tokens.descriptor().shape());
                    assertArrayEquals(row, Arrays.copyOfRange(ids, lane * width, (lane + 1) * width),
                            "target " + labels[lane]);
                }
            }
        }
        assertTrue(remaining.isEmpty(), () -> "missing targets " + remaining.keySet());
    }

    private static List<String> manifestTargets(Path pipeline) throws IOException {
        return PipelineConfig.load(pipeline).sampleRows().stream().map(ManifestRow::targetValues).toList();
    }

    private Map<Integer, List<Long>> textSamplesByWidth(Path path) throws Exception {
        var groups = new HashMap<Integer, List<Long>>();
        try (var source = PipelineConfig.load(path).open()) {
            for (long i = 0; i < source.batchesPerEpoch(); i++) {
                var batch = source.peek();
                var input = batch.inputs().getFirst();
                var shape = input.descriptor().shape().toLongArray();
                assertEquals(2, shape.length);
                assertEquals(2, shape[0]);
                int width = Math.toIntExact(shape[1]);
                var tokens = input.toLongArray();
                var targets = batch.inputs().getLast().toLongArray();
                var samples = groups.computeIfAbsent(width, ignored -> new ArrayList<>());
                for (int lane = 0; lane < 2; lane++) {
                    long id = tokens[lane * width] - 2; // The vocabulary reserves padding and unknown IDs.
                    samples.add(id);
                    for (int column = 1; column < width; column++) {
                        assertEquals(id + 2, tokens[lane * width + column]);
                    }
                    assertEquals(100 + id, targets[lane]);
                }
                source.advance();
            }
        }
        return groups;
    }

    private Path bucketedText(String policy, int... lengths) throws IOException {
        var rows = new StringBuilder();
        var vocabulary = new StringBuilder();
        for (int i = 0; i < lengths.length; i++) {
            String token = "token" + i;
            vocabulary.append(token).append('\n');
            Path sample = directory.resolve("text" + i);
            Files.writeString(sample, (token + " ").repeat(lengths[i]).stripTrailing());
            rows.append(sample.getFileName()).append('\t').append(100 + i).append('\n');
        }
        Files.writeString(directory.resolve("text.tsv"), rows);
        Files.writeString(directory.resolve("vocabulary.txt"), vocabulary);
        return Files.writeString(directory.resolve("text.properties"), """
                reader=text
                manifest=text.tsv
                batch.size=2
                batch.last=%s
                shuffle=false
                target.dtype=INT64
                target.shape=1
                text.vocabulary=vocabulary.txt
                text.buckets=1,2
                text.padding=RIGHT
                text.truncate=REJECT
                """.formatted(policy));
    }

    private DataSplits.Request request(Path source, boolean pipeline, String output, double fraction, List<Integer> axes) {
        return new DataSplits.Request(source, pipeline, directory.resolve(output), fraction, 41, SplitOrder.RANDOM, axes);
    }
    private Path batches(String name, boolean sequence) throws Exception {
        Path path = directory.resolve(name); var batches = new ArrayList<TrainingBatch>();
        for (int i = 0; i < 10; i += 2) batches.add(new TrainingBatch(List.of(sequence
                ? HostValue.longs(Shape.of(3,2), i,i+1,100+i,101+i,200+i,201+i) : HostValue.longs(Shape.of(2,1), i,i+1),
                HostValue.longs(Shape.of(2), 1000+i,1001+i)), 2));
        BatchFiles.save(path, batches); return path;
    }
    private List<Long> values(Path path) throws Exception {
        var values = new ArrayList<Long>();
        try (var source = BatchFiles.open(path)) {
            while (source.peek() != null) {
                var batch = source.peek(); var input = batch.inputs().getFirst().toLongArray(); var target = batch.inputs().getLast().toLongArray();
                for (int i = 0; i < input.length; i++) { values.add(input[i]); assertEquals(input[i] + 1000, target[i]); }
                source.advance();
            }
        }
        return values;
    }
    private Path pipeline() throws IOException {
        return pipeline(10, 1, "REQUIRE_FULL");
    }

    private Path pipeline(int samples, int batchSize, String policy) throws IOException {
        var rows = new StringBuilder();
        for (int i = 0; i < samples; i++) { Files.writeString(directory.resolve("sample" + i), Integer.toString(i)); rows.append("sample").append(i).append('\t').append(i).append('\n'); }
        Files.writeString(directory.resolve("rows.tsv"), rows);
        Path config = directory.resolve("source.properties");
        Files.writeString(config, ("reader=numeric\nmanifest=rows.tsv\nbatch.size=%d\nbatch.last=%s\n"
                + "shuffle=true\nseed=17\ntarget.dtype=INT64\ntarget.shape=1\nnumeric.dtype=INT64\nnumeric.shape=1\n")
                .formatted(batchSize, policy));
        return config;
    }
}
