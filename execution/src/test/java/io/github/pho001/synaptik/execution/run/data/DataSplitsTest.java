package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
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
        assertEquals(6, train.size()); assertEquals(4, valid.size());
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
        var request = new DataSplits.Request(source, false, directory.resolve("ordered"), .4, 7, DataSplits.Order.ORDERED, List.of(1, 0));
        var result = DataSplits.create(DataSplits.plan(request), () -> false, ignored -> {});
        try (var valid = BatchFiles.open(result.validation())) {
            assertArrayEquals(new long[]{6,7,106,107,206,207}, valid.peek().inputs().getFirst().toLongArray());
            assertArrayEquals(new long[]{1006,1007}, valid.peek().inputs().getLast().toLongArray());
            assertArrayEquals(new long[]{3,2}, valid.inputDescriptors().getFirst().shape().toLongArray());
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
    @Test void pipelineCopiesRawSamplesAndCanBeReopenedWithoutTheOriginalCorpus() throws Exception {
        Path source = pipeline();
        var result = DataSplits.create(DataSplits.plan(request(source, true, "pipeline-split", .4, List.of())), () -> false, ignored -> {});
        assertEquals(14, result.files());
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
            assertEquals(4, source.inputDescriptors().size());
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
        assertFalse(Files.exists(plan.request().destination()));
        try (var paths = Files.list(directory)) { assertFalse(paths.anyMatch(path -> path.getFileName().toString().startsWith(".synaptik-split-"))); }
        assertArrayEquals(original, Files.readAllBytes(directory.resolve("sample0")));
        Files.writeString(directory.resolve("sample0"), "999");
        assertThrows(java.io.IOException.class, () -> DataSplits.create(plan, () -> false, ignored -> {}));
        assertFalse(Files.exists(plan.request().destination()));
    }
    @Test void existingDestinationAndEmptyOrDiscardedPartitionsAreRejected() throws Exception {
        Path source = batches("source", false);
        Files.createDirectory(directory.resolve("exists"));
        assertThrows(java.io.IOException.class, () -> DataSplits.plan(request(source, false, "exists", .4, List.of(0,0))));
        assertThrows(java.io.IOException.class, () -> DataSplits.plan(request(source, false, "tiny", .01, List.of(0,0))));
        Path config = pipeline();
        Files.writeString(config, Files.readString(config).replace("batch.size=1", "batch.size=4").replace("REQUIRE_FULL", "DROP"));
        var plan = DataSplits.plan(request(config, true, "dropping", .4, List.of()));
        assertThrows(java.io.IOException.class, () -> DataSplits.create(plan, () -> false, ignored -> {}));
        assertFalse(Files.exists(plan.request().destination()));
    }
    private DataSplits.Request request(Path source, boolean pipeline, String output, double fraction, List<Integer> axes) {
        return new DataSplits.Request(source, pipeline, directory.resolve(output), fraction, 41, DataSplits.Order.RANDOM, axes);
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
    private Path pipeline() throws Exception {
        var rows = new StringBuilder();
        for (int i = 0; i < 10; i++) { Files.writeString(directory.resolve("sample" + i), Integer.toString(i)); rows.append("sample").append(i).append('\t').append(i).append('\n'); }
        Files.writeString(directory.resolve("rows.tsv"), rows);
        Path config = directory.resolve("source.properties");
        Files.writeString(config, "reader=numeric\nmanifest=rows.tsv\nbatch.size=1\nbatch.last=REQUIRE_FULL\nshuffle=true\nseed=17\ntarget.dtype=INT64\ntarget.shape=1\nnumeric.dtype=INT64\nnumeric.shape=1\n");
        return config;
    }
}
