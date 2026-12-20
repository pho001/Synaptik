package io.github.pho001.synaptik.execution.run.data.pipeline;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.BatchSource;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

@Timeout(20)
class PipelineConfigTest {
    @TempDir Path directory;

    @Test void checkedInExamplesOpenRealNumericAndBucketedFiles() throws Exception {
        for (String name : List.of("numeric.properties", "text-buckets.properties")) {
            Path config = Path.of(getClass().getResource("/pipelines/" + name).toURI());
            try (BatchSource source = PipelineConfig.load(config).open()) {
                assertEquals(2, source.examplesPerEpoch());
                assertEquals(2, drain(source).size());
            }
        }
    }

    @Test void bucketTruncationAndTailPolicyAreExplicit() throws Exception {
        write("vocabulary.txt", "a\nb\nc\nd\n");
        write("a.txt", "a b c d");
        write("rows.tsv", "a.txt\t1\n");
        String content = common("text") + "text.vocabulary=vocabulary.txt\ntext.buckets=1,3\ntext.padding=RIGHT\ntext.truncate=REJECT\n";
        Path config = write("reject.properties", content);
        assertThrows(IllegalArgumentException.class, () -> PipelineConfig.load(config).open());
        try (BatchSource source = PipelineConfig.load(write("left.properties", content.replace("truncate=REJECT", "truncate=LEFT"))).open()) {
            assertArrayEquals(new long[] {3,4,5}, source.peek().inputs().getFirst().toLongArray());
        }
        try (BatchSource source = PipelineConfig.load(write("right.properties", content.replace("truncate=REJECT", "truncate=RIGHT"))).open()) {
            assertArrayEquals(new long[] {2,3,4}, source.peek().inputs().getFirst().toLongArray());
        }
        String incomplete = content.replace("batch.size=1", "batch.size=2").replace("truncate=REJECT", "truncate=RIGHT");
        assertThrows(IllegalArgumentException.class, () -> PipelineConfig.load(write("full.properties", incomplete)).open());
    }

    @Test void splitAndOpenAgreeOnTruncationAndKeepOriginalLabelsAcrossBuckets() throws Exception {
        write("vocabulary.txt", "a\nb\nc\nd\n");
        write("long.txt", "a b c d");
        write("short.txt", "c");
        write("rows.tsv", "long.txt\t1\nshort.txt\t2\nshort.txt\t3\n");
        var settings = common("text").replace("batch.size=1", "batch.size=2")
                + "text.vocabulary=vocabulary.txt\ntext.buckets=1,3\ntext.padding=LEFT\ntext.truncate=LEFT\n"
                + "text.mask=true\ntext.lengths=true\nprefetch=2\n";
        var config = PipelineConfig.load(write("bucket.properties", settings));
        // The first bucket is full. Opening the second one fails before any worker starts.
        assertThrows(IllegalArgumentException.class, config::open);
        write("rows.tsv", "long.txt\t1\nshort.txt\t2\nshort.txt\t3\nlong.txt\t4\n");
        config = PipelineConfig.load(directory.resolve("bucket.properties"));
        var inspected = config.inspectForSplit(() -> false);
        assertEquals(3, inspected.width(0));
        assertEquals(1, inspected.width(1));
        assertEquals(List.of("token IDs", "token mask", "token lengths", "labels/targets"), config.inputNames());
        try (var source = config.open()) {
            var batches = drain(source);
            assertEquals(2, batches.size());
            for (var batch : batches) {
                var values = batch.inputs();
                long[] labels = values.getLast().toLongArray();
                int width = inspected.width((int) labels[0] - 1);
                assertEquals(Shape.of(2, width), values.getFirst().descriptor().shape());
                assertArrayEquals(new long[]{width, width}, values.get(2).toLongArray());
                assertArrayEquals(width == 1 ? new long[]{2, 3} : new long[]{1, 4}, labels);
            }
        }
    }

    @Test void textPreviewUsesManifestOrderAndClipsOnlyAtCodePointBoundaries() throws Exception {
        write("vocabulary.txt", "test\n");
        String prefix = "a".repeat(511);
        Path first = write("z.txt", prefix + "😀");
        Path second = write("a.txt", "é😀");
        Path third = write("m.txt", "");
        Path fourth = write("b.txt", "test");
        write("rows.tsv", "z.txt\t1\na.txt\t2\nm.txt\t3\nb.txt\t4\nmissing.txt\t5\n");
        var config = PipelineConfig.load(write("text.properties", common("text")
                + "text.vocabulary=vocabulary.txt\ntext.length=2\ntext.padding=RIGHT\ntext.truncate=REJECT\n"
                + "shuffle=true\nseed=17\n"));

        var previews = config.previewSamples(4, 512);
        assertEquals(List.of(new PipelineConfig.TextPreview(first, prefix, true),
                new PipelineConfig.TextPreview(second, "é😀", false),
                new PipelineConfig.TextPreview(third, "", false),
                new PipelineConfig.TextPreview(fourth, "test", false)), previews);
        assertThrows(UnsupportedOperationException.class, previews::clear);
        assertEquals(List.of(new PipelineConfig.TextPreview(first, "aaa", true),
                new PipelineConfig.TextPreview(second, "é😀", false)), config.previewSamples(2, 3));
        assertEquals(List.of(new PipelineConfig.TextPreview(first, "", true),
                new PipelineConfig.TextPreview(second, "", true),
                new PipelineConfig.TextPreview(third, "", false)), config.previewSamples(3, 0));

        Files.delete(first);
        assertEquals(List.of(), config.previewSamples(0, 0));
        assertThrows(IOException.class, () -> config.previewSamples(1, 0));
        assertThrows(IllegalArgumentException.class, () -> config.previewSamples(-1, 32));
        assertThrows(IllegalArgumentException.class, () -> config.previewSamples(5, 32));
        assertThrows(IllegalArgumentException.class, () -> config.previewSamples(0, -1));
        assertThrows(IllegalArgumentException.class, () -> config.previewSamples(0, 513));
    }

    @Test void numericFilesAreLazyExactlyTypedAndRelocatableWithAuthoritativeResume() throws Exception {
        Path firstPath = write("a.txt", "9007199254740993 -9223372036854775808");
        Path secondPath = write("b.txt", "17 18");
        write("rows.tsv", "a.txt\t9223372036854775807\nb.txt\t-9007199254740993\n");
        Path config = write("numeric.properties", common("numeric") + "numeric.dtype=INT64\nnumeric.shape=2\nseed=17\nprefetch=2\nshuffle=true\n");
        PipelineConfig loaded = PipelineConfig.load(config);
        assertTrue(loaded.sourcePaths().contains(firstPath));
        var previews = loaded.previewSamples(4, 0);
        assertEquals(List.of(firstPath, secondPath), previews.stream().map(PipelineConfig.PreviewSample::path).toList());
        var firstPreview = assertInstanceOf(PipelineConfig.NumericPreview.class, previews.getFirst());
        var secondPreview = assertInstanceOf(PipelineConfig.NumericPreview.class, previews.getLast());
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(2)), firstPreview.value().descriptor());
        assertArrayEquals(new long[] {9007199254740993L, Long.MIN_VALUE}, firstPreview.value().toLongArray());
        assertArrayEquals(new long[] {17, 18}, secondPreview.value().toLongArray());
        try (BatchSource source = loaded.open()) {
            var first = source.peek();
            source.advance();
            var saved = source.snapshot();
            var remaining = source.peek();
            Path opener = write("other.properties", Files.readString(config).replace("seed=17", "seed=-7").replace("prefetch=2", "prefetch=0").replace("shuffle=true", "shuffle=false"));
            try (BatchSource resumed = PipelineConfig.load(opener).open()) {
                resumed.restore(saved);
                same(remaining, resumed.peek());
                resumed.advance();
                assertNull(resumed.peek());
                assertEquals(DataType.INT64, first.inputs().getLast().descriptor().dataType());
                var lanes = new ArrayList<Long>();
                for (long lane : first.inputs().getFirst().toLongArray()) lanes.add(lane);
                for (long lane : remaining.inputs().getFirst().toLongArray()) lanes.add(lane);
                assertTrue(lanes.contains(9007199254740993L));
                assertTrue(lanes.contains(Long.MIN_VALUE));
                assertTrue(List.of(first.inputs().getLast().toLongArray()[0], remaining.inputs().getLast().toLongArray()[0]).contains(-9007199254740993L));
            }
            Path moved = Files.createDirectory(directory.resolve("moved"));
            for (String name : List.of("numeric.properties", "rows.tsv", "a.txt", "b.txt")) Files.copy(directory.resolve(name), moved.resolve(name));
            try (BatchSource relocated = PipelineConfig.load(moved.resolve("numeric.properties")).open()) {
                relocated.restore(saved);
                same(remaining, relocated.peek());
            }
        }
        // File hashes are captured at open, not decoded eagerly. Invalid payload fails only on peek.
        write("a.txt", "not-an-integer");
        assertArrayEquals(new long[] {9007199254740993L, Long.MIN_VALUE}, firstPreview.value().toLongArray());
        assertThrows(IOException.class, () -> loaded.previewSamples(1, 0));
        try (BatchSource source = loaded.open()) {
            assertThrows(Exception.class, () -> { while (source.peek() != null) source.advance(); });
        }
    }

    @Test void imageLayoutResizeNormalizationAndContextRandomnessSurviveResume() throws Exception {
        BufferedImage image = new BufferedImage(2, 1, BufferedImage.TYPE_INT_RGB);
        image.setRGB(0, 0, 0xff0000);
        image.setRGB(1, 0, 0x0000ff);
        Path pixels = directory.resolve("pixels.png");
        ImageIO.write(image, "png", pixels.toFile());
        write("rows.tsv", "pixels.png\t7\npixels.png\t8\npixels.png\t9\n");
        String imageSettings = "image.layout=CHW\nimage.width=2\nimage.height=2\nimage.scale=0.00392156862745098\nimage.offset=-0.5\nimage.flip.horizontal=1\n";
        Path config = write("images.properties", common("image") + imageSettings);
        var loaded = PipelineConfig.load(config);
        assertEquals(List.of(new PipelineConfig.ImagePreview(pixels, 2, 1, 2, 2,
                PipelineConfig.ImageLayout.CHW, true, 0.00392156862745098, -.5, 1)), loaded.previewSamples(1, 0));
        var fixed = PipelineConfig.load(write("fixed-image.properties", common("image")
                + "image.layout=HWC\nimage.shape=1,2,3\nimage.scale=1\nimage.offset=0\n"));
        assertEquals(List.of(new PipelineConfig.ImagePreview(pixels, 2, 1, 2, 1,
                PipelineConfig.ImageLayout.HWC, false, 1, 0, 0)), fixed.previewSamples(1, 0));
        try (BatchSource source = loaded.open()) {
            assertArrayEquals(new long[] {1, 3, 2, 2}, source.inputSignatures().getFirst().getFirst().shape().toLongArray());
            assertArrayEquals(new float[] {-.5f,.5f,-.5f,.5f, -.5f,-.5f,-.5f,-.5f, .5f,-.5f,.5f,-.5f}, source.peek().inputs().getFirst().toFloatArray());
        }
        config = write("random-images.properties", common("image") + imageSettings.replace("horizontal=1", "horizontal=0.5") + "seed=37\nprefetch=3\nshuffle=true\n");
        try (BatchSource source = PipelineConfig.load(config).open()) {
            source.peek(); source.advance();
            var saved = source.snapshot();
            var tail = drain(source);
            Path opener = write("random-opener.properties", Files.readString(config).replace("seed=37", "seed=999").replace("prefetch=3", "prefetch=0").replace("shuffle=true", "shuffle=false"));
            try (BatchSource resumed = PipelineConfig.load(opener).open()) {
                resumed.restore(saved);
                same(tail, drain(resumed));
                source.nextEpoch(); resumed.nextEpoch();
                same(drain(source), drain(resumed));
            }
        }
    }

    @Test void textFixedWidthHasOrderedIdsMaskLengthsAndExactTargets() throws Exception {
        write("vocabulary.txt", "alpha\nbeta\ngamma\n");
        write("a.txt", "alpha unknown beta gamma");
        write("b.txt", "beta");
        write("c.txt", "");
        write("rows.tsv", "a.txt\t9007199254740993\nb.txt\t-4\nc.txt\t17\n");
        String settings = common("text").replace("batch.size=1", "batch.size=3") + """
                text.vocabulary=vocabulary.txt
                text.length=3
                text.lengths=true
                """;
        var tokenShape = Shape.of(3, 3);
        for (String side : List.of("LEFT", "RIGHT")) {
            boolean left = side.equals("LEFT");
            for (boolean mask : new boolean[]{true, false}) {
                var config = PipelineConfig.load(write("fixed.properties", settings
                        + "text.padding=" + side + "\ntext.truncate=" + side + "\ntext.mask=" + mask + "\n"));
                assertEquals(mask ? List.of("token IDs", "token mask", "token lengths", "labels/targets")
                        : List.of("token IDs", "token lengths", "labels/targets"), config.inputNames());
                var inputs = new ArrayList<HostValue>();
                inputs.add(HostValue.longs(tokenShape, left
                        ? new long[]{1, 3, 4, 0, 0, 3, 0, 0, 0}
                        : new long[]{2, 1, 3, 3, 0, 0, 0, 0, 0}));
                if (mask) {
                    inputs.add(HostValue.copyOf(new TensorDescriptor(DataType.BOOL, tokenShape), left
                            ? new byte[]{1, 1, 1, 0, 0, 1, 0, 0, 0}
                            : new byte[]{1, 1, 1, 1, 0, 0, 0, 0, 0}));
                }
                inputs.add(HostValue.longs(Shape.of(3), 3, 1, 0));
                inputs.add(HostValue.longs(Shape.of(3), 9007199254740993L, -4, 17));
                try (BatchSource source = config.open()) {
                    same(new TrainingBatch(inputs, 3), source.peek());
                }
            }
        }
    }

    @Test void fixedWidthRejectsOverlongTextAtItsManifestIndex() throws Exception {
        write("vocabulary.txt", "alpha\nbeta\n");
        write("a.txt", "alpha");
        write("b.txt", "alpha beta");
        write("rows.tsv", "a.txt\t42\nb.txt\t11\n");
        Path config = write("reject-fixed.properties", common("text") + """
                text.vocabulary=vocabulary.txt
                text.length=1
                text.padding=RIGHT
                text.truncate=REJECT
                """);
        try (BatchSource source = PipelineConfig.load(config).open()) {
            assertArrayEquals(new long[]{42}, source.peek().inputs().getLast().toLongArray());
            source.advance();
            var failure = assertThrows(IOException.class, source::peek);
            assertTrue(failure.getMessage().contains("Text sample exceeds text.length: 1"), failure::getMessage);
        }
    }

    @Test void fixedWidthResumesAcrossEpochWithEquivalentParsedSettings() throws Exception {
        assertEquivalentTextResume("text.length=4", "text.length = 004");
    }

    @Test void variableWidthResumesAcrossEpochWithEquivalentParsedSettings() throws Exception {
        assertEquivalentTextResume("text.buckets=2,4", "text.buckets = 02, 004");
    }

    private void assertEquivalentTextResume(String geometry, String equivalentGeometry) throws Exception {
        String content = textIdentityFixture(geometry);
        Path original = write("original.properties", content);
        Path opener = write("opener.properties", equivalentGeometry + "\n" + """
                # Different spelling, order, and launch settings; same effective dataset.
                prefetch = 3
                shuffle = false
                seed = -93
                text.lengths = false
                text.mask = false
                text.tokenizer = whitespace
                text.truncate = REJECT
                text.padding = RIGHT
                text.vocabulary = vocabulary.txt
                target.shape =
                target.dtype = INT64
                batch.last = REQUIRE_FULL
                batch.size = 01
                manifest = rows.tsv
                reader = text
                """);
        try (BatchSource source = PipelineConfig.load(original).open();
                BatchSource resumed = PipelineConfig.load(opener).open()) {
            assertNotNull(source.peek());
            source.advance();
            var committed = source.snapshot();
            assertEquals(0, committed.epoch());
            assertEquals(1, committed.position());
            resumed.restore(committed);

            for (int epoch = 0; epoch < 2; epoch++) {
                for (int step = epoch == 0 ? 1 : 0; step < 4; step++) {
                    var cursor = resumed.snapshot();
                    assertEquals(epoch, cursor.epoch());
                    assertEquals(step, cursor.position());
                    var expected = source.peek();
                    var actual = resumed.peek();
                    assertNotNull(expected);
                    assertNotNull(actual);
                    same(expected, actual);
                    source.advance();
                    resumed.advance();
                }
                assertNull(source.peek());
                assertNull(resumed.peek());
                assertEquals(source.snapshot().position(), resumed.snapshot().position());
                if (epoch == 0) {
                    source.nextEpoch();
                    resumed.nextEpoch();
                }
            }
        }
    }

    @Test void textIdentityRejectsChangedPortsSampleOrderGeometryTailPolicyAndMode() throws Exception {
        String content = textIdentityFixture("text.length=4");
        Path original = write("original.properties", content);
        try (BatchSource source = PipelineConfig.load(original).open()) {
            assertNotNull(source.peek());
            source.advance();
            var committed = source.snapshot();
            for (String changed : List.of(
                    content + "text.mask=true\n",
                    content.replace("batch.size=1", "batch.size=2"),
                    content.replace("batch.last=REQUIRE_FULL", "batch.last=DROP"),
                    content.replace("text.length=4", "text.buckets=4"))) {
                try (BatchSource incompatible = PipelineConfig.load(write("changed.properties", changed)).open()) {
                    assertNotEquals(committed.identity(), incompatible.snapshot().identity(), changed);
                    assertThrows(IllegalArgumentException.class, () -> incompatible.restore(committed), changed);
                }
            }

            write("rows.tsv", "b.txt\t2\na.txt\t1\nc.txt\t3\nd.txt\t4\n");
            try (BatchSource reordered = PipelineConfig.load(original).open()) {
                assertThrows(IllegalArgumentException.class, () -> reordered.restore(committed));
            }
        }
    }

    private String textIdentityFixture(String geometry) throws IOException {
        write("vocabulary.txt", "a\nb\nc\nd\n");
        write("a.txt", "a");
        write("b.txt", "a b c");
        write("c.txt", "c b");
        write("d.txt", "d c b a");
        write("rows.tsv", "a.txt\t1\nb.txt\t2\nc.txt\t3\nd.txt\t4\n");
        return common("text") + geometry + "\n" + """
                text.vocabulary=vocabulary.txt
                text.padding=RIGHT
                text.truncate=REJECT
                seed=12
                shuffle=true
                prefetch=1
                """;
    }

    @Test void bucketFamilyKeepsAllCursorsAndRejectsChangedLabelsVocabularyAndTransforms() throws Exception {
        write("vocabulary.txt", "a\nb\nc\nd\n");
        write("a.txt", "a"); write("b.txt", "a b c"); write("c.txt", "c b"); write("d.txt", "d c b a");
        write("rows.tsv", "a.txt\t1\nb.txt\t2\nc.txt\t3\nd.txt\t4\n");
        String content = common("text") + "text.vocabulary=vocabulary.txt\ntext.buckets=2,4\ntext.padding=RIGHT\ntext.truncate=REJECT\ntext.mask=true\ntext.lengths=true\nseed=12\nshuffle=true\nprefetch=2\n";
        Path config = write("buckets.properties", content);
        try (BatchSource source = PipelineConfig.load(config).open()) {
            assertEquals(2, source.inputSignatures().size());
            assertEquals(4, source.batchesPerEpoch());
            source.peek(); source.advance();
            var saved = source.snapshot();
            var tail = drain(source);
            Path opener = write("opener.properties", content.replace("seed=12", "seed=989").replace("prefetch=2", "prefetch=0").replace("shuffle=true", "shuffle=false"));
            try (BatchSource resumed = PipelineConfig.load(opener).open()) {
                resumed.restore(saved);
                same(tail, drain(resumed));
                source.nextEpoch(); resumed.nextEpoch();
                same(drain(source), drain(resumed));
            }
            Path changed = write("changed.properties", content.replace("padding=RIGHT", "padding=LEFT"));
            try (BatchSource incompatible = PipelineConfig.load(changed).open()) {
                var current = incompatible.peek();
                assertThrows(IllegalArgumentException.class, () -> incompatible.restore(saved));
                assertSame(current, incompatible.peek());
            }
            write("vocabulary.txt", "b\na\nc\nd\n");
            try (BatchSource incompatible = PipelineConfig.load(config).open()) {
                assertThrows(IllegalArgumentException.class, () -> incompatible.restore(saved));
            }
            write("vocabulary.txt", "a\nb\nc\nd\n");
            write("rows.tsv", "a.txt\t1\nb.txt\t2\nc.txt\t3\nd.txt\t5\n");
            try (BatchSource incompatible = PipelineConfig.load(config).open()) {
                assertThrows(IllegalArgumentException.class, () -> incompatible.restore(saved));
            }
        }
    }

    @Test void nestedManifestResolvesSamplesFromTheRecipeAndPreservesRawLabels() throws Exception {
        Files.createDirectory(directory.resolve("lists"));
        write("lists/rows.tsv", "input.txt\t 01 \r\n./input.txt\t2\n");
        var file = write("data.properties", common("numeric").replace("rows.tsv", "lists/rows.tsv")
                + "numeric.dtype=INT64\nnumeric.shape=1\n");
        var pipeline = PipelineConfig.load(file);
        assertEquals(directory.resolve("input.txt"), pipeline.sampleRows().getFirst().path());
        assertEquals(" 01 ", pipeline.sampleRows().getFirst().targetValues());
        assertThrows(UnsupportedOperationException.class, () -> pipeline.sampleRows().clear());
        write("input.txt", "42");
        try (var source = pipeline.open()) {
            var batches = drain(source);
            assertEquals(2, batches.size());
            assertArrayEquals(new long[]{1}, batches.getFirst().inputs().getLast().toLongArray());
            assertArrayEquals(new long[]{2}, batches.getLast().inputs().getLast().toLongArray());
        }
        for (var invalid : List.of("", "input.txt", "\t1", "input.txt\t1\t2")) {
            write("lists/rows.tsv", invalid);
            assertThrows(IOException.class, () -> PipelineConfig.load(file));
        }
        Files.write(directory.resolve("lists/rows.tsv"), new byte[]{(byte) 0xc3, 0x28, '\t', '1', '\n'});
        assertThrows(java.nio.charset.MalformedInputException.class, () -> PipelineConfig.load(file));
    }

    @Test void strictBoundedClosedParsingAndExplicitGeometryRejectMalformedInputs() throws Exception {
        write("a.txt", "1"); write("rows.tsv", "a.txt\t1\n");
        String numeric = common("numeric") + "numeric.dtype=INT64\nnumeric.shape=1\n";
        for (String bad : List.of(numeric + "callback.class=evil\n", numeric + "seed=1\nseed=2\n",
                numeric + "shuffle=yes\n", numeric.replace("target.dtype=INT64", "target.dtype=INT128"),
                numeric.replace("numeric.shape=1", "numeric.shape=999999999999"), numeric + "image.layout=CHW\n")) {
            assertThrows(IOException.class, () -> PipelineConfig.load(write("bad.properties", bad)));
        }
        Files.write(directory.resolve("bad.properties"), new byte[] {(byte) 0xc3, (byte) 0x28});
        assertThrows(IOException.class, () -> PipelineConfig.load(directory.resolve("bad.properties")));
        write("bad.properties", "#".repeat(1024 * 1024 + 1));
        assertThrows(IOException.class, () -> PipelineConfig.load(directory.resolve("bad.properties")));
        write("rows.tsv", "a.txt\t9223372036854775808\n");
        assertThrows(IOException.class, () -> PipelineConfig.load(write("bad.properties", numeric)));
    }

    private String common(String reader) {
        return "reader=" + reader + "\nmanifest=rows.tsv\nbatch.size=1\nbatch.last=REQUIRE_FULL\ntarget.dtype=INT64\ntarget.shape=\n";
    }
    private Path write(String name, String content) throws IOException { return Files.writeString(directory.resolve(name), content); }
    private static List<TrainingBatch> drain(BatchSource source) throws IOException {
        var batches = new ArrayList<TrainingBatch>();
        while (source.peek() != null) { batches.add(source.peek()); source.advance(); }
        return batches;
    }
    private static void same(List<TrainingBatch> expected, List<TrainingBatch> actual) {
        assertEquals(expected.size(), actual.size());
        for (int i = 0; i < expected.size(); i++) same(expected.get(i), actual.get(i));
    }
    private static void same(TrainingBatch expected, TrainingBatch actual) {
        assertEquals(expected.examples(), actual.examples());
        assertEquals(expected.inputs().size(), actual.inputs().size());
        for (int i = 0; i < expected.inputs().size(); i++) {
            assertEquals(expected.inputs().get(i).descriptor(), actual.inputs().get(i).descriptor());
            assertArrayEquals(expected.inputs().get(i).toByteArray(), actual.inputs().get(i).toByteArray());
        }
    }
}
