package io.github.pho001.synaptik.examples;

import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.NoSuchElementException;
import java.util.stream.IntStream;
import java.util.zip.GZIPOutputStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class MnistDataTest {
    private static final int PIXELS = 28 * 28;
    @TempDir Path temporary;

    @Test void stratifiedSplitIsDeterministicDisjointExhaustiveAndRetainsEveryDigit() throws IOException {
        // Unequal class sizes, 300 distinct source indices, no canonical MNIST fixture.
        byte[] labels = new byte[300];
        int offset = 0;
        for (int digit = 0; digit < 10; digit++) {
            Arrays.fill(labels, offset, offset + 21 + 2 * digit, (byte) digit);
            offset += 21 + 2 * digit;
        }
        var split = MnistData.split(labels, 10);
        var repeated = MnistData.split(labels, 10);
        assertArrayEquals(split.training(), repeated.training());
        assertArrayEquals(split.validation(), repeated.validation());
        assertEquals(200, split.training().length);
        assertEquals(100, split.validation().length);
        boolean[] seen = new boolean[labels.length];
        int[] validationCounts = new int[10], trainingCounts = new int[10];
        int previous = -1;
        for (int index : split.validation()) {
            assertTrue(index > previous);
            previous = index;
            assertFalse(seen[index]);
            seen[index] = true;
            validationCounts[labels[index]]++;
        }
        previous = -1;
        for (int index : split.training()) {
            assertTrue(index > previous);
            previous = index;
            assertFalse(seen[index]);
            seen[index] = true;
            trainingCounts[labels[index]]++;
        }
        for (boolean present : seen) assertTrue(present);
        for (int digit = 0; digit < 10; digit++) {
            assertEquals(10, validationCounts[digit]);
            assertEquals(11 + 2 * digit, trainingCounts[digit]);
        }
        byte[] images = new byte[labels.length * PIXELS];
        int trainingExamples = 0;
        for (var batch : MnistData.batches(images, labels, split.training())) {
            trainingExamples += Math.toIntExact(batch.examples());
        }
        int validationExamples = 0;
        for (var batch : MnistData.batches(images, labels, split.validation())) {
            validationExamples += Math.toIntExact(batch.examples());
        }
        assertEquals(200, trainingExamples);
        assertEquals(100, validationExamples);
    }

    @Test void normalizationUsesUnsignedPixelsNchwLayoutAndAlignedInt64DigitsIncludingZero() {
        byte[] labels = digits();
        byte[] images = new byte[labels.length * PIXELS];
        images[99 * PIXELS] = (byte) 255;
        images[100 * PIXELS - 1] = (byte) 128;
        images[98 * PIXELS] = (byte) 127;
        images[PIXELS - 1] = (byte) 255;
        int[] reversed = IntStream.range(0, 100).map(index -> 99 - index).toArray();
        var batches = MnistData.batches(images, labels, reversed).iterator();
        var batch = batches.next();
        assertEquals(100, batch.examples());
        assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(100, 1, 28, 28)),
                batch.inputs().get(0).descriptor());
        assertEquals(new TensorDescriptor(DataType.INT64, Shape.of(100)), batch.inputs().get(1).descriptor());
        float[] pixels = batch.inputs().get(0).toFloatArray();
        assertEquals(1f, pixels[0]);
        assertEquals(128 / 255f, pixels[PIXELS - 1]);
        assertEquals(127 / 255f, pixels[PIXELS]);
        assertEquals(0f, pixels[PIXELS + 1]);
        assertEquals(1f, pixels[pixels.length - 1]);
        long[] expectedLabels = IntStream.range(0, 100).mapToLong(index -> (99 - index) % 10).toArray();
        assertArrayEquals(expectedLabels, batch.inputs().get(1).toLongArray());
        assertFalse(batches.hasNext());
        assertThrows(NoSuchElementException.class, batches::next);
    }

    @Test void incompleteBatchesAreRejectedInsteadOfDroppingOrPaddingSamples() {
        assertThrows(IllegalArgumentException.class,
                () -> MnistData.batches(new byte[101 * PIXELS], new byte[101], new int[101]));
        assertThrows(IllegalArgumentException.class,
                () -> MnistData.batches(new byte[0], new byte[0], new int[0]));
        assertThrows(IllegalArgumentException.class,
                () -> MnistData.batches(new byte[99 * PIXELS], new byte[100], new int[100]));
    }

    @Test void imageIdxRequiresExactMagicCountDimensionsAndCompletePayload() throws IOException {
        byte[] pixels = new byte[2 * PIXELS];
        pixels[0] = (byte) 255;
        pixels[pixels.length - 1] = (byte) 128;
        assertArrayEquals(pixels, MnistData.readImages(images(2051, 2, 28, 28, pixels), 2));
        for (int[] header : new int[][]{
                {2049, 2, 28, 28}, {2051, 3, 28, 28},
                {2051, 2, 27, 28}, {2051, 2, 28, 29}}) {
            Path file = images(header[0], header[1], header[2], header[3], pixels);
            assertThrows(IOException.class, () -> MnistData.readImages(file, 2));
        }
        Path shortPayload = images(2051, 2, 28, 28, Arrays.copyOf(pixels, pixels.length - 1));
        Path extraPayload = images(2051, 2, 28, 28, Arrays.copyOf(pixels, pixels.length + 1));
        assertThrows(IOException.class, () -> MnistData.readImages(shortPayload, 2));
        assertThrows(IOException.class, () -> MnistData.readImages(extraPayload, 2));
        Path truncatedGzip = temporary.resolve("truncated.gz");
        byte[] gzip = Files.readAllBytes(images(2051, 2, 28, 28, pixels));
        Files.write(truncatedGzip, Arrays.copyOf(gzip, gzip.length - 4));
        assertThrows(IOException.class, () -> MnistData.readImages(truncatedGzip, 2));
    }

    @Test void labelIdxAcceptsZeroAndNineButRejectsUnsignedInvalidDigitsAndIncompletePayload() throws IOException {
        assertArrayEquals(new byte[]{0, 9}, MnistData.readLabels(labels(2049, 2, new byte[]{0, 9}), 2));
        for (int invalid : new int[]{10, 128, 255}) {
            Path file = labels(2049, 2, new byte[]{0, (byte) invalid});
            IOException failure = assertThrows(IOException.class, () -> MnistData.readLabels(file, 2));
            assertTrue(failure.getMessage().contains(Integer.toString(invalid)));
        }
        Path wrongMagic = labels(2051, 2, new byte[]{0, 9});
        Path wrongCount = labels(2049, 3, new byte[]{0, 9});
        Path shortPayload = labels(2049, 2, new byte[]{0});
        Path extraPayload = labels(2049, 2, new byte[]{0, 9, 1});
        for (Path file : new Path[]{wrongMagic, wrongCount, shortPayload, extraPayload}) {
            assertThrows(IOException.class, () -> MnistData.readLabels(file, 2));
        }
        byte[] missingDigit = new byte[100];
        assertThrows(IOException.class, () -> MnistData.split(missingDigit, 1));
        byte[] invalidDigit = digits();
        invalidDigit[0] = (byte) 255;
        assertThrows(IOException.class, () -> MnistData.split(invalidDigit, 1));
    }

    @Test void preparedFilesReuseOnlyExactSamplesAndNeverOverwriteUnrelatedFiles() throws IOException {
        Path file = temporary.resolve("data.synbatches");
        byte[] images = new byte[100 * PIXELS];
        byte[] labels = digits();
        int[] indices = IntStream.range(0, 100).toArray();
        MnistData.writeOrReuse(file, images, labels, indices);
        byte[] original = Files.readAllBytes(file);
        MnistData.writeOrReuse(file, images, labels, indices);
        assertArrayEquals(original, Files.readAllBytes(file));
        try (var source = BatchFiles.open(file)) {
            assertEquals(1, source.batchesPerEpoch());
            assertEquals(100, source.examplesPerEpoch());
            assertArrayEquals(IntStream.range(0, 100).mapToLong(index -> index % 10).toArray(),
                    source.peek().inputs().get(1).toLongArray());
        }
        images[0] = (byte) 255;
        assertThrows(IOException.class, () -> MnistData.writeOrReuse(file, images, labels, indices));
        assertArrayEquals(original, Files.readAllBytes(file));
        Path unrelated = temporary.resolve("unrelated.synbatches");
        Files.writeString(unrelated, "user-owned content");
        assertThrows(IOException.class, () -> MnistData.writeOrReuse(unrelated, images, labels, indices));
        assertEquals("user-owned content", Files.readString(unrelated));
    }

    private static byte[] digits() {
        byte[] labels = new byte[100];
        for (int index = 0; index < labels.length; index++) labels[index] = (byte) (index % 10);
        return labels;
    }

    private Path images(int magic, int count, int rows, int columns, byte[] pixels) throws IOException {
        Path path = Files.createTempFile(temporary, "images-", ".gz");
        try (var output = new DataOutputStream(new GZIPOutputStream(Files.newOutputStream(path)))) {
            output.writeInt(magic);
            output.writeInt(count);
            output.writeInt(rows);
            output.writeInt(columns);
            output.write(pixels);
        }
        return path;
    }

    private Path labels(int magic, int count, byte[] labels) throws IOException {
        Path path = Files.createTempFile(temporary, "labels-", ".gz");
        try (var output = new DataOutputStream(new GZIPOutputStream(Files.newOutputStream(path)))) {
            output.writeInt(magic);
            output.writeInt(count);
            output.write(labels);
        }
        return path;
    }
}
