package io.github.pho001.synaptik.examples;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.data.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.security.DigestInputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.zip.GZIPInputStream;

/** Canonical MNIST, with the first 500 examples of each digit reserved for validation. */
final class MnistData {
    static final int BATCH_SIZE = 100;
    private static final int PIXELS = 28 * 28;
    private static final Shape IMAGE_SHAPE = Shape.of(BATCH_SIZE, 1, 28, 28);
    private static final Shape LABEL_SHAPE = Shape.of(BATCH_SIZE);
    private static final List<TensorDescriptor> SIGNATURE = List.of(
            new TensorDescriptor(DataType.FLOAT32, IMAGE_SHAPE),
            new TensorDescriptor(DataType.INT64, LABEL_SHAPE));

    // Canonical gzip MD5s: https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py
    // Mirror: https://ossci-datasets.s3.amazonaws.com/mnist/ (integrity, not authentication).
    private static final List<Resource> RESOURCES = List.of(
            new Resource("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873"),
            new Resource("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432"),
            new Resource("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3"),
            new Resource("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c"));

    private MnistData() {}

    record Prepared(Path training, Path validation) {}
    record Split(int[] training, int[] validation) {}
    private record Resource(String name, String md5) {}

    static Prepared prepare(Path root) throws IOException {
        Path raw = root.resolve("raw");
        // Verify all four originals before decoding or publishing anything.
        for (Resource resource : RESOURCES) verifyHash(raw.resolve(resource.name()), resource.md5());
        byte[] images = readImages(raw.resolve(RESOURCES.get(0).name()), 60_000);
        byte[] labels = readLabels(raw.resolve(RESOURCES.get(1).name()), 60_000);
        // The original test set is checked but never enters either prepared split.
        validateImages(raw.resolve(RESOURCES.get(2).name()), 10_000);
        readLabels(raw.resolve(RESOURCES.get(3).name()), 10_000);
        Split split = split(labels, 500);
        Path directory = root.resolve("synaptik");
        Files.createDirectories(directory);
        Path training = directory.resolve("train.synbatches");
        Path validation = directory.resolve("validation.synbatches");
        writeOrReuse(training, images, labels, split.training());
        writeOrReuse(validation, images, labels, split.validation());
        return new Prepared(training, validation);
    }

    private static void verifyHash(Path path, String expected) throws IOException {
        MessageDigest digest;
        try {
            digest = MessageDigest.getInstance("MD5");
        } catch (NoSuchAlgorithmException impossible) {
            throw new IllegalStateException("JDK is missing MD5", impossible);
        }
        try (var input = new DigestInputStream(Files.newInputStream(path), digest)) {
            input.transferTo(OutputStream.nullOutputStream());
        }
        if (!HexFormat.of().formatHex(digest.digest()).equals(expected)) {
            throw new IOException("Canonical MNIST MD5 mismatch: " + path);
        }
    }

    static byte[] readImages(Path path, int expectedCount) throws IOException {
        try (var input = gzip(path)) {
            imageHeader(input, path, expectedCount);
            byte[] images = new byte[Math.multiplyExact(expectedCount, PIXELS)];
            input.readFully(images);
            requireEnd(input, path);
            return images;
        }
    }

    private static void validateImages(Path path, int expectedCount) throws IOException {
        try (var input = gzip(path)) {
            imageHeader(input, path, expectedCount);
            input.skipNBytes((long) expectedCount * PIXELS);
            requireEnd(input, path);
        }
    }

    private static void imageHeader(DataInputStream input, Path path, int expectedCount) throws IOException {
        if (input.readInt() != 2051 || input.readInt() != expectedCount
                || input.readInt() != 28 || input.readInt() != 28) {
            throw new IOException("Expected IDX images [" + expectedCount + ",28,28]: " + path);
        }
    }

    static byte[] readLabels(Path path, int expectedCount) throws IOException {
        try (var input = gzip(path)) {
            if (input.readInt() != 2049 || input.readInt() != expectedCount) {
                throw new IOException("Expected IDX labels [" + expectedCount + "]: " + path);
            }
            byte[] labels = new byte[expectedCount];
            input.readFully(labels);
            requireEnd(input, path);
            for (byte label : labels) requireDigit(label);
            return labels;
        }
    }

    private static DataInputStream gzip(Path path) throws IOException {
        var input = new BufferedInputStream(Files.newInputStream(path));
        try {
            return new DataInputStream(new GZIPInputStream(input, 64 * 1024));
        } catch (IOException | RuntimeException | Error failure) {
            try { input.close(); }
            catch (IOException cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    private static void requireEnd(DataInputStream input, Path path) throws IOException {
        if (input.read() != -1) throw new IOException("Trailing IDX payload: " + path);
    }

    private static int requireDigit(byte value) throws IOException {
        int digit = Byte.toUnsignedInt(value);
        if (digit > 9) throw new IOException("Invalid unsigned MNIST label: " + digit);
        return digit;
    }

    /** Original order within each split; every source index belongs to exactly one split. */
    static Split split(byte[] labels, int validationPerDigit) throws IOException {
        if (validationPerDigit < 1) throw new IllegalArgumentException("Positive per-digit validation count required");
        int[] totals = new int[10];
        for (byte label : labels) totals[requireDigit(label)]++;
        for (int digit = 0; digit < totals.length; digit++) {
            if (totals[digit] < validationPerDigit) {
                throw new IOException("Not enough examples of digit " + digit + " for stratified validation");
            }
        }
        int[] training = new int[labels.length - 10 * validationPerDigit];
        int[] validation = new int[10 * validationPerDigit];
        int[] seen = new int[10];
        int train = 0, valid = 0;
        for (int index = 0; index < labels.length; index++) {
            int digit = Byte.toUnsignedInt(labels[index]);
            if (seen[digit]++ < validationPerDigit) validation[valid++] = index;
            else training[train++] = index;
        }
        return new Split(training, validation);
    }

    /** Only one normalized batch is materialized at a time; no padding or dropped tail. */
    static Iterable<TrainingBatch> batches(byte[] images, byte[] labels, int[] indices) {
        if (images.length != Math.multiplyExact(labels.length, PIXELS)) {
            throw new IllegalArgumentException("Image and label counts differ");
        }
        if (indices.length == 0 || indices.length % BATCH_SIZE != 0) {
            throw new IllegalArgumentException("Split must contain a positive whole number of batches");
        }
        return () -> new Iterator<>() {
            private int offset;

            @Override public boolean hasNext() { return offset < indices.length; }

            @Override public TrainingBatch next() {
                if (!hasNext()) throw new NoSuchElementException();
                float[] pixels = new float[BATCH_SIZE * PIXELS];
                long[] targets = new long[BATCH_SIZE];
                for (int example = 0; example < BATCH_SIZE; example++) {
                    int source = indices[offset + example];
                    targets[example] = Byte.toUnsignedInt(labels[source]);
                    for (int pixel = 0; pixel < PIXELS; pixel++) {
                        pixels[example * PIXELS + pixel] = Byte.toUnsignedInt(images[source * PIXELS + pixel]) / 255f;
                    }
                }
                offset += BATCH_SIZE;
                return new TrainingBatch(List.of(HostValue.floats(IMAGE_SHAPE, pixels),
                        HostValue.longs(LABEL_SHAPE, targets)), BATCH_SIZE);
            }
        };
    }

    static void writeOrReuse(Path path, byte[] images, byte[] labels, int[] indices) throws IOException {
        Iterable<TrainingBatch> expected = batches(images, labels, indices);
        if (Files.exists(path, LinkOption.NOFOLLOW_LINKS)) {
            try {
                if (!Files.isRegularFile(path, LinkOption.NOFOLLOW_LINKS)) {
                    throw new IOException("Not a regular file");
                }
                try (var source = BatchFiles.open(path)) {
                    if (!source.inputSignatures().equals(List.of(SIGNATURE))
                            || source.batchesPerEpoch() != indices.length / BATCH_SIZE
                            || source.examplesPerEpoch() != indices.length) {
                        throw new IOException("Dataset signature or counts differ");
                    }
                    for (TrainingBatch batch : expected) {
                        TrainingBatch actual = source.peek();
                        if (actual.examples() != BATCH_SIZE) throw new IOException("Batch example count differs");
                        for (int input = 0; input < SIGNATURE.size(); input++) {
                            if (batch.inputs().get(input).data().mismatch(actual.inputs().get(input).data()) != -1) {
                                throw new IOException("Dataset samples differ");
                            }
                        }
                        source.advance();
                    }
                }
            } catch (IOException invalid) {
                throw new IOException("Refusing to overwrite existing MNIST dataset: " + path, invalid);
            }
            return;
        }
        // BatchFiles.write replaces its target, so give it only a temporary file we own.
        Path temporary = Files.createTempFile(path.toAbsolutePath().getParent(), ".mnist-", ".synbatches");
        try {
            BatchFiles.write(temporary, SIGNATURE, indices.length / BATCH_SIZE, expected);
            Files.move(temporary, path); // No REPLACE_EXISTING: a concurrently created target is preserved.
        } finally {
            Files.deleteIfExists(temporary);
        }
    }
}
