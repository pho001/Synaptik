package io.github.pho001.synaptik.data;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;
import javax.imageio.ImageIO;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class FileDatasetTest {
    @TempDir Path directory;

    @Test void manifestsWithoutDecodeSnapshotsPathsAndLoadsOnlyRequestedSamples() throws Exception {
        Path first = text("first", "one");
        Path second = text("second", "two");
        var paths = new ArrayList<>(List.of(first, second));
        var decodes = new AtomicInteger();
        Dataset<String> dataset = Datasets.files(paths, "utf8.v1", input -> {
            decodes.incrementAndGet();
            return new String(input.readAllBytes(), StandardCharsets.UTF_8);
        });
        paths.clear();
        assertEquals(2, dataset.size());
        assertTrue(dataset.identity().isPresent());
        assertEquals(0, decodes.get());
        Files.delete(second);
        assertEquals("one", dataset.get(0));
        assertEquals("one", dataset.get(0));
        assertEquals(2, decodes.get());
        assertThrows(IOException.class, () -> dataset.get(1));
        assertThrows(IndexOutOfBoundsException.class, () -> dataset.get(2));
        assertEquals(2, decodes.get());
    }

    @Test void identityUsesOrderedContentAndPolicyNotPathsOrTimestamps() throws Exception {
        Path a = text("a", "abc");
        Path b = text("b", "xyz");
        Path copyA = Files.copy(a, directory.resolve("copy-a"));
        Path copyB = Files.copy(b, directory.resolve("copy-b"));
        FileDecoder<Integer> decoder = InputStream::read;
        var original = Datasets.files(List.of(a, b), "first-byte.v1", decoder);
        var relocated = Datasets.files(List.of(copyA, copyB), "first-byte.v1", decoder);
        assertEquals(original.identity(), relocated.identity());
        assertEquals((int) 'a', relocated.get(0).intValue());
        assertEquals((int) 'x', relocated.get(1).intValue());
        assertNotEquals(original.identity(), Datasets.files(List.of(b, a), "first-byte.v1", decoder).identity());
        assertNotEquals(original.identity(), Datasets.files(List.of(a, b), "first-byte.v2", decoder).identity());
        assertNotEquals(original.identity(), Datasets.files(List.of(a), "first-byte.v1", decoder).identity());
        var timestamp = Files.getLastModifiedTime(a);
        Files.writeString(a, "abd"); // Same length, even with the original metadata restored.
        Files.setLastModifiedTime(a, timestamp);
        assertThrows(IOException.class, () -> original.get(0));
        assertNotEquals(original.identity(), Datasets.files(List.of(a, b), "first-byte.v1", decoder).identity());
        assertEquals((int) 'x', original.get(1).intValue());
    }

    @Test void skippedAndUnreadTrailerBytesAreVerifiedDespiteDecoderClose() throws Exception {
        Path file = text("skip", "abcdef");
        var borrowed = new AtomicReference<InputStream>();
        var dataset = Datasets.files(List.of(file), "skip-two-read-one.v1", input -> {
            borrowed.set(input);
            assertEquals(2, input.skip(2));
            int value = input.read();
            input.close(); // Defensive borrowed close must not prevent the dataset draining.
            return value;
        });
        assertEquals((int) 'c', dataset.get(0).intValue());
        assertThrows(IOException.class, () -> borrowed.get().read());
        Files.writeString(file, "xbcdef"); // Only a skipped byte changed.
        assertThrows(IOException.class, () -> dataset.get(0));
        Files.writeString(file, "abcdez"); // Only an unread trailer byte changed.
        assertThrows(IOException.class, () -> dataset.get(0));
        Files.writeString(file, "abcdef");
        assertEquals((int) 'c', dataset.get(0).intValue());
    }

    @Test void verifiesTheActualDecoderStreamRatherThanASeparatePrecheckRead() throws Exception {
        Path file = text("actual-stream", "original");
        var dataset = Datasets.files(List.of(file), "mutating-decoder.v1", input -> {
            Files.writeString(file, "modified");
            return new String(input.readAllBytes(), StandardCharsets.UTF_8);
        });
        assertThrows(IOException.class, () -> dataset.get(0));
    }

    @Test void rejectsTruncationGrowthAndSwallowedGrowthFailureBeforePublishing() throws Exception {
        Path file = text("size", "abc");
        var stream = new AtomicReference<InputStream>();
        var dataset = Datasets.files(List.of(file), "materialize.v1", input -> {
            stream.set(input);
            return input.readAllBytes();
        });
        Files.writeString(file, "ab");
        assertThrows(IOException.class, () -> dataset.get(0));
        assertThrows(IOException.class, () -> stream.get().read());
        Files.writeString(file, "abcd");
        assertThrows(IOException.class, () -> dataset.get(0));
        Files.writeString(file, "abc");
        var swallowed = Datasets.files(List.of(file), "swallowing-decoder.v1", input -> {
            try {
                input.readAllBytes();
            } catch (IOException ignored) {
                // A callback cannot turn the manifest's growth failure into a published sample.
            }
            return "not publishable";
        });
        Files.write(file, new byte[64 * 1024]);
        assertThrows(IOException.class, () -> swallowed.get(0));
        var early = Datasets.files(List.of(file), "early.v1", input -> 1);
        Files.write(file, new byte[64 * 1024 + 1]);
        assertThrows(IOException.class, () -> early.get(0));
    }

    @Test void sourceClosesOnDecoderFailureAndNeverCachesFailedResult() throws Exception {
        Path file = text("failure", "abc");
        var stream = new AtomicReference<InputStream>();
        var calls = new AtomicInteger();
        var dataset = Datasets.files(List.of(file), "failure.v1", input -> {
            calls.incrementAndGet();
            stream.set(input);
            throw new IOException("decoder failed");
        });
        assertThrows(IOException.class, () -> dataset.get(0));
        assertThrows(IOException.class, () -> stream.get().read());
        assertThrows(IOException.class, () -> dataset.get(0));
        assertEquals(2, calls.get());
    }

    @Test void defaultTextAndImageDatasetsDecodeLazilyWithExistingPolicies() throws Exception {
        Path utf8 = text("unicode", "\ufeffsnow 雪\r\n");
        assertEquals("\ufeffsnow 雪\r\n", Datasets.texts(List.of(utf8)).get(0));
        Path malformed = Files.write(directory.resolve("malformed"), new byte[]{(byte) 0xc3});
        var texts = Datasets.texts(List.of(malformed));
        assertThrows(IOException.class, () -> texts.get(0));
        var images = Datasets.images(List.of(utf8)); // Manifest construction must not decode.
        assertThrows(IOException.class, () -> images.get(0));
        Path png = directory.resolve("image.png");
        var image = new BufferedImage(1, 1, BufferedImage.TYPE_INT_ARGB);
        image.setRGB(0, 0, 0x12345678);
        try {
            assertTrue(ImageIO.write(image, "png", png.toFile()));
        } finally {
            image.flush();
        }
        var decoded = Datasets.images(List.of(png)).get(0);
        assertEquals(1, decoded.width());
        assertEquals(1, decoded.height());
        assertEquals(0x12345678, decoded.argb(0, 0));
    }

    @Test void validatesConfigurationAndSupportsEmptyManifests() throws Exception {
        var empty = Datasets.files(List.of(), "empty.v1", input -> 1);
        assertEquals(0, empty.size());
        assertTrue(empty.identity().isPresent());
        assertThrows(IndexOutOfBoundsException.class, () -> empty.get(0));
        assertThrows(IllegalArgumentException.class, () -> Datasets.files(List.of(), " ", input -> 1));
        assertThrows(IllegalArgumentException.class, () -> Datasets.files(List.of(), "v\uDC00", input -> 1));
        assertThrows(NullPointerException.class, () -> Datasets.files(List.of(), "id", null));
        assertThrows(NullPointerException.class, () -> Datasets.files(null, "id", input -> 1));
        assertThrows(NullPointerException.class, () -> Datasets.files(Arrays.asList((Path) null), "id", input -> 1));
        assertThrows(IOException.class, () -> Datasets.texts(List.of(directory.resolve("missing"))));
        Path zero = Files.write(directory.resolve("zero"), new byte[0]);
        assertEquals("", Datasets.texts(List.of(zero)).get(0));
        var zeroManifest = Datasets.texts(List.of(zero));
        Files.write(zero, new byte[]{1});
        assertThrows(IOException.class, () -> zeroManifest.get(0));
    }

    private Path text(String name, String content) throws IOException {
        return Files.writeString(directory.resolve(name), content);
    }
}
