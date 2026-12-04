package io.github.pho001.synaptik.data.image;

import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardOpenOption;
import java.util.Arrays;
import java.util.zip.CRC32;
import javax.imageio.IIOImage;
import javax.imageio.ImageIO;
import javax.imageio.ImageWriter;
import javax.imageio.stream.MemoryCacheImageOutputStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class ImageReadersTest {
    @TempDir Path directory;

    @Test
    void pngPreservesAlphaArgbAndExplicitHwcRgbWithoutNormalization() throws Exception {
        var source = new BufferedImage(2, 2, BufferedImage.TYPE_INT_ARGB);
        int[] expected = {0x12345678, 0xff102030, 0x00010203, 0x807f00ff};
        source.setRGB(0, 0, 2, 2, expected, 0, 2);
        // Detection is by content rather than a filename extension.
        Path path = write(source, "png", "pixels.not-an-image-extension");
        ImageData image = ImageReaders.read(path);
        assertEquals(2, image.width());
        assertEquals(2, image.height());
        assertEquals(expected[0], image.argb(0, 0));
        assertEquals(expected[1], image.argb(1, 0));
        assertEquals(expected[2], image.argb(0, 1));
        assertEquals(expected[3], image.argb(1, 1));
        assertArrayEquals(expected, image.argbPixels());
        assertArrayEquals(new int[]{0x34, 0x56, 0x78, 0x10, 0x20, 0x30,
                1, 2, 3, 0x7f, 0, 0xff}, image.rgb());

        int[] exposed = image.argbPixels();
        exposed[0] = 0;
        int[] rgb = image.rgb();
        rgb[0] = -1;
        assertEquals(expected[0], image.argb(0, 0));
        assertEquals(0x34, image.rgb()[0]);
        assertThrows(IndexOutOfBoundsException.class, () -> image.argb(-1, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> image.argb(2, 0));
        assertThrows(IndexOutOfBoundsException.class, () -> image.argb(0, -1));
        assertThrows(IndexOutOfBoundsException.class, () -> image.argb(0, 2));
        Files.delete(path);
        assertFalse(Files.exists(path));
    }

    @Test
    void premultipliedInputIsExposedAsNonpremultipliedArgb() throws Exception {
        var source = new BufferedImage(2, 1, BufferedImage.TYPE_INT_ARGB_PRE);
        source.setRGB(0, 0, 0x80402010);
        source.setRGB(1, 0, 0xffabcdef);
        int[] expected = source.getRGB(0, 0, 2, 1, null, 0, 2);
        Path path = write(source, "png", "premultiplied.png");
        assertArrayEquals(expected, ImageReaders.read(path).argbPixels());
    }

    @Test
    void grayscaleAndSixteenBitSamplesAreConvertedToEightBitSrgb() throws Exception {
        for (int type : new int[]{BufferedImage.TYPE_BYTE_GRAY, BufferedImage.TYPE_USHORT_GRAY}) {
            var source = new BufferedImage(3, 1, type);
            int maximum = type == BufferedImage.TYPE_BYTE_GRAY ? 255 : 65535;
            source.getRaster().setSample(0, 0, 0, 0);
            source.getRaster().setSample(1, 0, 0, maximum / 3);
            source.getRaster().setSample(2, 0, 0, maximum);
            int[] expected = source.getRGB(0, 0, 3, 1, null, 0, 3);
            Path path = write(source, "png", "gray-" + type + ".png");
            ImageData image = ImageReaders.read(path);
            assertArrayEquals(expected, image.argbPixels());
            int[] rgb = image.rgb();
            for (int x = 0; x < 3; x++) {
                assertEquals(255, image.argb(x, 0) >>> 24);
                assertEquals(rgb[3 * x], rgb[3 * x + 1]);
                assertEquals(rgb[3 * x], rgb[3 * x + 2]);
                assertTrue(rgb[3 * x] >= 0 && rgb[3 * x] <= 255);
            }
        }
    }

    @Test
    void jpegDecodesOpaqueRgbWithExpectedLossyColor() throws Exception {
        var source = solid(16, 16, 0xff4080c0, BufferedImage.TYPE_INT_RGB);
        Path path = write(source, "jpeg", "actually-jpeg.png");
        ImageData image = ImageReaders.read(path);
        assertEquals(16, image.width());
        assertEquals(16, image.height());
        for (int pixel : image.argbPixels()) {
            assertEquals(255, pixel >>> 24);
            assertTrue(Math.abs(((pixel >>> 16) & 255) - 0x40) <= 3);
            assertTrue(Math.abs(((pixel >>> 8) & 255) - 0x80) <= 3);
            assertTrue(Math.abs((pixel & 255) - 0xc0) <= 3);
        }
    }

    @Test
    void animatedGifReturnsOnlyItsFirstFrame() throws Exception {
        Path path = directory.resolve("frames.gif");
        ImageWriter writer = ImageIO.getImageWritersByFormatName("gif").next();
        try (var output = new MemoryCacheImageOutputStream(Files.newOutputStream(path))) {
            try {
                writer.setOutput(output);
                writer.prepareWriteSequence(null);
                writer.writeToSequence(new IIOImage(solid(3, 2, 0xffff0000,
                        BufferedImage.TYPE_INT_RGB), null, null), null);
                writer.writeToSequence(new IIOImage(solid(3, 2, 0xff0000ff,
                        BufferedImage.TYPE_INT_RGB), null, null), null);
                writer.endWriteSequence();
            } finally {
                writer.dispose();
            }
        }
        ImageData first = ImageReaders.read(path);
        assertEquals(3, first.width());
        assertEquals(2, first.height());
        int[] expected = new int[6];
        Arrays.fill(expected, 0xffff0000);
        assertArrayEquals(expected, first.argbPixels());
    }

    @Test
    void byteAndPixelBudgetsAcceptExactBoundariesAndRejectExcess() throws Exception {
        Path path = write(solid(3, 2, 0xff123456, BufferedImage.TYPE_INT_RGB), "png", "limits.png");
        long bytes = Files.size(path);
        ImageData image = ImageReaders.read(path, new ImageReadLimits(bytes, 6));
        assertEquals(6, image.argbPixels().length);
        assertThrows(IOException.class, () -> ImageReaders.read(path, new ImageReadLimits(bytes - 1, 6)));
        assertThrows(IOException.class, () -> ImageReaders.read(path, new ImageReadLimits(bytes, 5)));
        assertThrows(IOException.class, () -> ImageReaders.read(path, new ImageReadLimits(0, 6)));
        assertThrows(IOException.class, () -> ImageReaders.read(path, new ImageReadLimits(bytes, 0)));

        // A decoder may stop at IEND; trailing bytes still count toward the input budget.
        Files.write(path, new byte[8193], StandardOpenOption.APPEND);
        assertThrows(IOException.class, () -> ImageReaders.read(path, new ImageReadLimits(bytes, 6)));
        assertEquals(6, ImageReaders.read(path, new ImageReadLimits(Files.size(path), 6)).argbPixels().length);
        Files.delete(path);
    }

    @Test
    void rejectsHeaderDimensionsBeforeAttemptingAnImpossiblePixelAllocation() throws Exception {
        Path path = write(solid(1, 1, 0xff000000, BufferedImage.TYPE_INT_RGB), "png", "huge.png");
        byte[] bytes = Files.readAllBytes(path);
        // A real PNG IHDR with a valid CRC, but deliberately inconsistent compressed pixels.
        rewritePngDimensions(bytes, 1_000_000, 1_000_000);
        Files.write(path, bytes);
        assertThrows(IOException.class, () -> ImageReaders.read(path,
                new ImageReadLimits(bytes.length, 1)));
        assertThrows(IOException.class, () -> ImageReaders.read(path,
                new ImageReadLimits(bytes.length, Long.MAX_VALUE)));

        rewritePngDimensions(bytes, 0, 1);
        Files.write(path, bytes);
        assertThrows(IOException.class, () -> ImageReaders.read(path));
    }

    @Test
    void unsupportedTruncatedAndCorruptInputsFailInsteadOfReturningAnImage() throws Exception {
        for (byte[] bytes : new byte[][]{new byte[0], {1, 2, 3, 4}, "not an image".getBytes(java.nio.charset.StandardCharsets.UTF_8)}) {
            Path path = Files.write(directory.resolve("unsupported.png"), bytes);
            assertThrows(IOException.class, () -> ImageReaders.read(path));
            Files.delete(path);
        }
        Path valid = write(solid(4, 3, 0xff123456, BufferedImage.TYPE_INT_RGB), "png", "broken.png");
        byte[] encoded = Files.readAllBytes(valid);
        for (int length : new int[]{8, 25, 40}) {
            Files.write(valid, Arrays.copyOf(encoded, length));
            assertThrows(IOException.class, () -> ImageReaders.read(valid));
            Files.delete(valid);
        }
        byte[] corrupt = encoded.clone();
        // Damage the zlib header of the first IDAT chunk, not just an ignored ancillary CRC.
        int offset = 8;
        while (ByteBuffer.wrap(corrupt).getInt(offset + 4) != 0x49444154) {
            offset += 12 + ByteBuffer.wrap(corrupt).getInt(offset);
        }
        corrupt[offset + 8] = 0;
        Files.write(valid, corrupt);
        assertThrows(IOException.class, () -> ImageReaders.read(valid));
        Files.delete(valid);
    }

    @Test
    void validatesConfigurationAndMissingFiles() {
        assertThrows(IllegalArgumentException.class, () -> new ImageReadLimits(-1, 0));
        assertThrows(IllegalArgumentException.class, () -> new ImageReadLimits(0, -1));
        assertThrows(NullPointerException.class, () -> ImageReaders.read((Path) null));
        Path missing = directory.resolve("missing.png");
        assertThrows(NullPointerException.class, () -> ImageReaders.read(missing, null));
        assertThrows(IOException.class, () -> ImageReaders.read(missing));
    }

    @Test
    void borrowedImageStreamsRemainOpenAndBoundAllEncodedBytesIncludingTrailers() throws Exception {
        Path png = write(solid(2, 1, 0xff123456, BufferedImage.TYPE_INT_RGB), "png", "borrowed.png");
        byte[] encoded = Files.readAllBytes(png);
        var input = new BorrowedInput(encoded);
        assertEquals(0xff123456, ImageReaders.read(input).argb(0, 0));
        assertFalse(input.closed);
        assertEquals(0, input.available());

        byte[] withTrailer = Arrays.copyOf(encoded, encoded.length + 32);
        var trailer = new BorrowedInput(withTrailer);
        assertThrows(IOException.class, () -> ImageReaders.read(trailer,
                new ImageReadLimits(encoded.length, 2)));
        assertEquals(31, trailer.available()); // Reject growth after one byte, not an unbounded drain.
        assertFalse(trailer.closed);
        var exact = new BorrowedInput(withTrailer);
        assertEquals(2, ImageReaders.read(exact, new ImageReadLimits(withTrailer.length, 2)).width());
        assertFalse(exact.closed);
        var pixels = new BorrowedInput(encoded);
        assertThrows(IOException.class, () -> ImageReaders.read(pixels,
                new ImageReadLimits(encoded.length, 1)));
        assertFalse(pixels.closed);
        var unsupported = new BorrowedInput(new byte[]{1, 2, 3});
        assertThrows(IOException.class, () -> ImageReaders.read(unsupported));
        assertFalse(unsupported.closed);
    }

    private static final class BorrowedInput extends ByteArrayInputStream {
        private boolean closed;

        BorrowedInput(byte[] bytes) { super(bytes); }

        @Override public void close() throws IOException {
            closed = true;
            super.close();
        }
    }

    private Path write(BufferedImage image, String format, String name) throws IOException {
        Path path = directory.resolve(name);
        ImageWriter writer = ImageIO.getImageWritersByFormatName(format).next();
        try (var output = new MemoryCacheImageOutputStream(Files.newOutputStream(path))) {
            try {
                writer.setOutput(output);
                writer.write(image);
            } finally {
                writer.dispose();
                image.flush();
            }
        }
        return path;
    }

    private static BufferedImage solid(int width, int height, int argb, int type) {
        var image = new BufferedImage(width, height, type);
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                image.setRGB(x, y, argb);
            }
        }
        return image;
    }

    private static void rewritePngDimensions(byte[] bytes, int width, int height) {
        ByteBuffer.wrap(bytes).putInt(16, width).putInt(20, height);
        var crc = new CRC32();
        crc.update(bytes, 12, 17);
        ByteBuffer.wrap(bytes).putInt(29, (int) crc.getValue());
    }
}
