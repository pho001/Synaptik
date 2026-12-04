package io.github.pho001.synaptik.data.image;

import io.github.pho001.synaptik.data.internal.BoundedInputStream;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Objects;
import javax.imageio.ImageIO;
import javax.imageio.ImageReader;
import javax.imageio.stream.MemoryCacheImageInputStream;

/**
 * Content-detected standard ImageIO decoding, with memory-only encoded caching.
 * Reads frame zero only. Limits are not a sandbox against codec or plugin CPU/memory behavior.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="imageReadOverloads"}
 */
public final class ImageReaders {
    private ImageReaders() {}

    /**
     * Reads frame zero using default byte/pixel limits.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="imageReadOverloads"}
     * @param path encoded image file opened and closed by this call
     * @return detached nonpremultiplied ARGB8/sRGB pixels without resize/orientation correction
     * @throws IOException if input is unsupported, corrupt, oversized or unreadable
     */
    public static ImageData read(Path path) throws IOException {
        return read(path, ImageReadLimits.defaults());
    }

    /**
     * Reads an explicitly bounded source file and closes its stream.
     * Validates all encoded bytes before decoding and dimensions before pixels; both ARGB and RGB
     * representations must fit Java arrays.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="imageReadOverloads"}
     * @param path encoded source file, detected by content rather than suffix
     * @param limits total encoded bytes and first-frame pixel-area ceilings
     * @return detached ARGB8/sRGB frame-zero pixels
     * @throws IOException if format, dimensions, decode, limits or I/O fail
     */
    public static ImageData read(Path path, ImageReadLimits limits) throws IOException {
        Objects.requireNonNull(path, "path");
        Objects.requireNonNull(limits, "limits");
        try (var input = Files.newInputStream(path)) {
            return read(input, limits);
        }
    }

    /**
     * Reads frame zero with default limits; never closes the borrowed stream.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="imageReadOverloads"}
     * @param input caller-owned encoded image source, including trailers
     * @return detached nonpremultiplied ARGB8/sRGB pixels
     * @throws IOException if source is unsupported, invalid, oversized or unreadable
     */
    public static ImageData read(InputStream input) throws IOException {
        return read(input, ImageReadLimits.defaults());
    }

    /**
     * Bounds/cache-validates all encoded content, including trailers, before decoding frame zero.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="imageReadOverloads"}
     * @param source caller-owned stream; never closed, including on failure
     * @param limits encoded-byte and decoded-area ceilings, not a bound on arbitrary plugin work
     * @return detached ARGB8/sRGB pixels; no resize, normalization or EXIF orientation correction
     * @throws IOException if decoding, dimensions, storage ceilings or source I/O fail
     */
    public static ImageData read(InputStream source, ImageReadLimits limits) throws IOException {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(limits, "limits");
        // MemoryCacheImageInputStream owns its cache, not the wrapped borrowed stream.
        var bounded = new BoundedInputStream(source, limits.maxBytes());
        try (var input = new MemoryCacheImageInputStream(bounded)) {
            // Cache to EOF first: decoders can stop before trailing bytes, which still count.
            byte[] chunk = new byte[8192];
            while (input.read(chunk) != -1) {
                // MemoryCacheImageInputStream retains the bounded encoded content for seeking.
            }
            input.seek(0);
            var readers = ImageIO.getImageReaders(input);
            if (!readers.hasNext()) {
                throw new IOException("Unsupported or corrupt image");
            }
            ImageReader reader = readers.next();
            try {
                reader.setInput(input, true, true);
                int width = reader.getWidth(0);
                int height = reader.getHeight(0);
                long count = (long) width * height;
                if (width <= 0 || height <= 0 || count > limits.maxPixels()
                        || count > ImageData.MAX_PIXELS) {
                    throw new IOException("Image dimensions exceed pixel or Java storage limits: "
                            + width + "x" + height);
                }
                BufferedImage image = reader.read(0);
                if (image == null) {
                    throw new IOException("Image reader returned no first frame");
                }
                try {
                    if (image.getWidth() != width || image.getHeight() != height) {
                        throw new IOException("Decoded image dimensions differ from its header");
                    }
                    int[] pixels = image.getRGB(0, 0, width, height, null, 0, width);
                    return new ImageData(width, height, pixels);
                } finally {
                    image.flush();
                }
            } catch (RuntimeException failure) {
                throw new IOException("Cannot decode image", failure);
            } finally {
                reader.dispose();
            }
        }
    }
}
