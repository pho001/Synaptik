package io.github.pho001.synaptik.data.image;

import java.util.Objects;

/**
 * First-frame, nonpremultiplied ARGB8 pixels in sRGB, in row-major order.
 * Decoding converts higher-depth or other color-model samples to eight-bit channels;
 * EXIF orientation is not automatically applied. No resize or normalization is performed.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tinyReaders"}
 */
public final class ImageData {
    // Every returned representation, including the three-channel RGB array, must fit a Java array.
    static final int MAX_PIXELS = (Integer.MAX_VALUE - 8) / 3;

    private final int width;
    private final int height;
    private final int[] pixels;

    /** Takes ownership of a freshly allocated array; only the reader may transfer ownership. */
    ImageData(int width, int height, int[] pixels) {
        Objects.requireNonNull(pixels, "pixels");
        long count = (long) width * height;
        if (width <= 0 || height <= 0 || count > MAX_PIXELS || count != pixels.length) {
            throw new IllegalArgumentException("Invalid image dimensions or pixel storage");
        }
        this.width = width;
        this.height = height;
        this.pixels = pixels;
    }

    /** {@return positive first-frame width in pixels} */
    public int width() {
        return width;
    }

    /** {@return positive first-frame height in pixels} */
    public int height() {
        return height;
    }

    /**
     * Reads one nonpremultiplied packed pixel.
     * @param x zero-based horizontal coordinate below {@link #width()}
     * @param y zero-based vertical coordinate below {@link #height()}
     * @return packed {@code 0xAARRGGBB} sRGB channel bits
     * @throws IndexOutOfBoundsException if either coordinate is outside the image
     */
    public int argb(int x, int y) {
        Objects.checkIndex(x, width);
        Objects.checkIndex(y, height);
        return pixels[y * width + x];
    }

    /** {@return independent row-major array with one packed {@code 0xAARRGGBB} integer per pixel} */
    public int[] argbPixels() {
        return pixels.clone();
    }

    /**
     * Drops alpha without compositing and expands RGB channels.
     * @return independent HWC-flattened RGB components in 0..255, indexed by {@code 3*(y*width+x)+c}
     */
    public int[] rgb() {
        int[] rgb = new int[pixels.length * 3];
        int channel = 0;
        for (int pixel : pixels) {
            rgb[channel++] = (pixel >>> 16) & 0xff;
            rgb[channel++] = (pixel >>> 8) & 0xff;
            rgb[channel++] = pixel & 0xff;
        }
        return rgb;
    }
}
