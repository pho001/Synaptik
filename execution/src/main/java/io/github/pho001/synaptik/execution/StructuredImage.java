package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Shape;

import javax.imageio.ImageIO;
import javax.imageio.stream.ImageInputStreamImpl;
import java.awt.color.ColorSpace;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import java.util.Locale;
import java.util.Objects;

/** Decodes an in-memory byte tensor without staging encoded bytes or decoded pixels on disk. */
final class StructuredImage {
    private static final ValueLayout.OfInt LANE = ValueLayout.JAVA_INT_UNALIGNED;
    private static final int MAX_DECODED_BYTES = 256 << 20;

    private StructuredImage() {}

    static HostValue decode(String format, Value input) {
        var encoded = StructuredTensors.tensor(input, "ImageDecoder");
        int channels = format.equals("Grayscale") ? 1 : 3;
        var image = read(encoded.data(), channels);
        if (image == null) {
            return HostValue.adoptCanonical(new TensorDescriptor(NarrowInteger.UINT8, Shape.of(0, 0, channels)), new byte[0]);
        }
        int width = image.getWidth(), height = image.getHeight();
        var descriptor = new TensorDescriptor(NarrowInteger.UINT8, Shape.of(height, width, channels));
        byte[] bytes = new byte[height * width * channels * Integer.BYTES];
        var output = MemorySegment.ofArray(bytes);
        var pixels = image.getRaster();
        var colors = image.getColorModel();
        boolean gray = colors.getColorSpace().getType() == ColorSpace.TYPE_GRAY;
        boolean bgr = format.equals("BGR");
        int grayBits = gray ? pixels.getSampleModel().getSampleSize(0) : 0;
        long index = 0;
        Object pixel = null;
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                if (gray) {
                    // Component samples are already perceptual intensities for these files. Do not apply the
                    // linear CS_GRAY -> sRGB conversion used by BufferedImage.getRGB().
                    int sample = graySample(pixels.getSample(x, y, 0), grayBits);
                    for (int channel = 0; channel < channels; channel++) output.setAtIndex(LANE, index++, sample);
                } else {
                    pixel = pixels.getDataElements(x, y, pixel);
                    int rgb = colors.getRGB(pixel);
                    int red = rgb >>> 16 & 255, green = rgb >>> 8 & 255, blue = rgb & 255;
                    if (channels == 1) {
                        output.setAtIndex(LANE, index++, (red * 19595 + green * 38470 + blue * 7471 + 32768) >>> 16);
                    } else {
                        output.setAtIndex(LANE, index++, bgr ? blue : red);
                        output.setAtIndex(LANE, index++, green);
                        output.setAtIndex(LANE, index++, bgr ? red : blue);
                    }
                }
            }
        }
        return HostValue.adoptCanonical(descriptor, bytes);
    }

    private static int graySample(int sample, int bits) {
        if (bits >= 8) return sample >>> (bits - 8) & 255;
        int max = (1 << bits) - 1;
        return (sample * 255 + max / 2) / max;
    }

    private static BufferedImage read(MemorySegment data, int channels) {
        try (var stream = new EncodedStream(data)) {
            var candidates = ImageIO.getImageReaders(stream);
            while (candidates.hasNext()) {
                var reader = candidates.next();
                try {
                    if (!supported(reader.getFormatName())) continue;
                    stream.seek(0);
                    stream.setByteOrder(ByteOrder.BIG_ENDIAN);
                    reader.setInput(stream, false, true);
                    int width = reader.getWidth(0), height = reader.getHeight(0);
                    long maxPixels = MAX_DECODED_BYTES / (Math.max(channels, 4) * Integer.BYTES);
                    if (width <= 0 || height <= 0 || (long) width * height > maxPixels) return null;
                    boolean[] warned = {false};
                    reader.addIIOReadWarningListener((source, warning) -> warned[0] = true);
                    var image = reader.read(0);
                    if (!warned[0] && image != null && image.getWidth() == width && image.getHeight() == height) return image;
                } catch (IOException | RuntimeException invalid) {
                    // A provider that recognized the prefix can still reject the data; try the next matching provider.
                } finally {
                    reader.dispose();
                }
            }
        } catch (IOException | RuntimeException invalid) {
            // Detection itself can fail for an invalid header.
        }
        return null;
    }

    private static boolean supported(String name) {
        return switch (name.toLowerCase(Locale.ROOT)) {
            case "bmp", "jpeg", "jpeg2000", "jpeg 2000", "jp2", "tif", "tiff", "png", "webp", "pnm", "pam", "pbm", "pgm", "ppm" -> true;
            default -> false;
        };
    }

    private static final class EncodedStream extends ImageInputStreamImpl {
        private final MemorySegment lanes;
        private final long length;

        EncodedStream(MemorySegment lanes) {
            this.lanes = lanes;
            this.length = lanes.byteSize() / Integer.BYTES;
        }

        @Override public long length() { return length; }

        @Override public int read() throws IOException {
            checkClosed();
            bitOffset = 0;
            return streamPos < length ? lanes.getAtIndex(LANE, streamPos++) : -1;
        }

        @Override public int read(byte[] target, int offset, int count) throws IOException {
            Objects.checkFromIndexSize(offset, count, target.length);
            checkClosed();
            bitOffset = 0;
            if (count == 0) return 0;
            if (streamPos >= length) return -1;
            int n = (int) Math.min(count, length - streamPos);
            for (int i = 0; i < n; i++) target[offset + i] = (byte) lanes.getAtIndex(LANE, streamPos + i);
            streamPos += n;
            return n;
        }
    }
}
