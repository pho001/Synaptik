package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.data.image.ImageReaders;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.Locale;
import java.util.function.BooleanSupplier;

/** One detached frame in row-major ARGB. Native buffers remain with their capture session. */
record CameraFrame(int width, int height, int[] pixels) {
    enum Format { BGRA, RGB, BGR, YUYV }
    static final int MAX_PIXELS = 16_777_216;

    CameraFrame {
        if (size(width, height) != pixels.length) throw new IllegalArgumentException("Camera frame has the wrong pixel count.");
    }

    int argb(int x, int y) { return pixels[y * width + x]; }

    static CameraFrame capture(int device, BooleanSupplier cancelled) throws IOException {
        ExperimentData.check(cancelled);
        try {
            return switch (System.getProperty("os.name", "").toLowerCase(Locale.ROOT)) {
                case "mac os x", "darwin" -> MacCamera.capture(device, cancelled);
                case "linux" -> LinuxCamera.capture(device, cancelled);
                default -> throw new IOException("Camera capture supports macOS and Linux.");
            };
        } catch (LinkageError | IllegalCallerException unavailable) {
            throw new IOException("Could not initialize the system camera API.", unavailable);
        }
    }

    static CameraFrame jpeg(MemorySegment data) throws IOException {
        // Use the existing bounded decoder for cameras that deliver MJPEG.
        var image = ImageReaders.read(new ByteArrayInputStream(data.toArray(ValueLayout.JAVA_BYTE)));
        size(image.width(), image.height());
        return new CameraFrame(image.width(), image.height(), image.argbPixels());
    }

    static int size(int width, int height) {
        long count = (long) width * height;
        if (width <= 0 || height <= 0 || count > MAX_PIXELS)
            throw new IllegalArgumentException("Unsupported camera frame size: " + width + " × " + height + ".");
        return (int) count;
    }

    static CameraFrame packed(int width, int height, long stride, MemorySegment bytes, Format format) {
        int size = size(width, height);
        long rowWidth = (long) width * switch (format) { case BGRA -> 4; case RGB, BGR -> 3; case YUYV -> 2; };
        if (format == Format.YUYV && (width & 1) != 0)
            throw new IllegalArgumentException("A YUYV frame must have an even width.");
        if (stride < rowWidth || stride > Integer.MAX_VALUE || (height - 1L) * stride + rowWidth > bytes.byteSize())
            throw new IllegalArgumentException("Camera frame contains an incomplete row.");
        var pixels = new int[size];
        for (int y = 0; y < height; y++) {
            long offset = y * stride;
            int pixel = y * width;
            if (format == Format.YUYV) {
                for (int x = 0; x < width; x += 2, offset += 4) {
                    int u = component(bytes, offset + 1) - 128, v = component(bytes, offset + 3) - 128;
                    pixels[pixel + x] = yuv(component(bytes, offset), u, v);
                    pixels[pixel + x + 1] = yuv(component(bytes, offset + 2), u, v);
                }
            } else {
                int step = format == Format.BGRA ? 4 : 3;
                int red = format == Format.RGB ? 0 : 2, blue = 2 - red;
                for (int x = 0; x < width; x++, offset += step) {
                    pixels[pixel + x] = 0xff000000 | component(bytes, offset + red) << 16
                            | component(bytes, offset + 1) << 8 | component(bytes, offset + blue);
                }
            }
        }
        return new CameraFrame(width, height, pixels);
    }

    private static int component(MemorySegment bytes, long offset) {
        return Byte.toUnsignedInt(bytes.get(ValueLayout.JAVA_BYTE, offset));
    }

    private static int yuv(int luma, int u, int v) {
        int y = 298 * (luma - 16);
        return 0xff000000 | clamp((y + 409 * v + 128) >> 8) << 16
                | clamp((y - 100 * u - 208 * v + 128) >> 8) << 8 | clamp((y + 516 * u + 128) >> 8);
    }

    private static int clamp(int value) { return Math.clamp(value, 0, 255); }
}
