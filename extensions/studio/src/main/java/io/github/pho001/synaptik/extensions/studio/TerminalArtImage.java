package io.github.pho001.synaptik.extensions.studio;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.UncheckedIOException;

/** Premultiplied summed-area maps permit toolkit-free area sampling of transparent moving layers. */
final class TerminalArtImage {
    private static final double WIDTH = 1536, HEIGHT = 1024;
    final int fullWidth, fullHeight, left, top, width, height;
    final int[][] sums;
    private record Raster(int width, int height, int[] colors) {}
    private volatile Raster cached;
    TerminalArtImage(int fullWidth, int fullHeight, int left, int top, int width, int height, int[][] sums) {
        this.fullWidth = fullWidth; this.fullHeight = fullHeight; this.left = left; this.top = top;
        this.width = width; this.height = height; this.sums = sums;
    }
    int[] raster(int columns, int rows) {
        var raster = cached;
        if (raster != null && raster.width == columns && raster.height == rows) return raster.colors;
        int[] colors = new int[columns * rows];
        for (int y = 0; y < rows; y++) for (int x = 0; x < columns; x++)
            colors[y * columns + x] = sample((x + .5) * WIDTH / columns, (y + .5) * HEIGHT / rows,
                    WIDTH / columns, HEIGHT / rows) & 0xffffff;
        cached = new Raster(columns, rows, colors);
        return colors;
    }
    static TerminalArtImage load(String name) {
        String path = "/io/github/pho001/synaptik/extensions/studio/splash/" + name + ".rgba";
        var stream = TerminalArtImage.class.getResourceAsStream(path);
        if (stream == null) throw new IllegalStateException("Missing terminal art: " + path);
        try (var input = new DataInputStream(stream)) {
            int fullWidth = input.readUnsignedShort(), fullHeight = input.readUnsignedShort();
            int left = input.readUnsignedShort(), top = input.readUnsignedShort();
            int width = input.readUnsignedShort(), height = input.readUnsignedShort();
            int length = Math.multiplyExact(Math.multiplyExact(width, height), 4);
            byte[] pixels = input.readNBytes(length);
            if (pixels.length != length) throw new IOException("Truncated terminal art: " + path);
            int[][] sums = new int[4][(width + 1) * (height + 1)];
            for (int y = 1; y <= height; y++) for (int x = 1; x <= width; x++) {
                int source = ((y - 1) * width + x - 1) * 4, target = y * (width + 1) + x;
                int alpha = pixels[source + 3] & 255;
                for (int channel = 0; channel < 4; channel++) {
                    int value = channel == 3 ? alpha : (pixels[source + channel] & 255) * alpha / 255;
                    sums[channel][target] = value + sums[channel][target - 1] + sums[channel][target - width - 1] - sums[channel][target - width - 2];
                }
            }
            return new TerminalArtImage(fullWidth, fullHeight, left, top, width, height, sums);
        } catch (IOException failure) { throw new UncheckedIOException(failure); }
    }
    int sample(double x, double y, double dx, double dy) {
        double sx = x * fullWidth / WIDTH - left, sy = y * fullHeight / HEIGHT - top;
        double rx = Math.max(.5, dx * fullWidth / WIDTH / 2), ry = Math.max(.5, dy * fullHeight / HEIGHT / 2);
        double x0 = Math.max(0, sx - rx), y0 = Math.max(0, sy - ry);
        double x1 = Math.min(width, sx + rx), y1 = Math.min(height, sy + ry);
        if (x1 <= x0 || y1 <= y0) return 0;
        double alphaSum = rectangle(3, x0, y0, x1, y1);
        if (alphaSum < .5) return 0;
        int alpha = Math.min(255, (int) Math.round(alphaSum / (4 * rx * ry)));
        int color = alpha << 24;
        for (int channel = 0; channel < 3; channel++)
            color |= Math.min(255, (int) Math.round(rectangle(channel, x0, y0, x1, y1) * 255 / alphaSum)) << (16 - channel * 8);
        // A small source-only contrast lift separates existing edges before any electrical effects.
        // Normalize by alpha so transparent sprite margins cannot create a dark fringe.
        double bx0 = Math.max(0, sx - rx * 5), by0 = Math.max(0, sy - ry * 5);
        double bx1 = Math.min(width, sx + rx * 5), by1 = Math.min(height, sy + ry * 5);
        double localAlpha = rectangle(3, bx0, by0, bx1, by1);
        double localLight = (3 * rectangle(0, bx0, by0, bx1, by1)
                + 5 * rectangle(1, bx0, by0, bx1, by1)
                + 2 * rectangle(2, bx0, by0, bx1, by1)) * 25.5 / localAlpha;
        return (alpha << 24) | TerminalImageEncoder.emphasizeEdge(color & 0xffffff, localLight);
    }
    private double rectangle(int channel, double x0, double y0, double x1, double y1) {
        return integral(channel, x1, y1) - integral(channel, x0, y1) - integral(channel, x1, y0) + integral(channel, x0, y0);
    }
    private double integral(int channel, double x, double y) {
        int ix = Math.min(width - 1, (int) x), iy = Math.min(height - 1, (int) y), stride = width + 1;
        double fx = x - ix, fy = y - iy;
        int i = iy * stride + ix;
        double upper = mix(sums[channel][i], sums[channel][i + 1], fx);
        double lower = mix(sums[channel][i + stride], sums[channel][i + stride + 1], fx);
        return mix(upper, lower, fy);
    }

    private static double mix(double a, double b, double t) { return a + (b - a) * t; }
}
