package io.github.pho001.synaptik.extensions.studio;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Arrays;

/** Fits measured Unicode ink coverage to source pixels, preserving the source's colors and geometry. */
final class TerminalImageEncoder {
    static final int WIDTH = 8, HEIGHT = 16, SAMPLES = WIDTH * HEIGHT;
    private static final int SHORTLIST = 16;
    private record Glyph(char character, double[] coverage, double sum, double squared, double determinant, long low, long high) {}
    private static final Glyph[] GLYPHS = load();
    private static final class InductionGlyphs { static final Glyph[] ALL = load("induction-glyphs"); }
    // Continuous relief avoids turning paint grain or fine engraving into fake dots and scratches.
    private static final Glyph[] SOLID_GLYPHS = Arrays.stream(GLYPHS)
            .filter(g -> g.character >= '\u2580' && g.character <= '\u259f'
                    && (g.character < '\u2591' || g.character > '\u2593')).toArray(Glyph[]::new);

    static final class Scratch {
        final int[] red = new int[SAMPLES], green = new int[SAMPLES], blue = new int[SAMPLES];
        final int[] candidates = new int[SHORTLIST], distances = new int[SHORTLIST];
        final double[] weights = new double[SAMPLES];
    }

    /** Only unchanged source tiles are reused; there is no temporal filtering or motion smearing. */
    static final class Cache {
        final SplashAnimation.Variant variant;
        final int width, height;
        private final int[] samples, foreground, background;
        private final char[] glyphs;
        private final boolean[] valid;
        Cache(SplashAnimation.Variant variant, int width, int height) {
            this.variant = variant; this.width = width; this.height = height;
            int count = width * height;
            samples = new int[count * SAMPLES]; foreground = new int[count]; background = new int[count];
            glyphs = new char[count]; valid = new boolean[count];
        }
        void cell(SplashAnimation.Frame frame, int x, int y, int index, int[] source, Scratch scratch) {
            int start = index * SAMPLES;
            if (valid[index] && Arrays.equals(samples, start, start + SAMPLES, source, 0, SAMPLES)) {
                frame.cell(x, y, glyphs[index], foreground[index], background[index]); return;
            }
            TerminalImageEncoder.cell(frame, x, y, source, scratch, variant == SplashAnimation.Variant.G1_UNICODE_DETAIL
                    || variant == SplashAnimation.Variant.BRAIN_UNICODE_DETAIL || variant.induction(), variant == SplashAnimation.Variant.G1_UNICODE_DETAIL);
            System.arraycopy(source, 0, samples, start, SAMPLES);
            foreground[index] = frame.color(x, y); background[index] = frame.background(x, y);
            glyphs[index] = frame.glyph(x, y); valid[index] = true;
        }
    }

    private TerminalImageEncoder() {}

    static void cell(SplashAnimation.Frame frame, int x, int y, int[] samples, Scratch scratch) {
        cell(frame, x, y, samples, scratch, false);
    }

    private static void cell(SplashAnimation.Frame frame, int x, int y, int[] samples, Scratch scratch, boolean solid) {
        cell(frame, x, y, samples, scratch, solid, false);
    }

    private static void cell(SplashAnimation.Frame frame, int x, int y, int[] samples, Scratch scratch, boolean solid, boolean leadingSafe) {
        Glyph[] shapes = solid ? SOLID_GLYPHS : GLYPHS;
        double sumR = 0, sumG = 0, sumB = 0, sumLight = 0, totalWeight = 0, squared = 0;
        int minR = 255, minG = 255, minB = 255, maxR = 0, maxG = 0, maxB = 0;
        for (int i = 0; i < SAMPLES; i++) {
            int color = samples[i], r = (color >> 16) & 255, g = (color >> 8) & 255, b = color & 255;
            scratch.red[i] = r; scratch.green[i] = g; scratch.blue[i] = b;
            if (solid) {
                minR = Math.min(minR, r); minG = Math.min(minG, g); minB = Math.min(minB, b);
                maxR = Math.max(maxR, r); maxG = Math.max(maxG, g); maxB = Math.max(maxB, b);
            }
        }
        for (int i = 0; i < SAMPLES; i++) {
            int x0 = i % WIDTH == 0 ? i : i - 1, x1 = i % WIDTH == WIDTH - 1 ? i : i + 1;
            int y0 = i < WIDTH ? i : i - WIDTH, y1 = i >= SAMPLES - WIDTH ? i : i + WIDTH;
            double gradient = (Math.abs(light(scratch, x0) - light(scratch, x1))
                    + Math.abs(light(scratch, y0) - light(scratch, y1))) / 2;
            // Fit the actual source edge more closely than a broad, smooth metal surface.
            double weight = 1 + Math.min(6, gradient / 24);
            scratch.weights[i] = weight; totalWeight += weight;
            int r = scratch.red[i], g = scratch.green[i], b = scratch.blue[i];
            sumR += r * weight; sumG += g * weight; sumB += b * weight;
            sumLight += (3 * r + 5 * g + 2 * b) * weight;
            squared += (3 * r * r + 5 * g * g + 2 * b * b) * weight;
        }
        double meanR = sumR / totalWeight, meanG = sumG / totalWeight, meanB = sumB / totalWeight;
        double bestError = squared - (3 * sumR * sumR + 5 * sumG * sumG + 2 * sumB * sumB) / totalWeight;
        int foreground = rgb(meanR, meanG, meanB), background = foreground;
        char character = ' ';
        if (bestError > 32) {
            long low = 0, high = 0;
            for (int i = 0; i < SAMPLES; i++)
                if ((3 * scratch.red[i] + 5 * scratch.green[i] + 2 * scratch.blue[i]) * totalWeight > sumLight) {
                    if (i < 64) low |= 1L << i; else high |= 1L << (i - 64);
                }
            Arrays.fill(scratch.distances, Integer.MAX_VALUE);
            for (int i = 0; i < shapes.length; i++) {
                int distance = Long.bitCount(low ^ shapes[i].low) + Long.bitCount(high ^ shapes[i].high);
                distance = Math.min(distance, SAMPLES - distance);
                int place = SHORTLIST - 1;
                if (distance >= scratch.distances[place]) continue;
                while (place > 0 && distance < scratch.distances[place - 1]) {
                    scratch.distances[place] = scratch.distances[place - 1];
                    scratch.candidates[place] = scratch.candidates[place - 1]; place--;
                }
                scratch.distances[place] = distance; scratch.candidates[place] = i;
            }
            // The small solid palette can be checked in full, including safe fallback bands outside the shortlist.
            int candidateCount = leadingSafe ? shapes.length : SHORTLIST;
            for (int candidate = 0; candidate < candidateCount; candidate++) {
                if (!leadingSafe && scratch.distances[candidate] == Integer.MAX_VALUE) break;
                Glyph glyph = shapes[leadingSafe ? candidate : scratch.candidates[candidate]];
                double maskR = 0, maskG = 0, maskB = 0, maskSum = 0, maskSquared = 0;
                for (int i = 0; i < SAMPLES; i++) {
                    double coverage = glyph.coverage[i], weighted = coverage * scratch.weights[i];
                    maskSum += weighted; maskSquared += coverage * weighted;
                    maskR += scratch.red[i] * weighted;
                    maskG += scratch.green[i] * weighted;
                    maskB += scratch.blue[i] * weighted;
                }
                double determinant = totalWeight * maskSquared - maskSum * maskSum;
                double dr = (totalWeight * maskR - maskSum * sumR) / determinant;
                double dg = (totalWeight * maskG - maskSum * sumG) / determinant;
                double db = (totalWeight * maskB - maskSum * sumB) / determinant;
                double br = (sumR - dr * maskSum) / totalWeight, fr = bounded(br + dr, minR, maxR, solid);
                double bg = (sumG - dg * maskSum) / totalWeight, fg = bounded(bg + dg, minG, maxG, solid);
                double bb = (sumB - db * maskSum) / totalWeight, fb = bounded(bb + db, minB, maxB, solid);
                br = bounded(br, minR, maxR, solid); bg = bounded(bg, minG, maxG, solid); bb = bounded(bb, minB, maxB, solid);
                // Fonts such as SF Mono leave leading above block ink. It is painted in the cell background.
                // A narrow vertical or upper block is safe only if that background already matches the source.
                // Full-width bottom bands have just two contiguous colors even with font leading.
                if (leadingSafe && !(glyph.character >= '\u2581' && glyph.character <= '\u2587')
                        && !leadingMatches(scratch, br, bg, bb)) continue;
                dr = fr - br; dg = fg - bg; db = fb - bb;
                double error = squared + 3 * residual(sumR, maskR, br, dr, totalWeight, maskSum, maskSquared)
                        + 5 * residual(sumG, maskG, bg, dg, totalWeight, maskSum, maskSquared)
                        + 2 * residual(sumB, maskB, bb, db, totalWeight, maskSum, maskSquared);
                if (error < bestError) {
                    bestError = error; foreground = rgb(fr, fg, fb); background = rgb(br, bg, bb); character = glyph.character;
                }
            }
        }
        frame.cell(x, y, character, foreground, background);
    }

    /** Keep the fitted wire shape fixed; a passing impulse must not invent a dot or repaint empty cell space. */
    static void highlight(SplashAnimation.Frame frame, int x, int y, float[] conductor, float[] impulse, int light) {
        highlight(frame, x, y, conductor, impulse, light, GLYPHS, false);
    }

    static void inductionHighlight(SplashAnimation.Frame frame, int x, int y, float[] conductor, float[] impulse, int light) {
        highlight(frame, x, y, conductor, impulse, light, InductionGlyphs.ALL, true);
    }

    private static void highlight(SplashAnimation.Frame frame, int x, int y, float[] conductor, float[] impulse, int light, Glyph[] atlas, boolean quantizedWire) {
        char character = frame.glyph(x, y);
        Glyph shape = null;
        for (Glyph glyph : atlas) if (glyph.character == character) { shape = glyph; break; }
        double foregroundArea = 0, foregroundWire = 0, foregroundHeat = 0;
        double backgroundArea = 0, backgroundWire = 0, backgroundHeat = 0;
        double foregroundNear = 0, backgroundNear = 0;
        for (int i = 0; i < SAMPLES; i++) {
            double ink = shape == null ? 0 : shape.coverage[i], blank = 1 - ink;
            foregroundArea += ink; foregroundWire += ink * conductor[i]; foregroundHeat += ink * impulse[i];
            backgroundArea += blank; backgroundWire += blank * conductor[i]; backgroundHeat += blank * impulse[i];
            if (quantizedWire) {
                double near = nearWire(conductor, i);
                foregroundNear += ink * near; backgroundNear += blank * near;
            }
        }
        int foreground = frame.color(x, y), background = frame.background(x, y);
        // Only the part of a cell that already represents copper may change color.
        double precision = quantizedWire ? .40 : .85;
        if (foregroundArea > .01 && foregroundWire / foregroundArea >= precision
                && (!quantizedWire || foregroundNear / foregroundArea >= .95))
            foreground = illuminate(foreground, light, quantizedWire ? Math.min(1, 2.8 * foregroundHeat / foregroundWire) : foregroundHeat / foregroundArea);
        if (backgroundArea > .01 && backgroundWire / backgroundArea >= precision
                && (!quantizedWire || backgroundNear / backgroundArea >= .95))
            background = illuminate(background, light, quantizedWire ? Math.min(1, 2.8 * backgroundHeat / backgroundWire) : backgroundHeat / backgroundArea);
        frame.cell(x, y, character, foreground, background);
    }

    /** Give a real thin wire a stable glyph component before animation; never color a free-space dot. */
    static void inductionConductorCell(SplashAnimation.Frame frame, int x, int y, int[] source, float[] conductor) {
        Glyph selected = null;
        double best = Double.POSITIVE_INFINITY;
        for (Glyph glyph : InductionGlyphs.ALL) for (boolean inverse : new boolean[]{false, true}) {
            double area = 0, supported = 0, nearby = 0, error = 0;
            for (int i = 0; i < SAMPLES; i++) {
                double ink = inverse ? 1 - glyph.coverage[i] : glyph.coverage[i];
                area += ink; supported += ink * conductor[i];
                nearby += ink * nearWire(conductor, i);
                double d = ink - conductor[i]; error += d * d;
            }
            // Quantize the visible wire by at most two subcell samples (one quarter of a column).
            if (area < .4 || supported / area < .40 || nearby / area < .95 || error >= best) continue;
            selected = glyph; best = error;
        }
        if (selected == null) return;
        double sum = selected.sum, square = selected.squared;
        int foreground = 0, background = 0;
        for (int shift : new int[]{16, 8, 0}) {
            double total = 0, weighted = 0;
            int min = 255, max = 0;
            for (int i = 0; i < SAMPLES; i++) {
                int color = (source[i] >> shift) & 255;
                total += color; weighted += color * selected.coverage[i];
                min = Math.min(min, color); max = Math.max(max, color);
            }
            double delta = (SAMPLES * weighted - sum * total) / (SAMPLES * square - sum * sum);
            double bg = (total - delta * sum) / SAMPLES;
            foreground |= (int) Math.round(bounded(bg + delta, min, max, true)) << shift;
            background |= (int) Math.round(bounded(bg, min, max, true)) << shift;
        }
        frame.cell(x, y, selected.character, foreground, background);
    }

    private static double nearWire(float[] conductor, int i) {
        double result = conductor[i];
        int x = i % WIDTH, y = i / WIDTH;
        for (int yy = Math.max(0, y - 2); yy <= Math.min(HEIGHT - 1, y + 2); yy++)
            for (int xx = Math.max(0, x - 2); xx <= Math.min(WIDTH - 1, x + 2); xx++)
                if ((xx - x) * (xx - x) + (yy - y) * (yy - y) <= 4)
                    result = Math.max(result, conductor[yy * WIDTH + xx]);
        return result;
    }

    private static int illuminate(int color, int light, double amount) {
        return rgb(((color >> 16) & 255) * (1 - amount) + ((light >> 16) & 255) * amount,
                ((color >> 8) & 255) * (1 - amount) + ((light >> 8) & 255) * amount,
                (color & 255) * (1 - amount) + (light & 255) * amount);
    }

    /** Bounded luminance sharpening: retain the source hue and leave flat or very dark areas alone. */
    static int emphasizeEdge(int rgb, double localLight) {
        int r = (rgb >> 16) & 255, g = (rgb >> 8) & 255, b = rgb & 255;
        double light = (3 * r + 5 * g + 2 * b) / 10.0;
        double detail = light - localLight;
        if (light < 8 || Math.abs(detail) <= 3) return rgb;
        double delta = Math.copySign(Math.min(12, (Math.abs(detail) - 3) * .6), detail);
        double scale = Math.max(.84, Math.min(1.16, 1 + delta / light));
        scale = Math.min(scale, 255.0 / Math.max(r, Math.max(g, b)));
        return ((int) Math.round(r * scale) << 16) | ((int) Math.round(g * scale) << 8) | (int) Math.round(b * scale);
    }

    private static double residual(double sum, double maskPixels, double base, double delta, double weight, double maskSum, double maskSquared) {
        return weight * base * base + delta * delta * maskSquared + 2 * base * delta * maskSum
                - 2 * base * sum - 2 * delta * maskPixels;
    }
    private static boolean leadingMatches(Scratch source, double r, double g, double b) {
        for (int i = 0; i < WIDTH * 3; i++)
            if (Math.abs(source.red[i] - r) > 18 || Math.abs(source.green[i] - g) > 18
                    || Math.abs(source.blue[i] - b) > 18) return false;
        return true;
    }
    private static double light(Scratch scratch, int i) {
        return (3 * scratch.red[i] + 5 * scratch.green[i] + 2 * scratch.blue[i]) / 10.0;
    }
    private static double channel(double value) { return Math.max(0, Math.min(255, value)); }
    private static double bounded(double value, int minimum, int maximum, boolean solid) {
        return solid ? Math.max(minimum, Math.min(maximum, value)) : channel(value);
    }
    private static int rgb(double r, double g, double b) {
        return ((int) Math.round(channel(r)) << 16) | ((int) Math.round(channel(g)) << 8) | (int) Math.round(channel(b));
    }
    private static Glyph[] load() {
        return load("synapse-glyphs");
    }
    private static Glyph[] load(String name) {
        String path = "/io/github/pho001/synaptik/extensions/studio/splash/" + name + ".bin";
        var resource = TerminalImageEncoder.class.getResourceAsStream(path);
        if (resource == null) throw new IllegalStateException("Missing terminal glyph atlas: " + path);
        try (var input = new DataInputStream(resource)) {
            if (input.readInt() != 0x4e544741 || input.readUnsignedShort() != WIDTH || input.readUnsignedShort() != HEIGHT)
                throw new IOException("Invalid terminal glyph atlas");
            int count = input.readUnsignedShort();
            var glyphs = new java.util.ArrayList<Glyph>();
            for (int i = 0; i < count; i++) {
                char character = input.readChar(); double sum = 0, squared = 0; long low = 0, high = 0;
                var coverage = new double[SAMPLES];
                for (int pixel = 0; pixel < SAMPLES; pixel++) {
                    double value = input.readUnsignedByte() / 255.0;
                    coverage[pixel] = value; sum += value; squared += value * value;
                    if (value >= .35) { if (pixel < 64) low |= 1L << pixel; else high |= 1L << (pixel - 64); }
                }
                double determinant = SAMPLES * squared - sum * sum;
                if (determinant > .001) glyphs.add(new Glyph(character, coverage, sum, squared, determinant, low, high));
            }
            return glyphs.toArray(Glyph[]::new);
        } catch (IOException failure) { throw new UncheckedIOException(failure); }
    }
}
