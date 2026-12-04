package io.github.pho001.synaptik.extensions.studio;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.Locale;

/** Pure, elapsed-time terminal art. No terminal, image toolkit or native runtime is opened. */
final class SplashAnimation {
    static final long LOOP_MILLIS = 9_600;
    static final int BACKGROUND = 0x090d10;
    private static final String RAMP = " .:-=+*#%@";
    private static final int[][] BRAILLE_BITS = {{1, 8}, {2, 16}, {4, 32}, {64, 128}};
    private static final int[][] DOT_THRESHOLDS = {{0, 4}, {6, 2}, {3, 7}, {5, 1}};
    private static final String QUADRANTS = " ▘▝▀▖▌▞▛▗▚▐▜▄▙▟█";
    // Coordinates in the 810 x 754 engraving; every detail shares its subcell pulse transform.
    private static final double[][] BRAIN_SCREWS = {{519, 95}, {596, 161}, {671, 421}};
    private static final double[][][] BRAIN_WIRES = {
            {{521, 109}, {525, 120}, {538, 126}, {551, 133}, {568, 145}, {587, 157},
                    {596, 175}, {605, 195}, {612, 218}, {615, 242}, {615, 263}, {611, 281},
                    {601, 290}, {582, 296}, {562, 305}},
            {{673, 437}, {679, 454}, {681, 477}, {680, 500}, {676, 522}, {668, 541},
                    {655, 553}, {638, 559}, {622, 566}, {610, 580}}
    };
    private static final double[][] BRAIN_PLATES = {{333, 629, 365, 649}, {450, 649, 483, 629}};
    // Vertical cross sections of the brain silhouette; the glass and its collar stay outside.
    private static final double[][] BRAIN_OUTLINE = {
            {.125, .035}, {.145, .075}, {.180, .112}, {.220, .139}, {.280, .163},
            {.350, .169}, {.405, .159}, {.445, .137}, {.465, .110}, {.480, .065}
    };
    enum Variant {
        BRAIN, G1, G1_DENSE, BRAIN_UNICODE, G1_UNICODE, G1_UNICODE_SHARP, BRAIN_UNICODE_CHIP,
        BRAIN_UNICODE_HARDWARE, SYNAPSE_ROTOR_UNICODE, SYNAPSE_MEMORY_UNICODE, SYNAPSE_BANK_UNICODE, G1_UNICODE_DETAIL,
        BRAIN_UNICODE_DETAIL, INDUCTION_ENGRAVING_UNICODE, INDUCTION_COPPER_UNICODE;
        boolean induction() { return this == INDUCTION_ENGRAVING_UNICODE || this == INDUCTION_COPPER_UNICODE; }
        boolean synapse() {
            return this == SYNAPSE_ROTOR_UNICODE || this == SYNAPSE_MEMORY_UNICODE || this == SYNAPSE_BANK_UNICODE;
        }
        long loopMillis() {
            if (induction()) return InductionBrainSplashAnimation.loopMillis(this, this == INDUCTION_COPPER_UNICODE ? 12_000 : 8_000);
            return synapse() ? SynapseSplashAnimation.LOOP_MILLIS : LOOP_MILLIS;
        }
        boolean unicode() {
            return this == BRAIN_UNICODE || this == G1_UNICODE || this == G1_UNICODE_SHARP
                    || this == BRAIN_UNICODE_CHIP || this == BRAIN_UNICODE_HARDWARE || this == G1_UNICODE_DETAIL
                    || this == BRAIN_UNICODE_DETAIL || induction() || synapse();
        }
        Variant base() {
            return switch (this) {
                case BRAIN_UNICODE, BRAIN_UNICODE_CHIP, BRAIN_UNICODE_HARDWARE, BRAIN_UNICODE_DETAIL -> BRAIN;
                case G1_UNICODE, G1_UNICODE_SHARP, G1_UNICODE_DETAIL -> G1;
                default -> this;
            };
        }
        static Variant parse(String value) {
            return switch (value.toLowerCase(Locale.ROOT)) {
                case "brain" -> BRAIN;
                case "g1" -> G1;
                case "g1-dense" -> G1_DENSE;
                case "brain-unicode" -> BRAIN_UNICODE;
                case "brain-unicode-detail" -> BRAIN_UNICODE_DETAIL;
                case "induction-engraving-unicode" -> INDUCTION_ENGRAVING_UNICODE;
                case "induction-copper-unicode" -> INDUCTION_COPPER_UNICODE;
                case "g1-unicode" -> G1_UNICODE;
                case "g1-unicode-sharp" -> G1_UNICODE_SHARP;
                case "g1-unicode-detail" -> G1_UNICODE_DETAIL;
                case "brain-unicode-chip" -> BRAIN_UNICODE_CHIP;
                case "brain-unicode-hardware" -> BRAIN_UNICODE_HARDWARE;
                case "synapse-rotor-unicode" -> SYNAPSE_ROTOR_UNICODE;
                case "synapse-memory-unicode" -> SYNAPSE_MEMORY_UNICODE;
                case "synapse-bank-unicode" -> SYNAPSE_BANK_UNICODE;
                default -> throw new IllegalArgumentException("Splash variant must be brain or g1; also available: g1-dense, brain-unicode, brain-unicode-detail, induction-engraving-unicode, induction-copper-unicode, g1-unicode, g1-unicode-sharp, g1-unicode-detail, brain-unicode-chip, brain-unicode-hardware, synapse-rotor-unicode, synapse-memory-unicode, synapse-bank-unicode");
            };
        }
    }

    /** Immutable cell frame; color is RGB and every glyph occupies one terminal column. */
    static final class Frame {
        private final char[][] glyphs;
        private final int[][] colors;
        private final int[][] backgrounds;

        static Frame forTerminal(int columns, int rows) {
            // Leave the last column clear for terminal autowrap and the last row for shortcuts.
            return new Frame(Math.max(1, columns) - 1, Math.max(1, rows) - 1);
        }

        Frame(int width, int height) {
            glyphs = new char[height][width];
            colors = new int[height][width];
            backgrounds = new int[height][width];
            for (char[] row : glyphs) java.util.Arrays.fill(row, ' ');
            for (int[] row : backgrounds) java.util.Arrays.fill(row, BACKGROUND);
        }
        int width() { return glyphs.length == 0 ? 0 : glyphs[0].length; }
        int height() { return glyphs.length; }
        char glyph(int x, int y) { return glyphs[y][x]; }
        int color(int x, int y) { return colors[y][x]; }
        int background(int x, int y) { return backgrounds[y][x]; }
        String line(int y) { return new String(glyphs[y]); }
        private void put(int x, int y, char glyph, int color) {
            if (y >= 0 && y < height() && x >= 0 && x < width()) {
                glyphs[y][x] = glyph; colors[y][x] = color;
            }
        }
        void text(int x, int y, String text, int color) {
            for (int i = 0; i < text.length(); i++) put(x + i, y, text.charAt(i), color);
        }
        void cell(int x, int y, char glyph, int foreground, int background) {
            if (y < 0 || y >= height() || x < 0 || x >= width()) return;
            put(x, y, glyph, foreground);
            backgrounds[y][x] = background;
        }
    }

    private record Picture(int width, int height, long[][] sums) {
        int sample(double u, double v, double du, double dv) {
            if (u < 0 || u >= 1 || v < 0 || v >= 1) return 0;
            // Area averaging preserves the folds instead of aliasing the engraving into noise.
            int x0 = Math.max(0, (int) ((u - du / 2) * width));
            int y0 = Math.max(0, (int) ((v - dv / 2) * height));
            int x1 = Math.min(width, Math.max(x0 + 1, (int) Math.ceil((u + du / 2) * width)));
            int y1 = Math.min(height, Math.max(y0 + 1, (int) Math.ceil((v + dv / 2) * height)));
            int result = 0;
            for (int c = 0; c < 3; c++) {
                long sum = sums[c][y1 * (width + 1) + x1] - sums[c][y0 * (width + 1) + x1]
                        - sums[c][y1 * (width + 1) + x0] + sums[c][y0 * (width + 1) + x0];
                result = (result << 8) | (int) (sum / ((x1 - x0) * (y1 - y0)));
            }
            return result;
        }
    }

    private static final class Pictures {
        static final Picture BRAIN = load("brain");
        static final Picture G1 = load("g1");
    }

    private SplashAnimation() {}

    static Frame render(Variant variant, long elapsedMillis, int columns, int rows) {
        if (variant.induction()) return InductionBrainSplashAnimation.render(variant, elapsedMillis, columns, rows);
        if (variant.synapse()) return SynapseSplashAnimation.render(variant, elapsedMillis, columns, rows);
        if (variant == Variant.G1_UNICODE_DETAIL) return SteampunkSplashAnimation.render(elapsedMillis, columns, rows);
        if (variant == Variant.BRAIN_UNICODE_DETAIL) return EngravedBrainSplashAnimation.render(elapsedMillis, columns, rows);
        boolean unicode = variant.unicode();
        boolean sharp = variant == Variant.G1_UNICODE_SHARP;
        boolean chip = variant == Variant.BRAIN_UNICODE_CHIP;
        boolean hardware = variant == Variant.BRAIN_UNICODE_HARDWARE;
        variant = variant.base();
        var frame = Frame.forTerminal(columns, rows);
        int width = frame.width(), height = frame.height();
        if (width < 16 || height < 8) {
            frame.text(Math.max(0, (width - 8) / 2), height / 2, "NEUROTIK", 0x73d9cd);
            return frame;
        }
        double seconds = Math.floorMod(elapsedMillis, LOOP_MILLIS) / 1_000.0;
        double beat = brainBeat(seconds);
        double lamp = variant != Variant.BRAIN ? lampGlow(seconds) : beat;
        Picture picture = variant == Variant.BRAIN ? Pictures.BRAIN : Pictures.G1;
        double ratio = variant == Variant.BRAIN ? 810.0 / 754 : 1.5;
        int artHeight = Math.min(height - (variant == Variant.BRAIN ? 6 : 3),
                (int) ((width - 2) / (2 * ratio)));
        int artWidth = Math.max(1, (int) Math.round(artHeight * 2 * ratio));
        int left = (width - artWidth) / 2;
        int top = Math.max(0, (height - artHeight - (variant == Variant.BRAIN ? 5 : 2)) / 2);
        if (unicode) unicodeArt(frame, variant, left, top, artWidth, artHeight, beat, sharp, hardware, seconds);
        else for (int y = 0; y < artHeight; y++) for (int x = 0; x < artWidth; x++) {
            double u = (x + .5) / artWidth, v = (y + .5) / artHeight;
            double brain = variant == Variant.BRAIN ? 1 : brainWeight(u, v);
            int rgb = pulsedSample(picture, variant == Variant.BRAIN, u, v,
                    1.0 / artWidth, 1.0 / artHeight, beat, seconds);
            int r = (rgb >> 16) & 255, g = (rgb >> 8) & 255, b = rgb & 255;
            boolean teal = variant != Variant.BRAIN && u > .80 && v < .43
                    && g > r * 1.18 && b > r * 1.1 && g > 45;
            boolean copperBrain = variant != Variant.BRAIN && brain > 0 && r > g * 1.18 && r > b * 1.45 && r > 55;
            double luminance = (.25 * r + .6 * g + .15 * b) / 255;
            // Keep the original sculpted volume; dense midtones carry the copper folds.
            double gain = variant == Variant.BRAIN ? 2.15 : copperBrain ? 2.05 : 1.45;
            double light = Math.max(0, (luminance - (copperBrain ? .09 : .065)) * gain);
            if (!teal) light *= 1 + brain * (-.08 + .22 * beat);
            char glyph = density(light);
            int color = ink(variant, r, g, b, light, teal);
            if (copperBrain) color = mix(0xbc723c, 0xffcf86, Math.min(1, light));
            frame.put(left + x, top + y, glyph, color);
        }
        int coreX = left + artWidth / 2;
        if (variant != Variant.BRAIN) {
            lamp(frame, coreX, top + (int) (artHeight * .356), artWidth, artHeight, lamp, unicode);
        }
        if (variant != Variant.BRAIN) machinery(frame, left, top, artWidth, artHeight, seconds, beat,
                variant == Variant.G1_DENSE || unicode, unicode);
        else {
            if (chip) unicodeChip(frame, coreX, top + (int) (artHeight * .497), artWidth, artHeight, beat);
            int titleRow = top + artHeight + 1;
            String title = "N E U R O T I K";
            frame.text((width - title.length()) / 2, titleRow, title, 0xd5dedb);
            String ornament = unicode ? "───── · ◈ · ─────" : "---[ + ]---[ + ]---";
            frame.text((width - ornament.length()) / 2, titleRow + 1, ornament, 0x4d7773);
        }
        return frame;
    }

    private static char density(double light) {
        if (light < .055) return ' ';
        return RAMP.charAt(Math.min(RAMP.length() - 1,
                (int) Math.round(Math.pow(Math.min(1, light), .78) * (RAMP.length() - 1))));
    }

    /** A compact engraved package, metallic pins and a turquoise die distinguish the chip from folds. */
    private static void unicodeChip(Frame frame, int x, int y, int artWidth, int artHeight, double beat) {
        int border = mix(0x65b0a6, 0xc5ffe9, .15 + .85 * beat);
        int pins = mix(0x8baba5, 0xd6efe3, .20 + .80 * beat);
        int die = mix(0x0a675f, 0x1ab9a4, .10 + .90 * beat);
        int traces = mix(0x76d2c6, 0xe4fff1, .10 + .90 * beat);
        if (artWidth < 24 || artHeight < 10) {
            frame.put(x, y, '▣', traces);
            return;
        }
        boolean detailed = artWidth >= 60 && artHeight >= 26;
        int half = detailed ? 4 : 2;
        int halfHeight = detailed ? 2 : 1;
        for (int dy = -halfHeight; dy <= halfHeight; dy++) for (int dx = -half; dx <= half; dx++) {
            int px = x + dx, py = y + dy;
            if (px < 0 || px >= frame.width() || py < 0 || py >= frame.height()) continue;
            frame.backgrounds[py][px] = 0x0b2325;
            frame.put(px, py, ' ', border);
        }
        frame.text(x - half, y - halfHeight, detailed ? "┌───────┐" : "┌───┐", border);
        frame.text(x - half, y + halfHeight, detailed ? "└───────┘" : "└───┘", border);
        frame.text(x - (detailed ? 2 : 1), y - halfHeight - 1, detailed ? "│ │ │" : "│ │", pins);
        frame.text(x - (detailed ? 2 : 1), y + halfHeight + 1, detailed ? "│ │ │" : "│ │", pins);
        for (int dy = detailed ? -1 : 0; dy <= (detailed ? 1 : 0); dy++)
            frame.text(x - half - (detailed ? 2 : 1), y + dy, detailed ? "══│       │══" : "─│   │─", pins);
        int coreHalf = detailed ? 2 : 1;
        int coreHeight = detailed ? 1 : 0;
        for (int dy = -coreHeight; dy <= coreHeight; dy++) for (int dx = -coreHalf; dx <= coreHalf; dx++) {
            int px = x + dx, py = y + dy;
            if (px >= 0 && px < frame.width() && py >= 0 && py < frame.height())
                frame.backgrounds[py][px] = die;
        }
        if (detailed) {
            frame.text(x - 2, y - 1, "╔═══╗", traces);
            frame.text(x - 2, y, "║▦▦▦║", traces);
            frame.text(x - 2, y + 1, "╚═══╝", traces);
        } else frame.text(x - 1, y, "▦▦▦", traces);
    }

    /** Braille resolves eight engraving samples per cell; half blocks retain G1's painted volume. */
    private static void unicodeArt(Frame frame, Variant variant, int left, int top, int width, int height,
                                   double beat, boolean sharp, boolean hardware, double seconds) {
        boolean standalone = variant == Variant.BRAIN;
        Picture picture = standalone ? Pictures.BRAIN : Pictures.G1;
        for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) {
            int px = left + x, py = top + y;
            if (standalone) {
                int mask = 0;
                double total = 0;
                int metal = 0;
                for (int sy = 0; sy < 4; sy++) for (int sx = 0; sx < 2; sx++) {
                    double u = (x + (sx + .5) / 2) / width;
                    double v = (y + (sy + .5) / 4) / height;
                    int rgb = pulsedSample(picture, true, u, v, .5 / width, .25 / height, beat, seconds);
                    double light = Math.max(0, (luminance(rgb) - .045) * 1.8) * (.94 + .20 * beat);
                    if (hardware) {
                        double scale = 1 + .027 * beat;
                        double relief = hardwareRelief((.5 + (u - .5) / scale) * 810,
                                (.5 + (v - .5) / scale) * 754);
                        if (relief >= 0) {
                            light = relief * (.94 + .20 * beat);
                            metal++;
                        }
                    }
                    total += light;
                    if (light > .16 + .055 * DOT_THRESHOLDS[sy][sx]) mask |= BRAILLE_BITS[sy][sx];
                }
                double light = total / 8;
                frame.put(px, py, mask == 0 ? ' ' : (char) (0x2800 + mask),
                        mix(0x738c88, 0xf3f6e5, .15 + .70 * light + .25 * beat + .30 * metal / 8));
                if (mask != 0) frame.backgrounds[py][px] = mix(BACKGROUND, 0x6f8177,
                        Math.min(metal > 0 ? .06 : .16, light * .12));
            } else if (sharp) {
                quadrantCell(frame, picture, px, py, x, y, width, height, beat, seconds);
            } else {
                double u = (x + .5) / width;
                int upper = pulsedSample(picture, false, u, (y + .25) / height, 1.0 / width, .5 / height, beat, seconds);
                int lower = pulsedSample(picture, false, u, (y + .75) / height, 1.0 / width, .5 / height, beat, seconds);
                int upperColor = copperColor(upper, u, (y + .25) / height, beat, false);
                int lowerColor = copperColor(lower, u, (y + .75) / height, beat, false);
                frame.put(px, py, upperColor == BACKGROUND && lowerColor == BACKGROUND ? ' ' : '▀', upperColor);
                frame.backgrounds[py][px] = lowerColor;
            }
        }
    }

    /** Negative space forms slots and rivet holes on the same 2 x 4 dot lattice as the tissue. */
    private static double hardwareRelief(double x, double y) {
        boolean upper = x > 490 && x < 632 && y > 65 && y < 320;
        boolean middle = x > 595 && x < 705 && y > 390 && y < 595;
        boolean lower = x > 307 && x < 509 && y > 603 && y < 675;
        if (!upper && !middle && !lower) return -1;
        for (double[] screw : BRAIN_SCREWS) {
            double dx = x - screw[0], dy = y - screw[1], radius = Math.hypot(dx, dy);
            if (radius > 22) continue;
            if (radius > 18) return 0;
            if (radius > 14) return 1;
            return Math.abs(dx - dy) < 4 || Math.abs(dx + dy) < 4 ? 0 : .72;
        }
        for (double[] plate : BRAIN_PLATES) {
            double distance = segmentDistance(x, y, plate[0], plate[1], plate[2], plate[3]);
            if (distance > 21) continue;
            if (distance > 17) return 0;
            if (distance > 14) return 1;
            double rivet = Math.min(Math.hypot(x - plate[0], y - plate[1]),
                    Math.hypot(x - plate[2], y - plate[3]));
            return rivet < 6.5 ? 0 : rivet < 9 ? 1 : .62;
        }
        double cable = Double.POSITIVE_INFINITY;
        for (double[][] wire : BRAIN_WIRES) for (int i = 1; i < wire.length; i++) {
            double[] a = wire[i - 1], b = wire[i];
            cable = Math.min(cable, segmentDistance(x, y, a[0], a[1], b[0], b[1]));
        }
        return cable < 3.5 ? 1 : cable < 7.5 ? 0 : -1;
    }

    private static double segmentDistance(double x, double y, double ax, double ay, double bx, double by) {
        double dx = bx - ax, dy = by - ay;
        double t = Math.max(0, Math.min(1, ((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy)));
        return Math.hypot(x - ax - t * dx, y - ay - t * dy);
    }

    /** Four independently sampled quadrants double horizontal detail at the same terminal size. */
    private static void quadrantCell(Frame frame, Picture picture, int px, int py, int x, int y,
                                     int width, int height, double beat, double seconds) {
        int[] samples = new int[4];
        for (int i = 0; i < 4; i++) {
            double u = (x + ((i & 1) + .5) / 2) / width;
            double v = (y + ((i >> 1) + .5) / 2) / height;
            int detail = pulsedSample(picture, false, u, v, .5 / width, .5 / height, beat, seconds);
            int local = pulsedSample(picture, false, u, v, 1.5 / width, 1.5 / height, beat, seconds);
            int crisp = 0;
            for (int shift : new int[]{16, 8, 0}) {
                int value = (detail >> shift) & 255, average = (local >> shift) & 255;
                crisp |= Math.max(0, Math.min(255, (int) Math.round(value + .85 * (value - average)))) << shift;
            }
            samples[i] = copperColor(crisp, u, v, beat, true);
        }
        quadrantCell(frame, px, py, samples);
    }

    /** Shared two-color encoding for four independently animated subcell samples. */
    static void quadrantCell(Frame frame, int px, int py, int[] samples) {
        int foreground = samples[0], background = samples[0];
        double separation = -1;
        for (int a = 0; a < 4; a++) for (int b = a + 1; b < 4; b++) {
            double distance = colorDistance(samples[a], samples[b]);
            if (distance > separation) {
                foreground = samples[a]; background = samples[b]; separation = distance;
            }
        }
        // A terminal cell has two colors; cluster the four samples without softening their boundary.
        int mask = 0;
        for (int pass = 0; pass < 3; pass++) {
            mask = 0;
            int[] sums = new int[6];
            int count = 0;
            for (int i = 0; i < 4; i++) {
                boolean front = colorDistance(samples[i], foreground) <= colorDistance(samples[i], background);
                if (front) { mask |= 1 << i; count++; }
                int offset = front ? 0 : 3;
                sums[offset] += (samples[i] >> 16) & 255;
                sums[offset + 1] += (samples[i] >> 8) & 255;
                sums[offset + 2] += samples[i] & 255;
            }
            if (count > 0) foreground = meanColor(sums, 0, count);
            if (count < 4) background = meanColor(sums, 3, 4 - count);
        }
        frame.backgrounds[py][px] = background;
        frame.put(px, py, foreground == BACKGROUND && background == BACKGROUND ? ' ' : QUADRANTS.charAt(mask), foreground);
    }

    private static double colorDistance(int a, int b) {
        int r = ((a >> 16) & 255) - ((b >> 16) & 255);
        int g = ((a >> 8) & 255) - ((b >> 8) & 255);
        int blue = (a & 255) - (b & 255);
        return 3 * r * r + 5 * g * g + 2 * blue * blue;
    }

    private static int meanColor(int[] sums, int offset, int count) {
        if (sums[offset] == ((BACKGROUND >> 16) & 255) * count
                && sums[offset + 1] == ((BACKGROUND >> 8) & 255) * count
                && sums[offset + 2] == (BACKGROUND & 255) * count) return BACKGROUND;
        int color = 0;
        for (int c = 0; c < 3; c++)
            color |= Math.min(255, (int) Math.round(sums[offset + c] / (count * 17.0)) * 17) << (16 - c * 8);
        return color;
    }

    static int quadrantMask(char glyph) { return QUADRANTS.indexOf(glyph); }

    /** Feather the tissue contour, anchor the central metal spine and keep the lamp housing rigid. */
    static double brainWeight(double u, double v) {
        if (v <= BRAIN_OUTLINE[0][0] || v >= BRAIN_OUTLINE[BRAIN_OUTLINE.length - 1][0]) return 0;
        double halfWidth = 0;
        for (int i = 1; i < BRAIN_OUTLINE.length; i++) if (v <= BRAIN_OUTLINE[i][0]) {
            double[] a = BRAIN_OUTLINE[i - 1], b = BRAIN_OUTLINE[i];
            halfWidth = a[1] + (b[1] - a[1]) * (v - a[0]) / (b[0] - a[0]);
            break;
        }
        double side = Math.abs(u - .5);
        double contour = smooth((halfWidth - side) / .009)
                * smooth((v - .125) / .012) * smooth((.480 - v) / .015);
        double spine = smooth((side - .010) / .009);
        double housing = Math.hypot((u - .5) / .061, (v - .356) / .080);
        return contour * spine * smooth((housing - 1) / .18);
    }

    private static double smooth(double t) {
        t = Math.max(0, Math.min(1, t));
        return t * t * (3 - 2 * t);
    }

    private static int pulsedSample(Picture picture, boolean standalone, double u, double v,
                                    double du, double dv, double beat, double seconds) {
        double tissue = standalone ? 1 : brainWeight(u, v);
        if (tissue > 0) {
            double scale = 1 + .027 * beat * tissue;
            u = .5 + (u - .5) / scale;
            double center = standalone ? .5 : .325;
            v = center + (v - center) / scale;
        }
        boolean dial = Math.abs(u - .7685) * 1.5 <= .054 + du * .75
                && Math.abs(v - .189) <= .054 + dv * .5;
        boolean lens = Math.abs(u - .5) <= .024 + du * .5 && Math.abs(v - .356) <= .033 + dv * .5;
        if (standalone || !dial && !lens) return picture.sample(u, v, du, dv);
        // Rebuild the glass and dial before filtering, including both ends of the old painted needle.
        // Subcell coverage preserves the lens edge and a single continuous rotating needle.
        int[] sums = new int[3];
        for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) {
            double su = u + ((x + .5) / 4 - .5) * du;
            double sv = v + ((y + .5) / 4 - .5) * dv;
            int rgb = lens ? amberLens(su, sv, seconds) : pressureDial(su, sv, seconds);
            if (rgb < 0) rgb = picture.sample(su, sv, du / 4, dv / 4);
            for (int c = 0; c < 3; c++) sums[c] += (rgb >> (16 - c * 8)) & 255;
        }
        return ((sums[0] / 16) << 16) | ((sums[1] / 16) << 8) | (sums[2] / 16);
    }

    /** A whole amber glass surface, without a pupil or a permanent white highlight. */
    static int amberLens(double u, double v, double seconds) {
        double x = (u - .5) / .024, y = (v - .356) / .033;
        double radius = Math.hypot(x, y);
        if (radius > 1) return -1;
        int unlit = mix(0x2d1d11, 0x70411b, .65 - .35 * radius - .10 * y);
        int lit = mix(0xad681b, 0xffdb6b, .45 + .55 * Math.sqrt(1 - radius * radius));
        return mix(unlit, lit, lampGlow(seconds));
    }

    /** The brass rim is original art; its paper face, scale and single needle are procedural. */
    static int pressureDial(double u, double v, double seconds) {
        double x = (u - .7685) * 1.5, y = v - .189;
        double radius = Math.hypot(x, y);
        if (radius > .054) return -1;
        double angle = -1.4 + .8 * Math.sin(seconds * Math.PI / 2.4);
        double along = x * Math.cos(angle) + y * Math.sin(angle);
        double across = Math.abs(x * Math.sin(angle) - y * Math.cos(angle));
        if (radius < .007) return radius < .003 ? 0xc9a45e : 0x393c2e;
        if (along > 0 && along < .044 && across < .0045 - .025 * along) return 0x252b27;
        double bearing = Math.atan2(y, x);
        if (bearing > Math.PI / 4) bearing -= 2 * Math.PI;
        double tick = (bearing + Math.PI * 1.25) / (Math.PI / 20);
        int index = (int) Math.round(tick);
        boolean major = index % 5 == 0;
        if (index >= 0 && index <= 30 && radius > (major ? .046 : .050)
                && Math.abs(tick - index) * radius < (major ? .010 : .005)) return 0x534329;
        if (bearing > -1 && radius > .045 && radius < .048) return 0xa14d2b;
        return mix(0x87613a, 0xe7ce93, .96 - .32 * radius / .054 - .15 * y / .054);
    }

    private static double luminance(int rgb) {
        return (.25 * ((rgb >> 16) & 255) + .6 * ((rgb >> 8) & 255) + .15 * (rgb & 255)) / 255;
    }

    private static int copperColor(int rgb, double u, double v, double beat, boolean softHighlights) {
        double light = luminance(rgb);
        if (light < .055) return BACKGROUND;
        int r = (rgb >> 16) & 255, g = (rgb >> 8) & 255, b = rgb & 255;
        if (u > .80 && v < .43 && g > r * 1.18 && b > r * 1.1 && g > 45)
            return mix(0x102858, 0x70bfff, Math.min(1, light * 1.5));
        double gain = 1.18 + .18 * beat * brainWeight(u, v);
        int color = 0;
        for (int shift : new int[]{16, 8, 0}) {
            double value = ((rgb >> shift) & 255) * gain;
            if (softHighlights && value > 220) value = 220 + .38 * (value - 220);
            color |= Math.min(255, (int) Math.round(value / 17) * 17) << shift;
        }
        return color;
    }

    private static char unicodeDensity(double light) {
        if (light < .045) return ' ';
        return " ░▒▓█".charAt(Math.min(4, (int) Math.ceil(Math.pow(Math.min(1, light), .8) * 4)));
    }

    /** Longer unequal flashes leave time to see the mist, independently of the brain rhythm. */
    static double lampGlow(double seconds) {
        double phase = seconds % 2.4;
        return Math.max(flash(phase, .16, .88), flash(phase, 1.36, 1.92));
    }

    static double brainBeat(double seconds) {
        double burst = seconds % 3.2;
        return .85 * Math.exp(-Math.pow((burst - .48) / .14, 2))
                + .93 * Math.exp(-Math.pow((burst - 1.12) / .14, 2))
                + Math.exp(-Math.pow((burst - 1.76) / .16, 2));
    }

    private static double flash(double phase, double start, double end) {
        return Math.max(0, Math.min(1, Math.min((phase - start) / .12, (end - phase) / .20)));
    }

    private static void lamp(Frame frame, int x, int y, int artWidth, int artHeight, double glow, boolean unicode) {
        if (glow > .05) {
            int radiusX = Math.max(2, Math.min(10, (int) Math.round(artWidth * .065)));
            int radiusY = Math.max(1, Math.min(5, (int) Math.round(artHeight * .095)));
            for (int dy = -radiusY; dy <= radiusY; dy++) for (int dx = -radiusX; dx <= radiusX; dx++) {
                double distance = Math.pow(dx / (radiusX * .55), 2)
                        + Math.pow(dy / Math.max(.7, radiusY * .55), 2);
                double haze = glow * Math.exp(-.75 * distance);
                if (haze < .015) continue;
                int px = x + dx, py = y + dy;
                if (px < 0 || px >= frame.width() || py < 0 || py >= frame.height()) continue;
                // A local amber haze tints the existing folds instead of erasing them with white cells.
                frame.backgrounds[py][px] = mix(frame.background(px, py), 0xe6ac42, .52 * Math.pow(haze, .85));
                int color = mix(frame.color(px, py), 0xffd66b, .46 * haze);
                char glyph = !unicode && haze > .35 ? density(haze) : frame.glyph(px, py);
                frame.put(px, py, glyph, color);
            }
        }
    }

    private static int ink(Variant variant, int r, int g, int b, double light, boolean teal) {
        if (teal) return mix(0x2255bc, 0x99cfff, .55);
        if (variant == Variant.BRAIN) return mix(0x84918e, 0xf1f2de, Math.min(1, light));
        if (r > g * 1.2) return mix(0xae602e, 0xffcd7d, Math.min(1, light));
        if (r > b * 1.3) return mix(0xac8750, 0xffe1a0, Math.min(1, light));
        return mix(0x687d79, 0xebe5cb, Math.min(1, light));
    }

    private static int mix(int a, int b, double t) {
        t = Math.max(0, Math.min(1, t));
        int rgb = 0;
        for (int shift : new int[]{16, 8, 0}) {
            // Sixteen levels avoid an unbounded number of terminal style combinations.
            double value = ((a >> shift) & 255) * (1 - t) + ((b >> shift) & 255) * t;
            rgb |= (Math.min(255, (int) Math.round(value / 17) * 17)) << shift;
        }
        return rgb;
    }

    private static void machinery(Frame frame, int left, int top, int width, int height, double t, double beat,
                                  boolean dense, boolean unicode) {
        // Overlapping puffs form a continuous, widening column above the left insulator.
        for (int y = -2; y < height * .118; y++) for (int x = (int) (width * .09); x < width * .20; x++) {
            double u = (x + .5) / width, v = (y + .5) / height, vapor = 0;
            for (int i = 0; i < 9; i++) {
                double age = (t / 3.2 + i / 9.0) % 1;
                double cx = .147 + .012 * Math.sin(age * 8 + t * Math.PI / 1.6) * age;
                double cy = .113 - age * .16;
                double spread = dense ? .010 + .024 * age : .007 + .013 * age;
                vapor += Math.exp(-Math.pow((u - cx) / spread, 2) - Math.pow((v - cy) / .022, 2)) * (1 - .6 * age);
            }
            int px = left + x, py = top + y;
            if (dense && vapor > .045 && px >= 0 && px < frame.width() && py >= 0 && py < frame.height())
                frame.backgrounds[py][px] = mix(BACKGROUND, 0x9faab0, Math.min(.8, 1 - Math.exp(-vapor * .9)));
            if (vapor > .12) frame.put(px, py, unicode ? unicodeDensity(Math.min(.55, vapor * .55)) : density(vapor * .8),
                    dense ? mix(0x828b8f, 0xf0f0e2, Math.min(1, vapor))
                            : mix(0x59636b, 0xe5e6d9, Math.min(1, vapor)));
        }
        for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) {
            double u = (x + .5) / width, v = (y + .5) / height;
            // The right-hand liquid column gets a moving meniscus and rising bubbles.
            if (u > .831 && u < .857 && v > .205 && v < .39) {
                double level = .285 + .038 * Math.sin(t * Math.PI / 4.8);
                double depth = v - level;
                if (unicode) {
                    double fill = Math.max(0, Math.min(1, depth * height + .5));
                    char ch = fill == 0 ? ' ' : fill < 1 ? " ▁▂▃▄▅▆▇█".charAt((int) Math.ceil(fill * 8)) : '▓';
                    if (depth > 1.0 / height && Math.floorMod((int) (y + t * 1.3), 9) == 0
                            && x == (int) (width * .844)) ch = '◦';
                    double across = (u - .831) / .026;
                    frame.backgrounds[top + y][left + x] = fill < 1 ? 0x07141f
                            : mix(0x102858, 0x347edd, .30 + .45 * Math.sin(across * Math.PI)
                                    + .08 * Math.sin(v * 30 - t * Math.PI / 1.6));
                    frame.put(left + x, top + y, ch, mix(0x3168c7, 0xa3dbff, fill < 1 || ch == '◦' ? .9 : .45));
                    continue;
                }
                char ch = Math.abs(depth) < .5 / height ? '~' : depth < 0 ? ' '
                        : ((x + (int) (y - t * .8)) & 1) == 0 ? '#' : '%';
                if (depth > 1.0 / height && Math.floorMod((int) (y + t * 1.3), 9) == 0
                        && x == (int) (width * .844)) ch = 'o';
                frame.put(left + x, top + y, ch, mix(0x2455cf, 0x91c9ff, ch == '~' ? .95 : .30 + (u - .831) * 17));
                if (dense && depth > -.5 / height) {
                    double across = (u - .831) / .026;
                    double shine = .30 + .45 * Math.sin(across * Math.PI)
                            + .08 * Math.sin(v * 30 - t * Math.PI / 1.6);
                    int body = mix(0x102858, 0x347edd, shine);
                    if (ch == '~') body = mix(body, 0x8acfff, .45);
                    frame.backgrounds[top + y][left + x] = mix(BACKGROUND, body,
                            Math.min(1, Math.max(0, .5 + depth * height)));
                }
            }
        }
    }

    private static Picture load(String name) {
        String path = "/io/github/pho001/synaptik/extensions/studio/splash/" + name + ".rgb";
        var resource = SplashAnimation.class.getResourceAsStream(path);
        if (resource == null) throw new IllegalStateException("Missing splash art: " + path);
        try (var input = new DataInputStream(resource)) {
            int width = input.readUnsignedShort(), height = input.readUnsignedShort();
            int length = Math.multiplyExact(Math.multiplyExact(width, height), 3);
            byte[] pixels = input.readNBytes(length);
            if (pixels.length != length) throw new IOException("Truncated splash art: " + path);
            if (name.equals("g1")) removeGlassGlare(pixels, width, height);
            if (name.equals("brain")) removeBrainChip(pixels, width, height);
            long[][] sums = new long[3][(width + 1) * (height + 1)];
            for (int c = 0; c < 3; c++) for (int y = 1; y <= height; y++) for (int x = 1; x <= width; x++) {
                int i = y * (width + 1) + x;
                sums[c][i] = (pixels[((y - 1) * width + x - 1) * 3 + c] & 255)
                        + sums[c][i - 1] + sums[c][i - width - 1] - sums[c][i - width - 2];
            }
            return new Picture(width, height, sums);
        } catch (IOException failure) { throw new UncheckedIOException(failure); }
    }

    /** Continue the central fissure over the painted chip using nearby engraved folds. */
    private static void removeBrainChip(byte[] pixels, int width, int height) {
        byte[] original = pixels.clone();
        int offset = (int) Math.round(height * .12);
        for (int y = 0; y < height - offset; y++) for (int x = 0; x < width; x++) {
            double u = (x + .5) / width, v = (y + .5) / height;
            double distance = Math.hypot((u - .5) / .058, (v - .497) / .062);
            if (distance >= 1) continue;
            double blend = Math.min(1, (1 - distance) / .22);
            int target = (y * width + x) * 3, source = ((y + offset) * width + x) * 3;
            for (int c = 0; c < 3; c++) pixels[target + c] = (byte) Math.round(
                    (original[target + c] & 255) * (1 - blend) + (original[source + c] & 255) * blend);
        }
    }

    /** Suppress the two painted white reflections inside the glass, retaining the metal rim. */
    private static void removeGlassGlare(byte[] pixels, int width, int height) {
        for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) {
            double u = (x + .5) / width, v = (y + .5) / height;
            boolean left = u > .342 && u < .451 && Math.abs(v - (.102 + 11 * Math.pow(u - .425, 2))) < .022;
            boolean right = u > .570 && u < .610 && Math.abs(v - (.103 + .7 * (u - .580))) < .016;
            if (!left && !right) continue;
            int i = (y * width + x) * 3;
            int r = pixels[i] & 255, g = pixels[i + 1] & 255, b = pixels[i + 2] & 255;
            int min = Math.min(r, Math.min(g, b)), max = Math.max(r, Math.max(g, b));
            if (max < 80 || min < max * .55) continue;
            pixels[i] = (byte) Math.round(r * .08 + 27 * .92);
            pixels[i + 1] = (byte) Math.round(g * .08 + 31 * .92);
            pixels[i + 2] = (byte) Math.round(b * .08 + 26 * .92);
        }
    }
}
