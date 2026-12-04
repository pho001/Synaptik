package io.github.pho001.synaptik.extensions.studio;

/** Native G1 artwork fitted to continuous measured block shapes without paint-grain stippling. */
final class SteampunkSplashAnimation {
    private static final double WIDTH = 1536, HEIGHT = 1024;
    private static final ThreadLocal<TerminalImageEncoder.Cache> ENCODER = new ThreadLocal<>();
    private static final class Art {
        static final TerminalArtImage G1 = TerminalArtImage.load("g1-detail");
    }
    private record FixedRaster(int width, int height, int[] colors) {}
    private static volatile FixedRaster fixedRaster;

    private SteampunkSplashAnimation() {}

    static SplashAnimation.Frame render(long millis, int columns, int rows) {
        var frame = SplashAnimation.Frame.forTerminal(columns, rows);
        int width = frame.width(), height = frame.height();
        if (width < 16 || height < 8) {
            frame.text(Math.max(0, (width - 8) / 2), height / 2, "NEUROTIK", 0xe0b56c); return frame;
        }
        int artHeight = Math.min(height - 3, (width - 2) / 3), artWidth = artHeight * 3;
        int left = (width - artWidth) / 2, top = Math.max(0, (height - artHeight - 2) / 2);
        int pixelWidth = artWidth * TerminalImageEncoder.WIDTH, pixelHeight = artHeight * TerminalImageEncoder.HEIGHT;
        int[] original = stationaryRaster(pixelWidth, pixelHeight), samples = new int[TerminalImageEncoder.SAMPLES];
        double seconds = Math.floorMod(millis, SplashAnimation.LOOP_MILLIS) / 1000.0;
        double beat = SplashAnimation.brainBeat(seconds), lamp = SplashAnimation.lampGlow(seconds);
        var scratch = new TerminalImageEncoder.Scratch(); var encoder = ENCODER.get();
        if (encoder == null || encoder.width != artWidth || encoder.height != artHeight) {
            encoder = new TerminalImageEncoder.Cache(SplashAnimation.Variant.G1_UNICODE_DETAIL, artWidth, artHeight);
            ENCODER.set(encoder);
        }
        for (int y = 0; y < artHeight; y++) for (int x = 0; x < artWidth; x++) {
            for (int sy = 0; sy < TerminalImageEncoder.HEIGHT; sy++) for (int sx = 0; sx < TerminalImageEncoder.WIDTH; sx++) {
                int px = x * TerminalImageEncoder.WIDTH + sx, py = y * TerminalImageEncoder.HEIGHT + sy;
                int color = sample(original[py * pixelWidth + px], (px + .5) / pixelWidth, (py + .5) / pixelHeight,
                        1.0 / pixelWidth, 1.0 / pixelHeight, seconds, beat, lamp);
                int r = (color >> 16) & 255, g = (color >> 8) & 255, b = color & 255;
                int minimum = Math.min(r, Math.min(g, b)), maximum = Math.max(r, Math.max(g, b));
                samples[sy * TerminalImageEncoder.WIDTH + sx] = maximum < 24 && maximum - minimum < 6
                        ? SplashAnimation.BACKGROUND : color;
            }
            encoder.cell(frame, left + x, top + y, y * artWidth + x, samples, scratch);
        }
        if (artHeight >= 34) {
            // One round terminal mark stays legible where several painted glints fit as a hanging strip.
            int gripX = left + (int) Math.floor(.8958 * artWidth), gripY = top + (int) Math.floor(.4365 * artHeight);
            frame.cell(gripX, gripY, '●', 0xd6a75d, SplashAnimation.BACKGROUND);
        }
        return frame;
    }

    /** Register the small carved recesses to complete rows; texture must not decide their boundaries. */
    private static int[] stationaryRaster(int width, int height) {
        var cached = fixedRaster;
        if (cached != null && cached.width == width && cached.height == height) return cached.colors;
        int[] colors = Art.G1.raster(width, height).clone();
        double du = 1.0 / width, dv = 1.0 / height;
        for (int y = 0; y < height; y++) for (int x = 0; x < width; x++) {
            double u = (x + .5) / width, v = (y + .5) / height;
            colors[y * width + x] = stationaryDetail(colors[y * width + x], u, v, du, dv);
        }
        fixedRaster = new FixedRaster(width, height, colors);
        return colors;
    }

    private static int stationaryDetail(int original, double u, double v, double du, double dv) {
        double artRows = 1 / (TerminalImageEncoder.HEIGHT * dv);
        if (artRows < 34) return original;
        int color = original;
        double panelTop = Math.round(.548 * artRows) / artRows;
        double panelBottom = Math.round(.619 * artRows) / artRows;
        boolean panel = (u > .177 && u < .308 || u > .692 && u < .823);
        boolean hose = (u > .262 && u < .35 || u > .65 && u < .738) && v < .579;
        if (panel && !hose && v >= panelTop && v < panelBottom) {
            double ratio = (632 - 574) / HEIGHT / (panelBottom - panelTop);
            double sv = 574 / HEIGHT + (v - panelTop) * ratio;
            color = Art.G1.sample(u * WIDTH, sv * HEIGHT, du * WIDTH, dv * HEIGHT * ratio) & 0xffffff;
            int r = (color >> 16) & 255, g = (color >> 8) & 255, b = color & 255;
            double gold = smooth((.65 * (r - g) + .35 * (r - b) - 27) / 27);
            double light = smooth(((3 * r + 5 * g + 2 * b) / 10.0 - 30) / 135);
            int relief = blend(0x12150f, blend(0xa16c24, 0xf2d27a, light), gold);
            color = blend(color, relief, .80);
        }
        // Attach the source-traced shaft to the center of the single round grip cell above.
        if (u > .86 && u < .912 && v > .402 && v < .492) {
            double x = u * WIDTH, y = v * HEIGHT;
            double artColumns = 1 / (TerminalImageEncoder.WIDTH * du);
            double cx = (Math.floor(.8958 * artColumns) + .5) / artColumns * WIDTH;
            double cy = (Math.floor(.4365 * artRows) + .5) / artRows * HEIGHT;
            double oldShaft = segmentDistance(x, y, 1340, 480, 1376, 447);
            if (Math.hypot(x - 1376, y - 447) < 21 || oldShaft < 9) color = SplashAnimation.BACKGROUND;
            double shaft = segmentDistance(x, y, 1336, 484, cx, cy);
            color = blend(color, 0xb98035, clamp((4.2 - shaft) / 1.3));
        }
        return color;
    }

    private static double segmentDistance(double x, double y, double ax, double ay, double bx, double by) {
        double dx = bx - ax, dy = by - ay;
        double t = clamp(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy));
        return Math.hypot(x - ax - dx * t, y - ay - dy * t);
    }

    private static int sample(int original, double u, double v, double du, double dv,
                              double seconds, double beat, double lamp) {
        int color = original;
        if (beat > .002 && u > .31 && u < .69 && v > .125 && v < .480) {
            double tissue = SplashAnimation.brainWeight(u, v);
            // Anchor the outer tissue beside the glass; a shared character cell must not tug the vessel.
            tissue *= smooth((u - 1.0 / 3) / .010) * smooth((2.0 / 3 - u) / .010);
            if (tissue > 0) {
                double scale = 1 + .027 * beat * tissue;
                double su = .5 + (u - .5) / scale, sv = .325 + (v - .325) / scale;
                color = Art.G1.sample(su * WIDTH, sv * HEIGHT, du * WIDTH / scale, dv * HEIGHT / scale) & 0xffffff;
                color = gain(color, 1 + .10 * beat * tissue);
            }
        }
        if (u > .73 && u < .81 && v > .13 && v < .25) {
            int dial = SplashAnimation.pressureDial(u, v, seconds);
            if (dial >= 0) color = dial;
        }
        if (u > .475 && u < .525 && v > .322 && v < .390) {
            int lens = SplashAnimation.amberLens(u, v, seconds);
            if (lens >= 0) color = lens;
        }
        if (lamp > 0 && u > .416 && u < .584 && v > .267 && v < .445) {
            double distance = square((u - .5) / .038) + square((v - .356) / .050);
            double haze = Math.max(0, Math.exp(-.85 * distance) - .02) * lamp;
            color = blend(color, 0xffcf64, haze * .42);
        }
        if (u > .80 && v < .43) {
            int r = (color >> 16) & 255, g = (color >> 8) & 255, b = color & 255;
            if (g > r * 1.18 && b > r * 1.1 && g > 45) {
                double light = (.25 * r + .6 * g + .15 * b) / 255;
                color = blend(0x102858, 0x70bfff, Math.min(1, light * 1.5));
            }
            if (u > .831 && u < .857 && v > .205 && v < .390)
                color = liquid(color, original, u, v, dv, seconds);
        }
        if (u > .08 && u < .23 && v < .125) color = steam(color, u, v, seconds);
        return color;
    }

    /** Rebuild only the contents; retain the stationary white glass markings over the blue volume. */
    private static int liquid(int glass, int original, double u, double v, double dv, double seconds) {
        double across = (u - .831) / .026, level = .285 + .038 * Math.sin(seconds * Math.PI / 4.8);
        double fill = clamp(.5 + (v - level) / dv);
        int air = blend(0x07151e, 0x4a6576, .10 + .32 * Math.pow(Math.abs(2 * across - 1), 6));
        double body = .30 + .45 * Math.sin(across * Math.PI) + .06 * Math.sin(v * 65 - seconds * Math.PI / 1.6);
        int fluid = blend(0x102858, 0x438bd6, body);
        for (int i = 0; i < 3; i++) {
            double age = (seconds / 3.2 + i / 3.0) % 1;
            double cx = .844 + .004 * Math.sin(i * 4 + age * 5), cy = .389 - age * (.389 - level);
            double radius = Math.hypot((u - cx) / .0020, (v - cy) / .0030);
            if (radius < 1.6) fluid = blend(fluid, 0x8fc8ec, .55 * Math.exp(-square((radius - 1) / .35)));
        }
        fluid = blend(fluid, 0x8acfff, .45 * Math.exp(-square((v - level) / (dv * .7))));
        int color = blend(air, fluid, fill);
        int r = (original >> 16) & 255, g = (original >> 8) & 255, b = original & 255;
        int minimum = Math.min(r, Math.min(g, b)), maximum = Math.max(r, Math.max(g, b));
        if (minimum > maximum * .65 && maximum > 65)
            color = blend(color, original, .65 * clamp((minimum - 50) / 205.0));
        double edge = smooth(across / .10) * smooth((1 - across) / .10);
        return blend(glass, color, edge);
    }

    private static int steam(int color, double u, double v, double seconds) {
        double vapor = 0;
        for (int i = 0; i < 9; i++) {
            double age = (seconds / 3.2 + i / 9.0) % 1;
            double cx = .147 + .012 * Math.sin(age * 8 + seconds * Math.PI / 1.6) * age;
            double cy = .113 - age * .16, spread = .010 + .024 * age;
            vapor += Math.exp(-square((u - cx) / spread) - square((v - cy) / .022)) * (1 - .6 * age);
        }
        double opacity = Math.min(.86, 1 - Math.exp(-vapor * .9)) * smooth(v / .018);
        return blend(color, blend(0x828e93, 0xe5e8de, Math.min(1, vapor * .5)), opacity);
    }

    private static double square(double value) { return value * value; }
    private static double clamp(double value) { return Math.max(0, Math.min(1, value)); }
    private static double smooth(double value) { value = clamp(value); return value * value * (3 - 2 * value); }
    private static int gain(int color, double amount) {
        return rgb(((color >> 16) & 255) * amount, ((color >> 8) & 255) * amount, (color & 255) * amount);
    }
    private static int blend(int a, int b, double amount) {
        amount = clamp(amount);
        return rgb(((a >> 16) & 255) * (1 - amount) + ((b >> 16) & 255) * amount,
                ((a >> 8) & 255) * (1 - amount) + ((b >> 8) & 255) * amount,
                (a & 255) * (1 - amount) + (b & 255) * amount);
    }
    private static int rgb(double r, double g, double b) {
        return ((int) Math.round(Math.min(255, r)) << 16) | ((int) Math.round(Math.min(255, g)) << 8) | (int) Math.round(Math.min(255, b));
    }
}
