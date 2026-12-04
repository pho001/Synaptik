package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.List;

/** Three motion-study previews. Raster layers, conductors and effects share one source coordinate system. */
final class SynapseSplashAnimation {
    static final long LOOP_MILLIS = 12_000;
    private static final double WIDTH = 1536, HEIGHT = 1024;
    private static final int AMBER = 0xffd66f;
    private static final int[] ORDER = {0, 2, 1};
    private static final ThreadLocal<TerminalImageEncoder.Cache> ENCODER = new ThreadLocal<>();
    record Point(double x, double y) {}

    /** A traced centerline clips the travelling charge to the existing copper artwork. */
    static final class Wire {
        private final Point[] points;
        private final double[] lengths;
        private final double radius;
        private final double length;
        Wire(double radius, double... coordinates) {
            if (coordinates.length < 4 || coordinates.length % 2 != 0) throw new IllegalArgumentException("Wire needs points");
            this.radius = radius;
            points = new Point[coordinates.length / 2];
            lengths = new double[points.length];
            for (int i = 0; i < points.length; i++) {
                points[i] = new Point(coordinates[i * 2], coordinates[i * 2 + 1]);
                if (i > 0) lengths[i] = lengths[i - 1] + Math.hypot(points[i].x - points[i - 1].x, points[i].y - points[i - 1].y);
            }
            length = lengths[lengths.length - 1];
        }
        double radius() { return radius; }
        List<Point> points() { return List.of(points); }
        void paint(Canvas canvas, double progress) {
            if (progress <= 0 || progress >= 1) return;
            double minX = WIDTH, minY = HEIGHT, maxX = 0, maxY = 0;
            for (Point p : points) { minX = Math.min(minX, p.x); minY = Math.min(minY, p.y); maxX = Math.max(maxX, p.x); maxY = Math.max(maxY, p.y); }
            double aa = canvas.antialias(), wireRadius = radius * 2.2;
            int left = canvas.column(minX - wireRadius - aa), right = canvas.column(maxX + wireRadius + aa) + 1;
            int top = canvas.row(minY - wireRadius - aa), bottom = canvas.row(maxY + wireRadius + aa) + 1;
            for (int y = Math.max(0, top); y < Math.min(canvas.height, bottom); y++) for (int x = Math.max(0, left); x < Math.min(canvas.width, right); x++) {
                double wx = canvas.worldX(x), wy = canvas.worldY(y), nearest = Double.POSITIVE_INFINITY, along = 0;
                for (int i = 1; i < points.length; i++) {
                    Point a = points[i - 1], b = points[i];
                    double dx = b.x - a.x, dy = b.y - a.y, squared = dx * dx + dy * dy;
                    double t = squared == 0 ? 0 : clamp(((wx - a.x) * dx + (wy - a.y) * dy) / squared);
                    double distance = Math.hypot(wx - a.x - t * dx, wy - a.y - t * dy);
                    if (distance < nearest) { nearest = distance; along = mix(lengths[i - 1], lengths[i], t); }
                }
                double support = clamp((wireRadius + aa - nearest) / (2 * aa));
                if (support == 0) continue;
                int metal = canvas.structure(x, y), r = (metal >> 16) & 255, g = (metal >> 8) & 255, b = metal & 255;
                // Preserve the original braided copper; color AND geometry clip the charge to real metal.
                if (r < 45 || r < g * 1.12 || r < b * 1.45) continue;
                double coverage = clamp((radius + aa - nearest) / (2 * aa));
                double heat = Math.exp(-Math.pow((along - progress * length) / 20, 2));
                canvas.conductor(x, y, support, heat < .025 ? 0 : heat * coverage * .88);
            }
        }
    }

    private record Routes(Wire[] inputs, Wire[] outputs) {}
    private static final java.util.Map<Integer, Routes> ROUTES = loadRoutes();
    private static final double[] BANK_Y = {113, 289, 464};

    private static java.util.Map<Integer, Routes> loadRoutes() {
        String path = "/io/github/pho001/synaptik/extensions/studio/splash/synapse-conductors.paths";
        var resource = SynapseSplashAnimation.class.getResourceAsStream(path);
        if (resource == null) throw new IllegalStateException("Missing conductor routes: " + path);
        var routes = new java.util.HashMap<Integer, Routes>();
        try (var input = new java.io.BufferedReader(new java.io.InputStreamReader(resource, java.nio.charset.StandardCharsets.UTF_8))) {
            for (String line : input.lines().toList()) {
                if (line.isBlank() || line.startsWith("#")) continue;
                String[] fields = line.split("\\s+");
                int variant = Integer.parseInt(fields[0]), branch = Integer.parseInt(fields[2]);
                var group = routes.computeIfAbsent(variant, id -> new Routes(new Wire[id == 6 ? 3 : 1], new Wire[3]));
                double[] points = new double[fields.length - 4];
                for (int i = 4; i < fields.length; i++) points[i - 4] = Double.parseDouble(fields[i]);
                (fields[1].equals("input") ? group.inputs : group.outputs)[branch] = new Wire(Double.parseDouble(fields[3]), points);
            }
            for (int variant : new int[]{2, 4, 6}) {
                var group = routes.get(variant);
                if (group == null || java.util.Arrays.asList(group.inputs).contains(null)
                        || java.util.Arrays.asList(group.outputs).contains(null)) throw new IOException("Incomplete conductor routes: " + variant);
            }
            return java.util.Map.copyOf(routes);
        } catch (IOException failure) { throw new UncheckedIOException(failure); }
    }

    private static final class Art {
        static final TerminalArtImage ROTOR = TerminalArtImage.load("synapse-rotor");
        static final TerminalArtImage MEMORY = TerminalArtImage.load("synapse-memory");
        static final TerminalArtImage BANK = TerminalArtImage.load("synapse-bank");
        static final TerminalArtImage ROTOR_ARM = TerminalArtImage.load("synapse-rotor-arm");
        static final TerminalArtImage ROTOR_GEAR = TerminalArtImage.load("synapse-rotor-gear");
        static final TerminalArtImage WHEEL = TerminalArtImage.load("synapse-memory-wheel");
        static final TerminalArtImage PAWL = TerminalArtImage.load("synapse-memory-pawl");
        static final TerminalArtImage TRIGGER = TerminalArtImage.load("synapse-memory-trigger");
    }

    static final class Canvas {
        final int width, height;
        private final int[] pixels;
        private float[] conductors, impulses;
        Canvas(int width, int height) { this.width = width; this.height = height; pixels = new int[width * height]; }
        double worldX(int x) { return (x + .5) * WIDTH / width; }
        double worldY(int y) { return (y + .5) * HEIGHT / height; }
        int column(double x) { return (int) Math.floor(x * width / WIDTH); }
        int row(double y) { return (int) Math.floor(y * height / HEIGHT); }
        double antialias() { return Math.min(WIDTH / width, HEIGHT / height) * .55; }
        int structure(int x, int y) { return pixels[y * width + x]; }
        int color(int x, int y) {
            int index = y * width + x;
            return impulses == null ? pixels[index] : SynapseSplashAnimation.blend(pixels[index], AMBER, impulses[index]);
        }
        float conductor(int x, int y) { return conductors == null ? 0 : conductors[y * width + x]; }
        float impulse(int x, int y) { return impulses == null ? 0 : impulses[y * width + x]; }
        void conductor(int x, int y, double coverage, double impulse) {
            if (conductors == null) { conductors = new float[pixels.length]; impulses = new float[pixels.length]; }
            int index = y * width + x;
            conductors[index] = Math.max(conductors[index], (float) coverage);
            impulses[index] = Math.max(impulses[index], (float) impulse);
        }
        void blend(int x, int y, int rgb, double alpha) {
            if (x >= 0 && x < width && y >= 0 && y < height)
                pixels[y * width + x] = SynapseSplashAnimation.blend(pixels[y * width + x], rgb, alpha);
        }
        void backdrop(TerminalArtImage image) {
            System.arraycopy(image.raster(width, height), 0, pixels, 0, pixels.length);
        }
        void layer(TerminalArtImage image, double px, double py, double angle, double scale) {
            double cosine = Math.cos(angle), sine = Math.sin(angle);
            double dx = (Math.abs(cosine) * WIDTH / width + Math.abs(sine) * HEIGHT / height) / scale;
            double dy = (Math.abs(sine) * WIDTH / width + Math.abs(cosine) * HEIGHT / height) / scale;
            double left = WIDTH, top = HEIGHT, right = 0, bottom = 0;
            for (int corner = 0; corner < 4; corner++) {
                double sx = (image.left + ((corner & 1) == 0 ? 0 : image.width)) * WIDTH / image.fullWidth;
                double sy = (image.top + ((corner & 2) == 0 ? 0 : image.height)) * HEIGHT / image.fullHeight;
                double xx = (sx - px) * scale, yy = (sy - py) * scale;
                double x = px + xx * cosine - yy * sine, y = py + xx * sine + yy * cosine;
                left = Math.min(left, x); top = Math.min(top, y); right = Math.max(right, x); bottom = Math.max(bottom, y);
            }
            for (int y = Math.max(0, row(top) - 1); y < Math.min(height, row(bottom) + 2); y++)
                for (int x = Math.max(0, column(left) - 1); x < Math.min(width, column(right) + 2); x++) {
                    double xx = worldX(x) - px, yy = worldY(y) - py;
                    int rgba = image.sample(px + (xx * cosine + yy * sine) / scale,
                            py + (-xx * sine + yy * cosine) / scale, dx, dy);
                    if ((rgba >>> 24) > 0) blend(x, y, rgba & 0xffffff, (rgba >>> 24) / 255.0);
                }
        }
        void restore(TerminalArtImage image, double left, double top, double right, double bottom) {
            for (int y = Math.max(0, row(top)); y < Math.min(height, row(bottom) + 1); y++)
                for (int x = Math.max(0, column(left)); x < Math.min(width, column(right) + 1); x++)
                    pixels[y * width + x] = image.sample(worldX(x), worldY(y), WIDTH / width, HEIGHT / height) & 0xffffff;
        }
        void disk(double cx, double cy, double radius, int color, double strength) {
            if (strength <= 0) return;
            double aa = antialias();
            for (int y = Math.max(0, row(cy - radius - aa)); y < Math.min(height, row(cy + radius + aa) + 1); y++)
                for (int x = Math.max(0, column(cx - radius - aa)); x < Math.min(width, column(cx + radius + aa) + 1); x++) {
                    double coverage = clamp((radius + aa - Math.hypot(worldX(x) - cx, worldY(y) - cy)) / (2 * aa));
                    blend(x, y, color, strength * coverage);
                }
        }
        void line(Point a, Point b, double radius, int color, double strength) {
            if (strength <= 0) return;
            double aa = antialias(), dx = b.x - a.x, dy = b.y - a.y, length = dx * dx + dy * dy;
            for (int y = Math.max(0, row(Math.min(a.y, b.y) - radius - aa)); y < Math.min(height, row(Math.max(a.y, b.y) + radius + aa) + 1); y++)
                for (int x = Math.max(0, column(Math.min(a.x, b.x) - radius - aa)); x < Math.min(width, column(Math.max(a.x, b.x) + radius + aa) + 1); x++) {
                    double t = length == 0 ? 0 : clamp(((worldX(x) - a.x) * dx + (worldY(y) - a.y) * dy) / length);
                    double distance = Math.hypot(worldX(x) - a.x - dx * t, worldY(y) - a.y - dy * t);
                    blend(x, y, color, strength * clamp((radius + aa - distance) / (2 * aa)));
                }
        }

    }

    private SynapseSplashAnimation() {}

    static SplashAnimation.Frame render(SplashAnimation.Variant variant, long millis, int columns, int rows) {
        var frame = SplashAnimation.Frame.forTerminal(columns, rows);
        int width = frame.width(), height = frame.height();
        if (width < 16 || height < 8) { frame.text(Math.max(0, (width - 8) / 2), height / 2, "NEUROTIK", 0xe0b56c); return frame; }
        int artHeight = Math.min(height - 3, (width - 2) / 3), artWidth = artHeight * 3;
        int left = (width - artWidth) / 2, top = Math.max(0, (height - artHeight - 2) / 2);
        double seconds = Math.floorMod(millis, LOOP_MILLIS) / 1000.0, phase = seconds % 4;
        int section = (int) (seconds / 4), channel = ORDER[section];
        var canvas = scene(variant, seconds, artWidth * TerminalImageEncoder.WIDTH, artHeight * TerminalImageEncoder.HEIGHT);
        int[] samples = new int[TerminalImageEncoder.SAMPLES];
        float[] conductor = new float[samples.length], impulse = new float[samples.length];
        var scratch = new TerminalImageEncoder.Scratch();
        var encoder = ENCODER.get();
        if (encoder == null || encoder.variant != variant || encoder.width != artWidth || encoder.height != artHeight) {
            encoder = new TerminalImageEncoder.Cache(variant, artWidth, artHeight);
            ENCODER.set(encoder);
        }
        for (int y = 0; y < artHeight; y++) for (int x = 0; x < artWidth; x++) {
            boolean charged = false;
            for (int sy = 0; sy < TerminalImageEncoder.HEIGHT; sy++) for (int sx = 0; sx < TerminalImageEncoder.WIDTH; sx++) {
                int px = x * TerminalImageEncoder.WIDTH + sx, py = y * TerminalImageEncoder.HEIGHT + sy;
                int index = sy * TerminalImageEncoder.WIDTH + sx;
                samples[index] = originalColor(canvas.structure(px, py));
                conductor[index] = canvas.conductor(px, py); impulse[index] = canvas.impulse(px, py);
                charged |= impulse[index] > 0;
            }
            encoder.cell(frame, left + x, top + y, y * artWidth + x, samples, scratch);
            if (charged) TerminalImageEncoder.highlight(frame, left + x, top + y, conductor, impulse, AMBER);
        }
        String title = switch (variant) {
            case SYNAPSE_ROTOR_UNICODE -> "2 / SYNAPTIC DISTRIBUTOR";
            case SYNAPSE_MEMORY_UNICODE -> "4 / MECHANICAL MEMORY";
            case SYNAPSE_BANK_UNICODE -> "6 / SYNAPTIC BANK";
            default -> throw new IllegalArgumentException("Not a synapse variant");
        };
        String status = phase < .55 ? "INPUT IMPULSE" : phase < 1.2 ? "SELECTING CONTACT" : phase < 1.8 ? "DISCHARGE" : phase < 2.65 ? "OUTPUT RESPONSE" : "RESET / IDLE";
        if (variant == SplashAnimation.Variant.SYNAPSE_MEMORY_UNICODE)
            status = phase < 2.15 ? "ACCUMULATING " + Math.min(3, (int) (phase / .65) + 1) + "/3" : phase < 2.8 ? "THRESHOLD / DISCHARGE" : "COUNTER RESET";
        frame.text(Math.max(0, (width - title.length()) / 2), top + artHeight, title.substring(0, Math.min(width, title.length())), 0xb99a6c);
        String label = status + " | OUTPUT " + (channel + 1);
        frame.text(Math.max(0, (width - label.length()) / 2), top + artHeight + 1, label.substring(0, Math.min(width, label.length())), 0xe6d3a2);
        return frame;
    }

    static Canvas scene(SplashAnimation.Variant variant, double seconds, int width, int height) {
        double time = ((seconds % 12) + 12) % 12, phase = time % 4;
        int section = (int) (time / 4), channel = ORDER[section];
        var canvas = new Canvas(width, height);
        switch (variant) {
            case SYNAPSE_ROTOR_UNICODE -> rotor(canvas, phase, section, channel, time);
            case SYNAPSE_MEMORY_UNICODE -> memory(canvas, phase, channel, time);
            case SYNAPSE_BANK_UNICODE -> bank(canvas, phase, channel, time);
            default -> throw new IllegalArgumentException("Not a synapse variant");
        }
        return canvas;
    }

    static List<Wire> wires(SplashAnimation.Variant variant) {
        var routes = ROUTES.get(switch (variant) {
            case SYNAPSE_ROTOR_UNICODE -> 2;
            case SYNAPSE_MEMORY_UNICODE -> 4;
            case SYNAPSE_BANK_UNICODE -> 6;
            default -> throw new IllegalArgumentException("Not a synapse variant");
        });
        var wires = new java.util.ArrayList<Wire>(List.of(routes.inputs));
        wires.addAll(List.of(routes.outputs));
        return List.copyOf(wires);
    }

    private static void rotor(Canvas c, double phase, int section, int channel, double time) {
        c.backdrop(Art.ROTOR);
        Point pivot = new Point(773, 304);
        Point[] contacts = {new Point(580, 222), new Point(995, 211), new Point(774, 488)};
        double sourceAngle = Math.atan2(225 - pivot.y, 953 - pivot.x);
        double from = Math.atan2(contacts[ORDER[(section + 2) % 3]].y - pivot.y, contacts[ORDER[(section + 2) % 3]].x - pivot.x) - sourceAngle;
        double to = Math.atan2(contacts[channel].y - pivot.y, contacts[channel].x - pivot.x) - sourceAngle;
        double delta = to - from;
        while (delta > Math.PI) delta -= Math.PI * 2;
        while (delta < -Math.PI) delta += Math.PI * 2;
        double angle = from + delta * ease(phase / .9);
        c.layer(Art.ROTOR_GEAR, 767, 432, -angle * 1.8, 1);
        c.restore(Art.ROTOR, 744, 345, 797, 447);
        c.restore(Art.ROTOR, 742, 481, 811, 641);
        c.layer(Art.ROTOR_ARM, pivot.x, pivot.y, angle, .8);
        var wires = ROUTES.get(2);
        wires.inputs[0].paint(c, phase / .6);
        for (int i = 0; i < 3; i++) wires.outputs[i].paint(c, i == channel ? (phase - 1.8) / .85 : -1);
        Point tip = rotate(new Point(pivot.x + (953 - pivot.x) * .8, pivot.y + (225 - pivot.y) * .8), pivot, angle);
        discharge(c, tip, contacts[channel], time, flash(phase, 1.2, 1.8));
    }

    private static void memory(Canvas c, double phase, int channel, double time) {
        c.backdrop(Art.MEMORY);
        double count = 0, kick = 0;
        for (double at : new double[]{.2, .85, 1.5}) {
            count += ease((phase - at) / .18);
            kick = Math.max(kick, Math.sin(Math.PI * clamp((phase - at) / .3)));
        }
        count *= 1 - ease((phase - 2.85) / .65);
        c.layer(Art.WHEEL, 555, 325, -count * Math.PI / 9, 1);
        double pointer = mix(-.72, .72, count / 3);
        Point needle = new Point(555 + Math.sin(pointer) * 290, 325 - Math.cos(pointer) * 290);
        c.line(new Point(555, 325), needle, 5, 0xc57848, 1);
        c.disk(555, 325, 27, 0xc19b5b, 1);
        c.layer(Art.PAWL, 274, 548, kick * .08, 1);
        double trip = ease((phase - 2) / .15) * (1 - ease((phase - 2.8) / .2));
        c.layer(Art.TRIGGER, 858, 516, -.07 * trip, 1);
        var wires = ROUTES.get(4);
        wires.inputs[0].paint(c, phase < 2.1 ? (phase % .65) / .45 : -1);
        for (int i = 0; i < 3; i++) wires.outputs[i].paint(c, i == channel ? (phase - 2.75) / .75 : -1);
        Point[] tips = {new Point(1227,216), new Point(1222,272), new Point(1225,326)};
        discharge(c, new Point(1106,272), tips[channel], time, flash(phase, 2.15, 2.8));
    }

    private static void bank(Canvas c, double phase, int channel, double time) {
        c.backdrop(Art.BANK);
        var wires = ROUTES.get(6);
        for (int i = 0; i < 3; i++) wires.inputs[i].paint(c, i == channel ? phase / 1.2 : -1);
        for (int i = 0; i < 3; i++) wires.outputs[i].paint(c, i == channel ? (phase - 1.8) / .85 : -1);
        double strength = flash(phase, 1.2, 1.8);
        discharge(c, new Point(707, BANK_Y[channel]), new Point(774, BANK_Y[channel]), time, strength);
        if (phase > 1.4 && phase < 2.65) {
            Point[] lamps = {new Point(1187,162), new Point(1189,338), new Point(1191,508)};
            c.disk(lamps[channel].x, lamps[channel].y, 15, AMBER, ease((phase - 1.4) / .2) * (1 - ease((phase - 2.4) / .25)));
        }
    }

    private static void discharge(Canvas c, Point a, Point b, double seconds, double strength) {
        if (strength == 0) return;
        double length = Math.hypot(b.x - a.x, b.y - a.y), nx = -(b.y - a.y) / length, ny = (b.x - a.x) / length;
        int steps = Math.max(6, (int) Math.ceil(length / 14)), seed = (int) (seconds * 23);
        Point previous = a;
        for (int i = 1; i <= steps; i++) {
            double t = i / (double) steps;
            double jitter = Math.sin(i * 17.31 + seed * 5.73) * Math.cos(i * 7.1 + seed * 3.41) * Math.sin(Math.PI * t) * Math.min(13, length * .07);
            Point next = new Point(mix(a.x, b.x, t) + nx * jitter, mix(a.y, b.y, t) + ny * jitter);
            c.line(previous, next, 6, 0xec9b2c, strength * .45);
            c.line(previous, next, 2.7, 0xffe29a, strength);
            previous = next;
        }
        c.disk(a.x, a.y, 5, 0xffedb1, strength);
        c.disk(b.x, b.y, 5, 0xffedb1, strength);
    }

    private static Point rotate(Point point, Point pivot, double angle) {
        double x = point.x - pivot.x, y = point.y - pivot.y;
        return new Point(pivot.x + x * Math.cos(angle) - y * Math.sin(angle), pivot.y + x * Math.sin(angle) + y * Math.cos(angle));
    }
    private static double flash(double phase, double start, double end) {
        return phase >= start && phase < end ? .55 + .45 * Math.pow(Math.sin(phase * 29), 2) : 0;
    }
    private static double clamp(double value) { return Math.max(0, Math.min(1, value)); }
    private static double ease(double value) { value = clamp(value); return value * value * (3 - 2 * value); }
    private static double mix(double a, double b, double t) { return a + (b - a) * t; }
    private static int blend(int a, int b, double t) {
        t = clamp(t); int color = 0;
        for (int shift : new int[]{16, 8, 0}) color |= (int) Math.round(mix((a >> shift) & 255, (b >> shift) & 255, t)) << shift;
        return color;
    }
    private static int originalColor(int rgb) {
        return (rgb & 0xf8f8f8) == 0 ? SplashAnimation.BACKGROUND : rgb;
    }


}
