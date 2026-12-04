package io.github.pho001.synaptik.extensions.studio;

import java.io.DataInputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/** Native engraved/copper induction studies; only the source-clipped conductor colors animate. */
final class InductionBrainSplashAnimation {
    private record Dot(int x, int y, double along, double alpha) {}
    private record Route(double start, double duration, double length, Dot[] dots) {}
    private record Art(TerminalArtImage image, int width, int height, long loop, Route[] routes) {}
    private record Sample(int subcell, double along, double alpha) {}
    private static final class Tile {
        final float[] conductor = new float[TerminalImageEncoder.SAMPLES];
        final List<Sample> samples = new ArrayList<>();
    }
    private record FittedRoute(Route route, Map<Integer, Tile> tiles) {}
    private record Prepared(SplashAnimation.Variant variant, int width, int height, int artWidth,
                            int artHeight, int left, int top, SplashAnimation.Frame base, FittedRoute[] routes,
                            Map<Integer, float[]> conductorTiles) {}
    private static final class Sources {
        static final Art ENGRAVING = load("engraving"), COPPER = load("copper");
    }
    private static final ThreadLocal<Prepared> CACHE = new ThreadLocal<>();

    private InductionBrainSplashAnimation() {}

    static double playbackRate(SplashAnimation.Variant variant) {
        return variant == SplashAnimation.Variant.INDUCTION_COPPER_UNICODE ? 5 * .8 : 5;
    }

    static long loopMillis(SplashAnimation.Variant variant, long sourceLoopMillis) {
        return Math.round(sourceLoopMillis / playbackRate(variant));
    }

    static SplashAnimation.Frame render(SplashAnimation.Variant variant, long millis, int columns, int rows) {
        boolean copper = variant == SplashAnimation.Variant.INDUCTION_COPPER_UNICODE;
        Art art = copper ? Sources.COPPER : Sources.ENGRAVING;
        var frame = SplashAnimation.Frame.forTerminal(columns, rows);
        int width = frame.width(), height = frame.height();
        if (width < 16 || height < 8) {
            frame.text(Math.max(0, (width - 8) / 2), height / 2, "NEUROTIK", copper ? 0xdca35f : 0xd5dedb);
            return frame;
        }
        Prepared fitted = CACHE.get();
        if (fitted == null || fitted.variant != variant || fitted.width != width || fitted.height != height) {
            fitted = prepare(variant, art, width, height); CACHE.set(fitted);
        }
        for (int y = 0; y < height; y++) for (int x = 0; x < width; x++)
            frame.cell(x, y, fitted.base.glyph(x, y), fitted.base.color(x, y), fitted.base.background(x, y));
        double seconds = Math.floorMod(millis, loopMillis(variant, art.loop)) * playbackRate(variant) / 1000.;
        float[] heat = new float[TerminalImageEncoder.SAMPLES];
        for (FittedRoute fittedRoute : fitted.routes) {
            Route route = fittedRoute.route;
            double progress = (seconds - route.start) / route.duration;
            if (progress <= 0 || progress >= 1) continue;
            double tail = copper ? Math.min(95, Math.max(35, route.length * .4)) : Math.min(65, Math.max(28, route.length * .3));
            double head = progress * (route.length + tail + 6) - 6;
            double envelope = smooth(0, .055, progress) * (1 - smooth(.94, 1, progress));
            for (var entry : fittedRoute.tiles.entrySet()) {
                Arrays.fill(heat, 0);
                double colorWeight = 0, tipWeight = 0;
                for (Sample point : entry.getValue().samples) {
                    double delta = head - point.along;
                    if (delta < -3 || delta > tail) continue;
                    double tip = Math.exp(-Math.pow(delta / (copper ? 10 : 6), 2));
                    double trail = delta >= 0 ? Math.pow(1 - delta / tail, 1.65) : 0;
                    double amount = point.alpha * Math.max(tip, trail * .86) * envelope * (copper ? 1.12 : 1);
                    heat[point.subcell] = (float) Math.min(1, heat[point.subcell] + amount);
                    colorWeight += amount; tipWeight += amount * tip;
                }
                if (colorWeight <= .001) continue;
                double tip = tipWeight / colorWeight;
                int light = copper ? blend(0xffe34a, 0xfffffe, tip) : blend(0x20f2df, 0xf0fff9, tip);
                int cell = entry.getKey(), x = fitted.left + cell % fitted.artWidth, y = fitted.top + cell / fitted.artWidth;
                TerminalImageEncoder.inductionHighlight(frame, x, y, fitted.conductorTiles.get(cell), heat, light);
            }
        }
        return frame;
    }

    private static Prepared prepare(SplashAnimation.Variant variant, Art art, int width, int height) {
        double ratio = (double) art.width / art.height;
        int ah = Math.max(1, Math.min(height - 3, (int) ((width - 2) / (2 * ratio))));
        int aw = Math.max(1, (int) Math.round(ah * 2 * ratio)), left = (width - aw) / 2, top = Math.max(0, (height - ah - 2) / 2);
        int pw = aw * TerminalImageEncoder.WIDTH, ph = ah * TerminalImageEncoder.HEIGHT;
        int[] raster = art.image.raster(pw, ph), original = new int[pw * ph], source = new int[TerminalImageEncoder.SAMPLES];
        // Register artwork and conductor masks to the same subcell phase; margins contain only background.
        int phaseX = variant == SplashAnimation.Variant.INDUCTION_COPPER_UNICODE ? 0 : 1, phaseY = phaseX;
        Arrays.fill(original, SplashAnimation.BACKGROUND);
        for (int y = phaseY; y < ph; y++) System.arraycopy(raster, (y - phaseY) * pw, original, y * pw + phaseX, pw - phaseX);
        var base = new SplashAnimation.Frame(width, height);
        var encoder = new TerminalImageEncoder.Cache(variant, aw, ah);
        var scratch = new TerminalImageEncoder.Scratch();
        for (int y = 0; y < ah; y++) for (int x = 0; x < aw; x++) {
            for (int sy = 0; sy < TerminalImageEncoder.HEIGHT; sy++)
                System.arraycopy(original, (y * TerminalImageEncoder.HEIGHT + sy) * pw + x * TerminalImageEncoder.WIDTH,
                        source, sy * TerminalImageEncoder.WIDTH, TerminalImageEncoder.WIDTH);
            encoder.cell(base, left + x, top + y, y * aw + x, source, scratch);
        }
        FittedRoute[] routes = new FittedRoute[art.routes.length];
        for (int index = 0; index < routes.length; index++) {
            Route route = art.routes[index];
            Map<Integer, Tile> tiles = new HashMap<>();
            for (Dot point : route.dots) {
                double x0 = (double) point.x * pw / art.width + phaseX, x1 = (double) (point.x + 1) * pw / art.width + phaseX;
                double y0 = (double) point.y * ph / art.height + phaseY, y1 = (double) (point.y + 1) * ph / art.height + phaseY;
                for (int y = Math.max(0, (int) Math.floor(y0)); y < Math.min(ph, (int) Math.ceil(y1)); y++)
                    for (int x = Math.max(0, (int) Math.floor(x0)); x < Math.min(pw, (int) Math.ceil(x1)); x++) {
                        double area = Math.max(0, Math.min(x + 1, x1) - Math.max(x, x0))
                                * Math.max(0, Math.min(y + 1, y1) - Math.max(y, y0));
                        if (area < .00001) continue;
                        int cell = y / TerminalImageEncoder.HEIGHT * aw + x / TerminalImageEncoder.WIDTH;
                        int subcell = y % TerminalImageEncoder.HEIGHT * TerminalImageEncoder.WIDTH + x % TerminalImageEncoder.WIDTH;
                        Tile tile = tiles.computeIfAbsent(cell, ignored -> new Tile());
                        tile.conductor[subcell] = (float) Math.min(1, tile.conductor[subcell] + area);
                        tile.samples.add(new Sample(subcell, point.along, point.alpha * area));
                    }
            }
            routes[index] = new FittedRoute(route, Map.copyOf(tiles));
        }
        Map<Integer, float[]> conductorTiles = new HashMap<>();
        for (FittedRoute route : routes) for (var entry : route.tiles.entrySet()) {
            float[] union = conductorTiles.computeIfAbsent(entry.getKey(), ignored -> new float[TerminalImageEncoder.SAMPLES]);
            for (int i = 0; i < union.length; i++) union[i] = Math.max(union[i], entry.getValue().conductor[i]);
        }
        for (var entry : conductorTiles.entrySet()) {
            int x = entry.getKey() % aw, y = entry.getKey() / aw;
            for (int sy = 0; sy < TerminalImageEncoder.HEIGHT; sy++)
                System.arraycopy(original, (y * TerminalImageEncoder.HEIGHT + sy) * pw + x * TerminalImageEncoder.WIDTH,
                        source, sy * TerminalImageEncoder.WIDTH, TerminalImageEncoder.WIDTH);
            TerminalImageEncoder.inductionConductorCell(base, left + x, top + y, source, entry.getValue());
        }
        return new Prepared(variant, width, height, aw, ah, left, top, base, routes, conductorTiles);
    }

    private static Art load(String name) {
        String path = "/io/github/pho001/synaptik/extensions/studio/splash/induction-" + name + ".routes";
        var resource = InductionBrainSplashAnimation.class.getResourceAsStream(path);
        if (resource == null) throw new IllegalStateException("Missing induction routes: " + path);
        try (var input = new DataInputStream(resource)) {
            if (input.readInt() != 0x4e544943 || input.readUnsignedShort() != 1) throw new IOException("Invalid induction routes");
            int width = input.readUnsignedShort(), height = input.readUnsignedShort();
            long loop = Math.round(input.readFloat() * 1000);
            Route[] routes = new Route[input.readUnsignedShort()];
            for (int i = 0; i < routes.length; i++) {
                double start = input.readFloat(), duration = input.readFloat(), length = input.readFloat();
                Dot[] dots = new Dot[input.readInt()];
                for (int j = 0; j < dots.length; j++) dots[j] = new Dot(input.readUnsignedShort(), input.readUnsignedShort(), input.readFloat(), input.readFloat());
                routes[i] = new Route(start, duration, length, dots);
            }
            return new Art(TerminalArtImage.load("induction-" + name), width, height, loop, routes);
        } catch (IOException failure) { throw new UncheckedIOException(failure); }
    }

    private static double smooth(double a, double b, double x) {
        double v = Math.max(0, Math.min(1, (x - a) / (b - a))); return v * v * (3 - 2 * v);
    }
    private static int blend(int a, int b, double amount) {
        int result = 0;
        for (int shift : new int[]{16, 8, 0}) result |= (int) Math.round(((a >> shift) & 255) * (1 - amount) + ((b >> shift) & 255) * amount) << shift;
        return result;
    }
}
