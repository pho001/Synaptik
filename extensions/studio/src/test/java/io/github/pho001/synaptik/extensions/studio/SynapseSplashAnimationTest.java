package io.github.pho001.synaptik.extensions.studio;

import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class SynapseSplashAnimationTest {
    private static final List<SplashAnimation.Variant> VARIANTS = List.of(
            SplashAnimation.Variant.SYNAPSE_ROTOR_UNICODE,
            SplashAnimation.Variant.SYNAPSE_MEMORY_UNICODE,
            SplashAnimation.Variant.SYNAPSE_BANK_UNICODE);

    @Test void allThreePreviewsHaveExplicitNamesAndVisitEveryOutput() {
        for (var variant : VARIANTS) {
            assertEquals(variant, SplashAnimation.Variant.parse(variant.name().toLowerCase().replace('_', '-')));
            assertEquals(12_000, variant.loopMillis());
            assertTrue(variant.unicode());
            for (int channel = 0; channel < 3; channel++) {
                long time = new long[]{1_600, 9_600, 5_600}[channel];
                var frame = SplashAnimation.render(variant, time, 129, 49);
                assertTrue(frame.line(45).contains("OUTPUT " + (channel + 1)));
                int painted = 0, fineGlyphs = 0;
                for (int y = 0; y < 44; y++) for (int x = 0; x < frame.width(); x++)
                    if (frame.glyph(x, y) != ' ' || frame.background(x, y) != SplashAnimation.BACKGROUND) {
                        painted++;
                        if (frame.glyph(x, y) != ' ' && SplashAnimation.quadrantMask(frame.glyph(x, y)) < 0) fineGlyphs++;
                    }
                assertTrue(painted > 1_000, "The detailed body is made of Unicode cells");
                assertTrue(fineGlyphs > 10, "Thin source details use finer glyphs than four quadrants");
            }
        }
    }

    @Test void travellingChargeNeverPaintsOutsideItsConductorAtAnyTerminalScale() {
        for (var variant : VARIANTS) for (var wire : SynapseSplashAnimation.wires(variant))
            for (int[] size : new int[][]{{120, 80}, {252, 168}, {432, 288}}) {
                var resting = new SynapseSplashAnimation.Canvas(size[0], size[1]);
                for (int y = 0; y < size[1]; y++) for (int x = 0; x < size[0]; x++) resting.blend(x, y, 0x9e542a, 1);
                wire.paint(resting, -1);
                for (double progress : new double[]{.1, .25, .5, .75, .9}) {
                    var charged = new SynapseSplashAnimation.Canvas(size[0], size[1]);
                    for (int y = 0; y < size[1]; y++) for (int x = 0; x < size[0]; x++) charged.blend(x, y, 0x9e542a, 1);
                    wire.paint(charged, progress);
                    int changed = 0;
                    for (int y = 0; y < size[1]; y++) for (int x = 0; x < size[0]; x++) {
                        if (resting.color(x, y) == charged.color(x, y)) continue;
                        changed++;
                        double distance = distanceToPath(charged.worldX(x), charged.worldY(y), wire.points());
                        assertTrue(distance <= wire.radius() + charged.antialias(), "Charge left the conductor outline");
                        if (distance < wire.radius()) assertNotEquals(0, resting.color(x, y),
                                "The conductor under the impulse must remain visible when unlit");
                    }
                    assertTrue(changed > 0, "The impulse must survive downsampling: " + variant + " at " + progress);
                }
            }
    }

    @Test void chargeCannotDrawCopperOrLightInEmptySpace() {
        for (var variant : VARIANTS) for (var wire : SynapseSplashAnimation.wires(variant)) {
            var empty = new SynapseSplashAnimation.Canvas(252, 168);
            wire.paint(empty, .5);
            for (int y = 0; y < empty.height; y++) for (int x = 0; x < empty.width; x++)
                assertEquals(0, empty.color(x, y), "An impulse requires copper in the original picture");
        }
    }

    @Test void conductorRoutesActuallyFollowCopperInTheSourceArtwork() {
        for (var variant : VARIANTS) {
            var source = SynapseSplashAnimation.scene(variant, 3.7, 1536, 1024);
            for (var wire : SynapseSplashAnimation.wires(variant)) {
                int samples = 0, copper = 0;
                var points = wire.points();
                for (int i = 1; i < points.size(); i++) {
                    var a = points.get(i - 1); var b = points.get(i);
                    int steps = Math.max(1, (int) Math.ceil(Math.hypot(b.x() - a.x(), b.y() - a.y()) / 2));
                    for (int step = 0; step < steps; step++) {
                        double t = step / (double) steps;
                        int rgb = source.structure((int) Math.round(a.x() + (b.x() - a.x()) * t),
                                (int) Math.round(a.y() + (b.y() - a.y()) * t));
                        int r = (rgb >> 16) & 255, g = (rgb >> 8) & 255, blue = rgb & 255;
                        samples++;
                        if (r >= 45 && r >= g * 1.12 && r >= blue * 1.45) copper++;
                    }
                }
                assertTrue(copper > samples * .84, "The source image must independently support the route: "
                        + variant + " " + wire.points().getFirst() + " copper=" + copper + "/" + samples);
            }
        }
    }

    @Test void impulsesRemainVisibleWithoutChangingWireShapesAtTheStandardTerminalSize() {
        int columns = 126, rows = 42;
        for (var variant : VARIANTS) for (double progress : new double[]{.2, .5, .8}) {
            long millis = Math.round((variant == SplashAnimation.Variant.SYNAPSE_MEMORY_UNICODE
                    ? 2.75 + progress * .75 : 1.8 + progress * .85) * 1000);
            var source = SynapseSplashAnimation.scene(variant, millis / 1000.0,
                    columns * TerminalImageEncoder.WIDTH, rows * TerminalImageEncoder.HEIGHT);
            var unlit = new SplashAnimation.Frame(128, 48);
            var scratch = new TerminalImageEncoder.Scratch(); var samples = new int[TerminalImageEncoder.SAMPLES];
            for (int y = 0; y < rows; y++) for (int x = 0; x < columns; x++) {
                for (int sy = 0; sy < 16; sy++) for (int sx = 0; sx < 8; sx++) {
                    int rgb = source.structure(x * 8 + sx, y * 16 + sy);
                    samples[sy * 8 + sx] = (rgb & 0xf8f8f8) == 0 ? SplashAnimation.BACKGROUND : rgb;
                }
                TerminalImageEncoder.cell(unlit, x + 1, y + 2, samples, scratch);
            }
            var lit = SplashAnimation.render(variant, millis, 129, 49);
            int visible = 0;
            for (int y = 2; y < rows + 2; y++) for (int x = 1; x < columns + 1; x++) {
                assertEquals(unlit.glyph(x, y), lit.glyph(x, y), "An impulse must not create a moving dot beside a wire");
                if (unlit.color(x, y) != lit.color(x, y) || unlit.background(x, y) != lit.background(x, y)) visible++;
            }
            assertTrue(visible > 0, "The impulse must remain visible on the actual terminal glyphs: " + variant + " at " + progress);
        }
    }

    @Test void pedestalAndWordmarkNeverFlashOrMove() {
        for (var variant : VARIANTS) {
            var rest = SynapseSplashAnimation.scene(variant, 0, 252, 84);
            for (double seconds : new double[]{.3, 1.6, 2.3, 3.2, 5.6, 9.6}) {
                var moving = SynapseSplashAnimation.scene(variant, seconds, 252, 84);
                for (int y = 65; y < 84; y++) for (int x = 0; x < 252; x++)
                    assertEquals(rest.color(x, y), moving.color(x, y), "The base stays fixed: " + variant);
            }
        }
    }

    @Test void rotorMovesAndMemoryAccumulatesBeforeItsDischarge() {
        assertRegionChanges(SplashAnimation.Variant.SYNAPSE_ROTOR_UNICODE, 0, .95, 70, 4, 184, 45);
        assertRegionChanges(SplashAnimation.Variant.SYNAPSE_MEMORY_UNICODE, .5, 1.15, 45, 5, 131, 40);
        assertRegionChanges(SplashAnimation.Variant.SYNAPSE_MEMORY_UNICODE, 1.15, 1.8, 45, 5, 131, 40);
        assertRegionChanges(SplashAnimation.Variant.SYNAPSE_MEMORY_UNICODE, 1.8, 3.6, 45, 5, 131, 40);
    }

    @Test void bankLightsOnlyTheSelectedCell() {
        var variant = SplashAnimation.Variant.SYNAPSE_BANK_UNICODE;
        var rest = SynapseSplashAnimation.scene(variant, 3.7, 432, 144);
        for (int channel = 0; channel < 3; channel++) {
            double time = new double[]{1.6, 9.6, 5.6}[channel];
            var lit = SynapseSplashAnimation.scene(variant, time, 432, 144);
            int[] lampY = {162, 338, 508};
            for (int lamp = 0; lamp < 3; lamp++) {
                int x = lit.column(1187), y = lit.row(lampY[lamp]);
                if (lamp == channel) assertNotEquals(rest.color(x, y), lit.color(x, y));
                else assertEquals(rest.color(x, y), lit.color(x, y), "Inactive lamps remain dark");
            }
        }
    }

    private static void assertRegionChanges(SplashAnimation.Variant variant, double a, double b, int left, int top, int right, int bottom) {
        var first = SynapseSplashAnimation.scene(variant, a, 252, 84);
        var second = SynapseSplashAnimation.scene(variant, b, 252, 84);
        int changed = 0;
        for (int y = top; y < bottom; y++) for (int x = left; x < right; x++)
            if (first.color(x, y) != second.color(x, y)) changed++;
        assertTrue(changed > 100, "The mechanism must actually move: " + variant);
    }

    private static double distanceToPath(double x, double y, List<SynapseSplashAnimation.Point> points) {
        double nearest = Double.POSITIVE_INFINITY;
        for (int i = 1; i < points.size(); i++) {
            var a = points.get(i - 1); var b = points.get(i);
            double dx = b.x() - a.x(), dy = b.y() - a.y();
            double t = Math.max(0, Math.min(1, ((x - a.x()) * dx + (y - a.y()) * dy) / (dx * dx + dy * dy)));
            nearest = Math.min(nearest, Math.hypot(x - a.x() - t * dx, y - a.y() - t * dy));
        }
        return nearest;
    }
}
