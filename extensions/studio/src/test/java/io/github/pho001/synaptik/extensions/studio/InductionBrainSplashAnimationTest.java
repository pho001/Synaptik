package io.github.pho001.synaptik.extensions.studio;

import java.io.DataInputStream;
import java.util.Arrays;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class InductionBrainSplashAnimationTest {
    private static final SplashAnimation.Variant[] VARIANTS = {
        SplashAnimation.Variant.INDUCTION_ENGRAVING_UNICODE, SplashAnimation.Variant.INDUCTION_COPPER_UNICODE
    };

    @Test void explicitPreviewNamesUseTheirRespectivePlaybackRates() {
        assertEquals(VARIANTS[0], SplashAnimation.Variant.parse("induction-engraving-unicode"));
        assertEquals(VARIANTS[1], SplashAnimation.Variant.parse("induction-copper-unicode"));
        assertEquals(1_600, VARIANTS[0].loopMillis()); assertEquals(3_000, VARIANTS[1].loopMillis());
    }

    @Test void everyNativeRouteProducesAVisibleChargeWithoutMovingGlyphsOrTheWordmark() throws Exception {
        for (var variant : VARIANTS) {
            String kind = variant == VARIANTS[0] ? "engraving" : "copper";
            var base = SplashAnimation.render(variant, 0, 180, 64);
            try (var input = new DataInputStream(getClass().getResourceAsStream(
                    "/io/github/pho001/synaptik/extensions/studio/splash/induction-" + kind + ".routes"))) {
                input.skipNBytes(14); int count = input.readUnsignedShort();
                for (int route = 0; route < count; route++) {
                    double start = input.readFloat(), duration = input.readFloat(); input.readFloat();
                    input.skipNBytes(input.readInt() * 12L);
                    int visiblePositions = 0;
                    for (int p = 1; p < 20; p++) {
                        var frame = SplashAnimation.render(variant,
                                Math.round((start + duration * p / 20.) * 1000 / InductionBrainSplashAnimation.playbackRate(variant)), 180, 64);
                        int changed = 0;
                        for (int y = 0; y < frame.height(); y++) for (int x = 0; x < frame.width(); x++) {
                            assertEquals(base.glyph(x, y), frame.glyph(x, y), "Charge must follow the stationary wire glyph");
                            boolean colorChanged = frame.background(x, y) != base.background(x, y)
                                    || frame.glyph(x, y) != ' ' && frame.color(x, y) != base.color(x, y);
                            if (colorChanged) { changed++; assertTrue(y < 48, "Wordmark must not flash"); }
                        }
                        if (changed > 0) visiblePositions++;
                    }
                    assertTrue(visiblePositions >= 6, kind + " route " + route + " must survive the Unicode conversion");
                }
            }
        }
    }

    @Test void resizingDoesNotLeaveConductorColorsInTheCachedRestingFrame() {
        for (var variant : VARIANTS) {
            var base = SplashAnimation.render(variant, 0, 180, 64);
            long active = Math.round(4_500 / InductionBrainSplashAnimation.playbackRate(variant));
            SplashAnimation.render(variant, active, 180, 64);
            SplashAnimation.render(variant, active, 80, 24);
            var restored = SplashAnimation.render(variant, variant.loopMillis(), 180, 64);
            for (int y = 0; y < base.height(); y++) for (int x = 0; x < base.width(); x++) {
                assertEquals(base.glyph(x, y), restored.glyph(x, y));
                assertEquals(base.color(x, y), restored.color(x, y));
                assertEquals(base.background(x, y), restored.background(x, y));
            }
        }
    }

    @Test void copperFinishesTheWholeLowerRightConductorBeforeStartingTheUpperLead() throws Exception {
        // Before/after the lower strap, below/above the ceramic sleeve, then the far end of the wire.
        int[][] checkpoints = {{790, 695}, {870, 658}, {904, 622}, {910, 515}, {978, 501}};
        double lowerEnd = Double.POSITIVE_INFINITY, upperStart = Double.NEGATIVE_INFINITY;
        try (var input = new DataInputStream(getClass().getResourceAsStream(
                "/io/github/pho001/synaptik/extensions/studio/splash/induction-copper.routes"))) {
            input.skipNBytes(14); int count = input.readUnsignedShort();
            for (int route = 0; route < count; route++) {
                double start = input.readFloat(), duration = input.readFloat(); input.readFloat();
                int points = input.readInt();
                double[] distances = new double[checkpoints.length], along = new double[checkpoints.length];
                Arrays.fill(distances, Double.POSITIVE_INFINITY);
                boolean upperLead = false;
                for (int p = 0; p < points; p++) {
                    int x = input.readUnsignedShort(), y = input.readUnsignedShort();
                    double position = input.readFloat(); input.readFloat();
                    if (Math.hypot(x - 870, y - 211) < 4) upperLead = true;
                    for (int c = 0; c < checkpoints.length; c++) {
                        double distance = Math.hypot(x - checkpoints[c][0], y - checkpoints[c][1]);
                        if (distance < distances[c]) { distances[c] = distance; along[c] = position; }
                    }
                }
                if (upperLead) upperStart = start;
                if (Arrays.stream(distances).allMatch(distance -> distance < 4)) {
                    for (int c = 1; c < along.length; c++)
                        assertTrue(along[c] > along[c - 1], "Charge must traverse the lower wire in order");
                    lowerEnd = start + duration;
                }
            }
        }
        assertTrue(Double.isFinite(lowerEnd), "Both sides of the strap and sleeve must share one continuous route");
        assertTrue(Double.isFinite(upperStart), "The upper lead must remain animated");
        assertTrue(lowerEnd <= upperStart, "Upper lead must wait until the complete lower conductor has finished");
    }
}
