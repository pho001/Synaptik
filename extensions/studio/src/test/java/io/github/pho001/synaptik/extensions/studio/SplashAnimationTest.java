package io.github.pho001.synaptik.extensions.studio;

import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import org.junit.jupiter.api.Test;
import org.jline.utils.WCWidth;
import static org.junit.jupiter.api.Assertions.*;

class SplashAnimationTest {
    @Test void framesFitResizedTerminalsAndEveryGlyphOccupiesOneColumn() {
        for (var variant : SplashAnimation.Variant.values())
            for (int[] size : new int[][]{{0, 0}, {1, 1}, {12, 6}, {40, 15}, {80, 24}, {129, 49}, {220, 80},
                    {270, 12}, {20, 132}})
                for (long time : new long[]{0, 432, 2_400, Long.MAX_VALUE, -1}) {
                    var frame = SplashAnimation.render(variant, time, size[0], size[1]);
                    assertEquals(Math.max(0, size[1] - 1), frame.height());
                    assertEquals(frame.height() == 0 ? 0 : Math.max(0, size[0] - 1), frame.width());
                    for (int y = 0; y < frame.height(); y++) {
                        assertEquals(frame.width(), frame.line(y).length());
                        assertTrue(frame.line(y).chars().allMatch(c -> variant.unicode()
                                ? !Character.isISOControl(c) && WCWidth.wcwidth(c) == 1
                                : c >= 32 && c <= 126));
                    }
                }
    }

    @Test void startupArtworkGrowsWithTheTerminal() {
        for (var variant : new SplashAnimation.Variant[]{SplashAnimation.Variant.BRAIN_UNICODE,
                SplashAnimation.Variant.G1_UNICODE_SHARP}) {
            var compact = SplashAnimation.render(variant, 480, 180, 90);
            var wide = SplashAnimation.render(variant, 480, 280, 135);
            assertTrue(inkRows(wide) > inkRows(compact) + 20, variant.toString());
        }
    }

    private static long inkRows(SplashAnimation.Frame frame) {
        return java.util.stream.IntStream.range(0, frame.height()).filter(y -> !frame.line(y).isBlank()).count();
    }

    @Test void framesAreDeterministicAndLoopWithoutAccumulatingState() {
        for (var variant : SplashAnimation.Variant.values()) {
            long active = variant.induction() ? Math.round(4_500 / InductionBrainSplashAnimation.playbackRate(variant)) : 432;
            var a = SplashAnimation.render(variant, active, 129, 49);
            var loop = SplashAnimation.render(variant, active + variant.loopMillis(), 129, 49);
            var rest = SplashAnimation.render(variant, 0, 129, 49);
            int changed = 0;
            for (int y = 0; y < a.height(); y++) for (int x = 0; x < a.width(); x++) {
                assertEquals(a.glyph(x, y), loop.glyph(x, y));
                assertEquals(a.color(x, y), loop.color(x, y));
                assertEquals(a.background(x, y), loop.background(x, y));
                if (a.glyph(x, y) != rest.glyph(x, y) || a.color(x, y) != rest.color(x, y)
                        || a.background(x, y) != rest.background(x, y)) changed++;
            }
            assertTrue(changed > (variant.induction() ? 0 : variant.synapse() ? 2 : 100), "Animation must visibly change the frame: " + variant);
        }
    }

    @Test void g1AnimatesInstrumentsWhileItsPedestalAndWordmarkStayFixed() {
        for (var variant : new SplashAnimation.Variant[]{SplashAnimation.Variant.G1, SplashAnimation.Variant.G1_UNICODE,
                SplashAnimation.Variant.G1_UNICODE_SHARP, SplashAnimation.Variant.G1_UNICODE_DETAIL}) {
            var a = SplashAnimation.render(variant, 0, 129, 49);
            var b = SplashAnimation.render(variant, 1_280, 129, 49);
            int needleChanges = 0, liquidChanges = 0, steamChanges = 0;
            // At this viewport art is 126 x 42, centered at x=1, y=2.
            for (int y = 0; y < a.height(); y++) for (int x = 0; x < a.width(); x++) {
                boolean changed = a.glyph(x, y) != b.glyph(x, y);
                if ((changed || a.color(x, y) != b.color(x, y) || a.background(x, y) != b.background(x, y))
                        && x >= 93 && x <= 101 && y >= 7 && y <= 12) needleChanges++;
                if (changed && x >= 105 && x <= 110 && y >= 10 && y <= 20) liquidChanges++;
                if (changed && x >= 15 && x <= 25 && y < 8) steamChanges++;
                if (y >= 26) {
                    assertEquals(a.glyph(x, y), b.glyph(x, y), "Fixed base must not shimmer");
                    assertEquals(a.color(x, y), b.color(x, y));
                    assertEquals(a.background(x, y), b.background(x, y));
                }
            }
            assertTrue(needleChanges > 0, "Needle moves");
            assertTrue(liquidChanges > 0, "Liquid moves");
            assertTrue(steamChanges > 0, "Steam rises");
        }
    }

    @Test void invalidPreviewArgumentsFailBeforeOpeningATerminal() {
        var output = new ByteArrayOutputStream();
        var error = new ByteArrayOutputStream();
        assertEquals(2, SynaptikStudio.launch(new String[]{"splash", "unknown"}, new PrintStream(output), new PrintStream(error)));
        assertTrue(error.toString().contains("brain or g1"));
        assertEquals(0, output.size());
    }

    @Test void rivetHolesMoveInsideCharacterCellsInsteadOfRemainingFixedSymbols() {
        var variant = SplashAnimation.Variant.BRAIN_UNICODE_HARDWARE;
        assertEquals(variant, SplashAnimation.Variant.parse("brain-unicode-hardware"));
        var rest = SplashAnimation.render(variant, 0, 129, 49);
        var peak = SplashAnimation.render(variant, 1_760, 129, 49);
        // These three rivets previously stayed on the same character throughout the pulse.
        for (int[] cell : new int[][]{{59, 36}, {69, 36}, {72, 35}})
            assertNotEquals(rest.glyph(cell[0], cell[1]), peak.glyph(cell[0], cell[1]),
                    "The rivet hole must move on the finer dot grid");
        for (var frame : new SplashAnimation.Frame[]{rest, peak})
            for (int y = 0; y < 42; y++) for (int x = 0; x < frame.width(); x++) {
                char glyph = frame.glyph(x, y);
                assertTrue(glyph == ' ' || glyph >= 0x2801 && glyph <= 0x28ff,
                        "Hardware must share the engraving's dot grid");
            }
    }

    @Test void dialHasNoStationaryCounterweightFromThePaintedNeedle() {
        for (var variant : new SplashAnimation.Variant[]{SplashAnimation.Variant.G1_UNICODE,
                SplashAnimation.Variant.G1_UNICODE_SHARP, SplashAnimation.Variant.G1_UNICODE_DETAIL}) {
            // With the needle pointing up-left, the lower-left paper must be clear.
            // This is where the original raster needle's tail survived the smaller overlay.
            // The art is 174 x 58 at x=22, y=0 in this viewport.
            var frame = SplashAnimation.render(variant, 3_600, 220, 62);
            for (int rgb : new int[]{frame.color(152, 12), frame.background(152, 12)}) {
                int r = (rgb >> 16) & 255, g = (rgb >> 8) & 255;
                assertTrue(r > 140 && g > 110, "The old dark needle must be fully removed");
            }
        }
    }

    @Test void bothBrainsHaveThreeDistinctStrongPulsesBeforeTheirRest() {
        for (var variant : SplashAnimation.Variant.values()) {
            var resting = SplashAnimation.render(variant, 0, 129, 49);
            int rest = brainInk(resting);
            for (long peak : new long[]{480, 1_120, 1_760}) {
                var pulsing = SplashAnimation.render(variant, peak, 129, 49);
                if (variant.base() == SplashAnimation.Variant.BRAIN)
                    assertTrue(brainInk(pulsing) > rest * 1.03, "Each pulse brightens the engraved brain");
                if (variant.base() == SplashAnimation.Variant.G1) {
                    int changed = 0;
                    for (int y = 8; y < 22; y++) for (int x = 44; x < 84; x++)
                        if (!(x >= 54 && x <= 74 && y >= 11 && y <= 21)
                                && (pulsing.glyph(x, y) != resting.glyph(x, y)
                                || variant.unicode() && (pulsing.color(x, y) != resting.color(x, y)
                                || pulsing.background(x, y) != resting.background(x, y)))) changed++;
                    assertTrue(changed > 25, "The copper brain must visibly pulse on its own");
                }
            }
            if (variant.base() == SplashAnimation.Variant.BRAIN)
                for (long valley : new long[]{800, 1_440, 2_400})
                    assertTrue(brainInk(SplashAnimation.render(variant, valley, 129, 49)) < rest * 1.02,
                            "The brain settles between pulses");
        }
    }

    @Test void unicodePreviewsUseBrailleAndBlocksWithColoredFluidAndIndependentLight() {
        assertEquals(SplashAnimation.Variant.BRAIN_UNICODE, SplashAnimation.Variant.parse("brain-unicode"));
        assertEquals(SplashAnimation.Variant.BRAIN_UNICODE_DETAIL, SplashAnimation.Variant.parse("brain-unicode-detail"));
        assertEquals(SplashAnimation.Variant.G1_UNICODE, SplashAnimation.Variant.parse("g1-unicode"));
        assertEquals(SplashAnimation.Variant.G1_UNICODE_SHARP, SplashAnimation.Variant.parse("g1-unicode-sharp"));
        assertEquals(SplashAnimation.Variant.G1_UNICODE_DETAIL, SplashAnimation.Variant.parse("g1-unicode-detail"));
        assertEquals(SplashAnimation.Variant.BRAIN_UNICODE_CHIP, SplashAnimation.Variant.parse("brain-unicode-chip"));
        var brain = SplashAnimation.render(SplashAnimation.Variant.BRAIN_UNICODE, 480, 129, 49);
        var machine = SplashAnimation.render(SplashAnimation.Variant.G1_UNICODE, 320, 129, 49);
        int braille = 0, blocks = 0, blueFluid = 0, smoke = 0;
        for (int y = 0; y < brain.height(); y++) {
            assertEquals(-1, brain.line(y).indexOf("[+]"));
            for (int x = 0; x < brain.width(); x++) {
                if (brain.glyph(x, y) >= 0x2801 && brain.glyph(x, y) <= 0x28ff) braille++;
                if (machine.glyph(x, y) == '▀') blocks++;
                int rgb = machine.background(x, y), r = (rgb >> 16) & 255, b = rgb & 255;
                if (x >= 106 && x <= 109 && y >= 14 && y <= 18 && b > r * 2 && b > 50) blueFluid++;
                if (x >= 14 && x <= 26 && y < 7 && "░▒▓".indexOf(machine.glyph(x, y)) >= 0) smoke++;
            }
        }
        assertTrue(braille > 1_000, "Engraved folds have a dense subcell pattern");
        assertTrue(blocks > 2_000, "The machine retains its painted body with half blocks");
        assertTrue(blueFluid >= 5);
        assertTrue(smoke >= 8);
        var off = SplashAnimation.render(SplashAnimation.Variant.G1_UNICODE, 3_520, 129, 49);
        assertNotEquals(machine.background(64, 16), off.background(64, 16));
        for (int y = 14; y <= 18; y++) for (int x = 61; x <= 66; x++)
            assertEquals(-1, "◖◗◉●·".indexOf(off.glyph(x, y)), "Unlit amber glass must not resemble an eye");
    }

    @Test void nativeEngravingHasContinuousReliefWithoutAChipAndKeepsItsCaptionFixed() {
        var variant = SplashAnimation.Variant.BRAIN_UNICODE_DETAIL;
        var rest = SplashAnimation.render(variant, 0, 129, 49);
        for (long time : new long[]{0, 480, 1_120, 1_760, 2_400}) {
            var frame = SplashAnimation.render(variant, time, 129, 49);
            int blocks = 0;
            var shades = new java.util.HashSet<Integer>();
            for (int y = 0; y < 42; y++) for (int x = 0; x < frame.width(); x++) {
                char glyph = frame.glyph(x, y);
                assertTrue(glyph == ' ' || glyph >= '\u2580' && glyph <= '\u259f' && "░▒▓".indexOf(glyph) < 0,
                        "Continuous relief must not introduce artificial dots, hatching or outlines");
                if (glyph != ' ') blocks++;
                for (int rgb : new int[]{frame.color(x, y), frame.background(x, y)}) {
                    int r = (rgb >> 16) & 255, g = (rgb >> 8) & 255, b = rgb & 255;
                    assertTrue(Math.abs(r - g) < 16 && Math.abs(g - b) < 16,
                            "The original engraving must have no colored chip");
                    if (g > 40) shades.add(g);
                }
            }
            assertTrue(blocks > 1_000, "The folds retain a dense connected body");
            assertTrue(shades.size() > 80, "Keep continuous engraving tones instead of thresholded ink");
            for (int y = 43; y < frame.height(); y++) for (int x = 0; x < frame.width(); x++)
                assertSameCell(rest, frame, x, y);
        }
    }

    @Test void g1SeparatesDenseBlueLiquidFromItsBrightYellowLampAndDenseSmoke() {
        var frame = SplashAnimation.render(SplashAnimation.Variant.G1, 320, 129, 49);
        int lamp = frame.color(64, 16);
        assertEquals('@', frame.glyph(64, 16));
        assertTrue("#%@".indexOf(frame.glyph(64, 15)) >= 0, "The halo has a dense luminous body");
        assertTrue(((lamp >> 16) & 255) > 220 && ((lamp >> 8) & 255) > 160 && (lamp & 255) < 150);
        int denseLiquid = 0, smoke = 0;
        for (int y = 0; y < frame.height(); y++) for (int x = 0; x < frame.width(); x++) {
            int rgb = frame.color(x, y), r = (rgb >> 16) & 255, g = (rgb >> 8) & 255, b = rgb & 255;
            if (x >= 106 && x <= 109 && y >= 14 && y <= 18
                    && (frame.glyph(x, y) == '#' || frame.glyph(x, y) == '%') && b > r * 1.5) denseLiquid++;
            if (x >= 14 && x <= 26 && y < 7 && frame.glyph(x, y) != ' '
                    && Math.abs(r - g) < 30 && r > 80) smoke++;
        }
        assertTrue(denseLiquid >= 5, "Fluid has a solid blue body");
        assertTrue(smoke >= 8, "Smoke is a connected plume rather than three isolated particles");
    }

    @Test void g1LampBlinksIndependentlyOfTheBrainAndChangesItsSoftHalo() {
        // The brain has the same phase after 3.2 s; its lamp has its own shorter cycle.
        var on = SplashAnimation.render(SplashAnimation.Variant.G1, 320, 129, 49);
        var off = SplashAnimation.render(SplashAnimation.Variant.G1, 3_520, 129, 49);
        assertEquals('@', on.glyph(64, 16));
        assertNotEquals(on.glyph(64, 16), off.glyph(64, 16));
        assertTrue("*#%@".indexOf(on.glyph(62, 16)) >= 0);
        assertNotEquals(on.line(15).substring(63, 66), off.line(15).substring(63, 66));
        int litCells = 0;
        for (int y = 0; y < on.height(); y++) for (int x = 0; x < on.width(); x++) {
            if (on.background(x, y) != SplashAnimation.BACKGROUND) litCells++;
            assertEquals(SplashAnimation.BACKGROUND, off.background(x, y), "The cloud goes fully dark between flashes");
        }
        assertTrue(litCells > 70, "The light must illuminate an area rather than just one glyph");
        assertTrue(((on.background(64, 16) >> 8) & 255) > 60);
    }

    @Test void lampDoesNotFlashPatinaOrJewelsElsewhereInTheLogo() {
        for (var variant : new SplashAnimation.Variant[]{SplashAnimation.Variant.G1, SplashAnimation.Variant.G1_DENSE,
                SplashAnimation.Variant.G1_UNICODE, SplashAnimation.Variant.G1_UNICODE_SHARP, SplashAnimation.Variant.G1_UNICODE_DETAIL}) {
            for (int[] size : new int[][]{{80, 24}, {129, 49}, {220, 80}}) {
                var on = SplashAnimation.render(variant, 320, size[0], size[1]);
                var off = SplashAnimation.render(variant, 3_520, size[0], size[1]);
                int height = Math.min(on.height() - 3, (on.width() - 2) / 3);
                int width = height * 3, left = (on.width() - width) / 2;
                int top = Math.max(0, (on.height() - height - 2) / 2);
                // These frames have exactly the same brain phase. Only the lamp and instruments differ.
                for (int y = 0; y < on.height(); y++) for (int x = 0; x < on.width(); x++) {
                    double u = (x - left + .5) / width, v = (y - top + .5) / height;
                    boolean lamp = u > .39 && u < .61 && v > .18 && v < .52;
                    boolean steam = u > .06 && u < .23 && v < .15;
                    boolean gauge = u > .71 && u < .83 && v > .11 && v < .27;
                    boolean liquid = u > .81 && u < .88 && v > .18 && v < .42;
                    if (!(lamp || steam || gauge || liquid)) assertSameCell(on, off, x, y);
                }
            }
        }
    }

    @Test void glassMetalSpinePedestalAndWordmarkStayFixedAcrossEveryPulseAndFlash() {
        for (var variant : new SplashAnimation.Variant[]{SplashAnimation.Variant.G1, SplashAnimation.Variant.G1_UNICODE,
                SplashAnimation.Variant.G1_UNICODE_SHARP, SplashAnimation.Variant.G1_UNICODE_DETAIL}) {
            var rest = SplashAnimation.render(variant, 0, 129, 49);
            for (long time : new long[]{160, 320, 480, 800, 1_120, 1_440, 1_760, 1_920, 3_520}) {
                var frame = SplashAnimation.render(variant, time, 129, 49);
                for (int y = 0; y < frame.height(); y++) for (int x = 0; x < frame.width(); x++) {
                    boolean base = y >= 26;
                    boolean spine = x >= 63 && x <= 64 && y >= 6 && y <= 11;
                    boolean glassSides = (x >= 40 && x <= 42 || x >= 86 && x <= 88) && y >= 9 && y <= 22;
                    if (base || spine || glassSides) assertSameCell(rest, frame, x, y);
                }
            }
        }
    }

    private static void assertSameCell(SplashAnimation.Frame a, SplashAnimation.Frame b, int x, int y) {
        assertEquals(a.glyph(x, y), b.glyph(x, y), "Fixed glyph at " + x + "," + y);
        assertEquals(a.color(x, y), b.color(x, y), "Fixed ink at " + x + "," + y);
        assertEquals(a.background(x, y), b.background(x, y), "Fixed background at " + x + "," + y);
    }

    @Test void g1CarvedPanelsAndLeverStayAttachedAcrossPulsesAndIndependentLampFlashes() {
        var variant = SplashAnimation.Variant.G1_UNICODE_DETAIL;
        for (int[] size : new int[][]{{80, 24}, {129, 49}, {220, 80}}) {
            var rest = SplashAnimation.render(variant, 0, size[0], size[1]);
            int height = Math.min(rest.height() - 3, Math.min(rest.width() - 2, 176) / 3);
            int width = height * 3, left = (rest.width() - width) / 2;
            int top = Math.max(0, (rest.height() - height - 2) / 2);
            for (long time : new long[]{320, 480, 1_120, 1_760, 3_520}) {
                var frame = SplashAnimation.render(variant, time, size[0], size[1]);
                for (int y = 0; y < frame.height(); y++) for (int x = 0; x < frame.width(); x++) {
                    double u = (x - left + .5) / width, v = (y - top + .5) / height;
                    boolean panel = (u > .16 && u < .32 || u > .68 && u < .84) && v > .53 && v < .65;
                    boolean lever = u > .855 && u < .92 && v > .40 && v < .50;
                    if (panel || lever) assertSameCell(rest, frame, x, y);
                }
            }
        }
    }

    @Test void g1GripIsOneRoundMarkInsteadOfATrailingPaintedHighlight() {
        var frame = SplashAnimation.render(SplashAnimation.Variant.G1_UNICODE_DETAIL, 480, 129, 49);
        assertEquals('●', frame.glyph(113, 20));
        assertEquals(SplashAnimation.BACKGROUND, frame.background(113, 20));
        for (int y = 0; y < frame.height(); y++) for (int x = 0; x < frame.width(); x++) {
            char glyph = frame.glyph(x, y);
            assertFalse(glyph >= '\u2800' && glyph <= '\u28ff' || "░▒▓".indexOf(glyph) >= 0,
                    "Structural corrections must not bring back stippling or dither");
        }
    }

    private static int brainInk(SplashAnimation.Frame frame) {
        int ink = 0;
        for (int y = 0; y < frame.height() - 6; y++) for (int x = 0; x < frame.width(); x++)
            if (frame.glyph(x, y) != ' ')
                ink += (frame.color(x, y) >> 8) & 255;
        return ink;
    }
}
