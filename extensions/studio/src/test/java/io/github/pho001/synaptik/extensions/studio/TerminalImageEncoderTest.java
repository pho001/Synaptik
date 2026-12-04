package io.github.pho001.synaptik.extensions.studio;

import java.util.Arrays;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TerminalImageEncoderTest {
    @Test void inductionCannotRepaintABroadPanelOrMoveItsWireGlyph() {
        var source = new int[TerminalImageEncoder.SAMPLES]; Arrays.fill(source, 0x18201d);
        var conductor = new float[source.length]; var impulse = new float[source.length];
        for (int y = 0; y < 16; y++) {
            int i = y * 8 + 3; source[i] = 0xe1c178; conductor[i] = 1; impulse[i] = .9f;
        }
        var frame = new SplashAnimation.Frame(1, 1);
        frame.cell(0, 0, ' ', 0x9b7641, 0x9b7641);
        TerminalImageEncoder.inductionHighlight(frame, 0, 0, conductor, impulse, 0xffffc5);
        assertEquals(0x9b7641, frame.background(0, 0), "A fine impulse cannot flash a broad surface");
        TerminalImageEncoder.inductionConductorCell(frame, 0, 0, source, conductor);
        char glyph = frame.glyph(0, 0); int fg = frame.color(0, 0), bg = frame.background(0, 0);
        TerminalImageEncoder.inductionHighlight(frame, 0, 0, conductor, impulse, 0xffffc5);
        assertEquals(glyph, frame.glyph(0, 0));
        assertTrue(fg != frame.color(0, 0) || bg != frame.background(0, 0), "The fitted wire must visibly light");
    }

    @Test void paintedMetalGrainCannotExtrapolateBrightInkOutsideItsSourcePalette() {
        var source = new int[TerminalImageEncoder.SAMPLES];
        for (int i = 0; i < source.length; i++) {
            int grain = (i * 17 % 7) - 3;
            source[i] = ((130 + grain) << 16) | ((96 + grain) << 8) | (47 + grain);
        }
        source[37] = 0x8e6a35;
        var frame = new SplashAnimation.Frame(1, 1);
        var cache = new TerminalImageEncoder.Cache(SplashAnimation.Variant.G1_UNICODE_DETAIL, 1, 1);
        cache.cell(frame, 0, 0, 0, source, new TerminalImageEncoder.Scratch());
        for (int shift : new int[]{16, 8, 0}) {
            int minimum = 255, maximum = 0;
            for (int color : source) {
                int value = (color >> shift) & 255;
                minimum = Math.min(minimum, value); maximum = Math.max(maximum, value);
            }
            for (int color : new int[]{frame.color(0, 0), frame.background(0, 0)}) {
                int value = (color >> shift) & 255;
                assertTrue(value >= minimum && value <= maximum,
                        "Fine paint grain must not turn into exaggerated bright dots or dark scratches");
            }
        }
    }

    @Test void fullPrecisionReliefRetainsRealOneEighthRidgesAndNarrowWires() {
        int dark = 0x231c15, metal = 0xe4b86c;
        var source = new int[TerminalImageEncoder.SAMPLES];
        var cache = new TerminalImageEncoder.Cache(SplashAnimation.Variant.BRAIN_UNICODE_DETAIL, 1, 1);
        var frame = new SplashAnimation.Frame(1, 1);
        var scratch = new TerminalImageEncoder.Scratch();
        Arrays.fill(source, dark);
        for (int y = 14; y < 16; y++) for (int x = 0; x < 8; x++) source[y * 8 + x] = metal;
        cache.cell(frame, 0, 0, 0, source, scratch);
        assertEquals('▁', frame.glyph(0, 0));
        assertEquals(metal, frame.color(0, 0)); assertEquals(dark, frame.background(0, 0));
        Arrays.fill(source, dark);
        for (int y = 0; y < 16; y++) source[y * 8] = metal;
        cache.cell(frame, 0, 0, 0, source, scratch);
        assertEquals('▏', frame.glyph(0, 0));
        assertEquals(metal, frame.color(0, 0)); assertEquals(dark, frame.background(0, 0));
    }

    @Test void verticalGlassCannotGrowHorizontalRungsWhenTheFontLeavesTopLeadingBlank() {
        var source = new int[TerminalImageEncoder.SAMPLES];
        for (int y = 0; y < 16; y++) for (int x = 0; x < 8; x++)
            source[y * 8 + x] = x < 2 ? 0xe2dcac : 0x18221b;
        var frame = new SplashAnimation.Frame(1, 1);
        new TerminalImageEncoder.Cache(SplashAnimation.Variant.G1_UNICODE_DETAIL, 1, 1)
                .cell(frame, 0, 0, 0, source, new TerminalImageEncoder.Scratch());
        // A source constant along y must stay constant along y even if the first two font rows contain no ink.
        assertEquals(frame.background(0, 0), frame.color(0, 0),
                "A vertical rim must not gain a contrasting background-colored crossbar at every row boundary");
    }

    @Test void realBottomRidgesSurviveLeadingProtection() {
        var source = new int[TerminalImageEncoder.SAMPLES];
        Arrays.fill(source, 0x231c15);
        Arrays.fill(source, 14 * 8, source.length, 0xe4b86c);
        var frame = new SplashAnimation.Frame(1, 1);
        new TerminalImageEncoder.Cache(SplashAnimation.Variant.G1_UNICODE_DETAIL, 1, 1)
                .cell(frame, 0, 0, 0, source, new TerminalImageEncoder.Scratch());
        assertEquals('▁', frame.glyph(0, 0));
        assertEquals(0xe4b86c, frame.color(0, 0));
        assertEquals(0x231c15, frame.background(0, 0));
    }

    @Test void subcellReliefRemainsAvailableWhereTheFontLeadingAlreadyMatchesTheSource() {
        var source = new int[TerminalImageEncoder.SAMPLES];
        Arrays.fill(source, 0x231c15);
        for (int y = 8; y < 16; y++) for (int x = 4; x < 8; x++) source[y * 8 + x] = 0xe4b86c;
        var frame = new SplashAnimation.Frame(1, 1);
        new TerminalImageEncoder.Cache(SplashAnimation.Variant.G1_UNICODE_DETAIL, 1, 1)
                .cell(frame, 0, 0, 0, source, new TerminalImageEncoder.Scratch());
        assertEquals('▗', frame.glyph(0, 0));
        assertEquals(0xe4b86c, frame.color(0, 0));
        assertEquals(0x231c15, frame.background(0, 0));
    }

    @Test void thinLowerRidgeSurvivesWithoutBeingAveragedIntoAHalfBlock() {
        int dark = 0x231c15, metal = 0xe4b86c;
        var source = new int[TerminalImageEncoder.SAMPLES];
        Arrays.fill(source, dark);
        for (int y = 14; y < 16; y++) for (int x = 0; x < 8; x++) source[y * 8 + x] = metal;
        var frame = new SplashAnimation.Frame(1, 1);
        TerminalImageEncoder.cell(frame, 0, 0, source, new TerminalImageEncoder.Scratch());
        assertEquals('▁', frame.glyph(0, 0), "The one-eighth-height ridge must retain its shape");
        assertEquals(metal, frame.color(0, 0));
        assertEquals(dark, frame.background(0, 0));
    }

    @Test void thinVerticalWireRetainsItsSourceColorAndPosition() {
        int dark = 0x090d10, copper = 0xcb6d37;
        var source = new int[TerminalImageEncoder.SAMPLES];
        Arrays.fill(source, dark);
        for (int y = 0; y < 16; y++) source[y * 8] = copper;
        var frame = new SplashAnimation.Frame(1, 1);
        TerminalImageEncoder.cell(frame, 0, 0, source, new TerminalImageEncoder.Scratch());
        assertEquals('▏', frame.glyph(0, 0));
        assertEquals(copper, frame.color(0, 0));
        assertEquals(dark, frame.background(0, 0));
    }

    @Test void cachedTilesMatchFreshEncodingAfterAPulseAndReturnToRest() {
        var cache = new TerminalImageEncoder.Cache(SplashAnimation.Variant.SYNAPSE_ROTOR_UNICODE, 1, 1);
        var scratch = new TerminalImageEncoder.Scratch();
        var samples = new int[TerminalImageEncoder.SAMPLES];
        for (int color : new int[]{0x542b1a, 0xffd66f, 0xffd66f, 0x542b1a}) {
            Arrays.fill(samples, 0x090d10);
            for (int y = 0; y < 16; y++) samples[y * 8] = color;
            var cached = new SplashAnimation.Frame(1, 1); var fresh = new SplashAnimation.Frame(1, 1);
            cache.cell(cached, 0, 0, 0, samples, scratch);
            TerminalImageEncoder.cell(fresh, 0, 0, samples, scratch);
            assertEquals(fresh.glyph(0, 0), cached.glyph(0, 0));
            assertEquals(fresh.color(0, 0), cached.color(0, 0));
            assertEquals(fresh.background(0, 0), cached.background(0, 0));
        }
    }

    @Test void passingImpulseLightsTheExistingWireWithoutChangingItsGlyphOrEmptyBackground() {
        int dark = 0x090d10, copper = 0xcb6d37;
        var source = new int[TerminalImageEncoder.SAMPLES]; Arrays.fill(source, dark);
        var conductor = new float[source.length]; var impulse = new float[source.length];
        for (int y = 0; y < 16; y++) {
            source[y * 8] = copper; conductor[y * 8] = 1; impulse[y * 8] = .8f;
        }
        var cache = new TerminalImageEncoder.Cache(SplashAnimation.Variant.SYNAPSE_ROTOR_UNICODE, 1, 1);
        var frame = new SplashAnimation.Frame(1, 1); var scratch = new TerminalImageEncoder.Scratch();
        cache.cell(frame, 0, 0, 0, source, scratch);
        TerminalImageEncoder.highlight(frame, 0, 0, conductor, impulse, 0xffd66f);
        assertEquals('▏', frame.glyph(0, 0), "The pulse must follow the existing wire glyph");
        assertNotEquals(copper, frame.color(0, 0), "The wire itself must visibly light up");
        assertEquals(dark, frame.background(0, 0), "The empty part of a terminal cell must not glow");
        cache.cell(frame, 0, 0, 0, source, scratch);
        assertEquals(copper, frame.color(0, 0), "A cached cell must return cleanly to its unlit state");
    }

    @Test void aSmallSignalCannotRecolorAnUnrelatedBroadMetalSurface() {
        var frame = new SplashAnimation.Frame(1, 1);
        frame.cell(0, 0, ' ', 0x9b7641, 0x9b7641);
        var conductor = new float[TerminalImageEncoder.SAMPLES]; var impulse = new float[conductor.length];
        for (int y = 0; y < 16; y++) { conductor[y * 8] = 1; impulse[y * 8] = 1; }
        TerminalImageEncoder.highlight(frame, 0, 0, conductor, impulse, 0xffd66f);
        assertEquals(0x9b7641, frame.background(0, 0), "An impulse at the edge must not flash the whole metal panel");
    }
}
