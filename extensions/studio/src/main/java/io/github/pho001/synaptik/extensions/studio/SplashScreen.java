package io.github.pho001.synaptik.extensions.studio;

import java.util.ArrayList;
import java.util.concurrent.ThreadLocalRandom;
import java.util.function.LongSupplier;
import org.jline.utils.AttributedString;
import org.jline.utils.AttributedStringBuilder;
import org.jline.utils.AttributedStyle;

/** Startup animation and explicit preview, sharing the application's owned terminal. */
final class SplashScreen {
    static final long STARTUP_MILLIS = 3_200;
    private static final TuiShortcuts KEYS = TuiShortcuts.of("Space pause/play", "Tab switch logo", "Esc/q close");
    private static final TuiShortcuts STARTUP_KEYS = TuiShortcuts.of("Any key continue", "Ctrl-C quit");

    private SplashScreen() {}

    /** The two Unicode logos are the default; ASCII renderings remain available in the preview. */
    static boolean startup(TuiConsole console) {
        var variant = ThreadLocalRandom.current().nextBoolean()
                ? SplashAnimation.Variant.BRAIN_UNICODE : SplashAnimation.Variant.G1_UNICODE_SHARP;
        return startup(console, variant, System::nanoTime);
    }

    /** @return false on EOF; Ctrl-C uses the same interruption path as Studio. */
    static boolean startup(TuiConsole console, SplashAnimation.Variant variant, LongSupplier clock) {
        long started = clock.getAsLong();
        for (;;) {
            long elapsed = Math.max(0, (clock.getAsLong() - started) / 1_000_000);
            if (elapsed >= STARTUP_MILLIS) return true;
            render(console, variant, elapsed, STARTUP_KEYS);
            var key = console.readKey(Math.min(80, STARTUP_MILLIS - elapsed), false);
            if (console.interruptionRequested() || key.kind() == TuiConsole.Kind.INTERRUPT)
                throw new TuiScreens.Interrupted();
            if (key.kind() != TuiConsole.Kind.TIMEOUT) return key.kind() != TuiConsole.Kind.EOF;
        }
    }

    static int show(TuiConsole console, SplashAnimation.Variant variant) {
        long previous = System.nanoTime(), elapsed = 0;
        boolean paused = false;
        for (;;) {
            long now = System.nanoTime();
            if (!paused) elapsed += (now - previous) / 1_000_000;
            previous = now;
            render(console, variant, elapsed, KEYS);
            var key = console.readKey(variant.induction() ? 20 : 80);
            if (key.kind() == TuiConsole.Kind.INTERRUPT) return 130;
            if (key.kind() == TuiConsole.Kind.EOF || key.kind() == TuiConsole.Kind.ESCAPE
                    || key.kind() == TuiConsole.Kind.ENTER
                    || key.kind() == TuiConsole.Kind.CHARACTER && key.character() == 'q') return 0;
            if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() == ' ') paused = !paused;
            if (key.kind() == TuiConsole.Kind.TAB || key.kind() == TuiConsole.Kind.LEFT || key.kind() == TuiConsole.Kind.RIGHT)
                variant = SplashAnimation.Variant.values()[Math.floorMod(variant.ordinal()
                        + (key.kind() == TuiConsole.Kind.LEFT ? -1 : 1), SplashAnimation.Variant.values().length)];
        }
    }

    private static void render(TuiConsole console, SplashAnimation.Variant variant, long elapsed, TuiShortcuts keys) {
        var size = console.size();
        var art = SplashAnimation.render(variant, elapsed, size.getColumns(), size.getRows());
        var lines = new ArrayList<AttributedString>();
        for (int y = 0; y < art.height(); y++) {
            var line = new AttributedStringBuilder();
            for (int x = 0; x < art.width(); x++)
                line.style(AttributedStyle.DEFAULT.backgroundRgb(art.background(x, y))
                        .foregroundRgb(art.color(x, y))).append(art.glyph(x, y));
            lines.add(line.toAttributedString());
        }
        // TuiConsole reserves the final physical row for its shortcut footer.
        lines.add(TuiTheme.EMPTY);
        console.render(new TuiFrame(lines, keys, "NEUROTIK / " + variant), null);
    }
}
