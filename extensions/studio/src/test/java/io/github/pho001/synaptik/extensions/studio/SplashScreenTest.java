package io.github.pho001.synaptik.extensions.studio;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.PipedInputStream;
import java.io.PipedOutputStream;
import java.nio.charset.StandardCharsets;
import java.util.List;
import java.util.concurrent.atomic.AtomicLong;
import org.jline.terminal.Size;
import org.jline.terminal.impl.ExternalTerminal;
import org.jline.utils.AttributedString;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.Timeout;
import static org.junit.jupiter.api.Assertions.*;

@Timeout(10)
class SplashScreenTest {
    @Test void bothStartupLogosFinishAutomaticallyAndHandTheSameTerminalToTheMenu() throws Exception {
        for (var variant : List.of(SplashAnimation.Variant.BRAIN_UNICODE, SplashAnimation.Variant.G1_UNICODE_SHARP)) {
            try (var io = new TerminalIo()) {
                var clock = new AtomicLong();
                assertTrue(SplashScreen.startup(io.console, variant,
                        () -> clock.getAndAdd(800_000_000)));
                assertTrue(io.output().contains("key continue"));
                io.send("qy");
                assertEquals(0, new TuiApplication(io.console, (options, confirm) -> {
                    throw new AssertionError("Startup and the home menu must not create a numerical owner");
                }).run(null));
                assertTrue(io.output().contains("EXPERIMENT / Overview"));
            }
        }
    }

    @Test void skippingConsumesOnlyTheSkipKey() throws Exception {
        for (String skip : List.of(" ", "\r", "\033OP")) {
            try (var io = new TerminalIo()) {
                io.send(skip + "q");
                assertTrue(SplashScreen.startup(io.console, SplashAnimation.Variant.BRAIN_UNICODE, () -> 0));
                var next = io.console.readKey(1_000);
                assertEquals(TuiConsole.Kind.CHARACTER, next.kind());
                assertEquals('q', next.character());
            }
        }
    }

    @Test void controlCInterruptsStartupInsteadOfOpeningTheMenu() throws Exception {
        try (var io = new TerminalIo()) {
            io.send("\003");
            assertThrows(TuiScreens.Interrupted.class,
                    () -> SplashScreen.startup(io.console, SplashAnimation.Variant.G1_UNICODE_SHARP, () -> 0));
        }
    }

    @Test void endOfInputStopsStartupWithoutOpeningTheMenu() throws Exception {
        try (var io = new TerminalIo()) {
            io.keys.close();
            assertFalse(SplashScreen.startup(io.console, SplashAnimation.Variant.G1_UNICODE_SHARP, () -> 0));
        }
    }

    private static final class TerminalIo implements AutoCloseable {
        private final PipedOutputStream keys = new PipedOutputStream();
        private final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        private final TuiConsole console;

        TerminalIo() throws IOException {
            var terminal = new ExternalTerminal("splash-startup-test", "xterm-256color",
                    new PipedInputStream(keys), bytes, StandardCharsets.UTF_8);
            terminal.setSize(Size.of(129, 49));
            console = TuiConsole.acquire(terminal);
        }

        void send(String value) throws IOException {
            keys.write(value.getBytes(StandardCharsets.UTF_8));
            keys.flush();
        }

        String output() { return AttributedString.fromAnsi(bytes.toString(StandardCharsets.UTF_8)).toString(); }

        @Override public void close() throws IOException {
            console.close();
            keys.close();
        }
    }
}
