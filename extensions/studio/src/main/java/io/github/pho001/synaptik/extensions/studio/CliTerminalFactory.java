package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.io.PrintStream;
import org.jline.terminal.Terminal;
import org.jline.terminal.TerminalBuilder;
import org.jline.terminal.spi.SystemStream;
import org.jline.terminal.spi.TerminalProvider;
import org.jline.utils.InfoCmp.Capability;
import org.jline.utils.OSUtils;

final class CliTerminalFactory {
    private CliTerminalFactory() {}

    static Terminal openTui(PrintStream error) throws IOException {
        if (error != System.err || OSUtils.IS_WINDOWS || "dumb".equalsIgnoreCase(System.getenv("TERM"))) {
            throw new IOException("Interactive terminal unavailable; use --headless");
        }
        TerminalProvider provider = TerminalProvider.load("ffm");
        String input = provider.systemStreamName(SystemStream.Input);
        if (input == null || !input.equals(provider.systemStreamName(SystemStream.Error))
                || !provider.isSystemStream(SystemStream.Input) || !provider.isSystemStream(SystemStream.Error)) {
            throw new IOException("Interactive mode requires matching stdin/stderr TTYs; use --headless");
        }
        Terminal terminal = TerminalBuilder.builder().name("Synaptik").system(true)
                .provider("ffm").systemOutput(TerminalBuilder.SystemOutput.SysErr)
                .dumb(false).nativeSignals(true).graphemeCluster(false).build();
        try {
            for (Capability capability : new Capability[] {Capability.enter_ca_mode, Capability.exit_ca_mode,
                    Capability.cursor_address, Capability.clr_eol, Capability.cursor_invisible, Capability.cursor_normal}) {
                if (terminal.getStringCapability(capability) == null) {
                    throw new IOException("Terminal lacks screen capabilities; use --headless");
                }
            }
            return terminal;
        } catch (IOException | RuntimeException | Error failure) {
            try { terminal.close(); } catch (Throwable cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }
}
