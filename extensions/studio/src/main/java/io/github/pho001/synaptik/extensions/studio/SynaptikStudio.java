package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.io.PrintStream;

/** Parses launch options and selects the command-line or interactive frontend. */
public final class SynaptikStudio {
    private SynaptikStudio() {}

    public static void main(String[] args) {
        int code = launch(args, System.out, System.err);
        if (code != 0) System.exit(code);
    }

    static int launch(String[] args, PrintStream output, PrintStream error) {
        if (args.length == 1 && (args[0].equals("--help") || args[0].equals("help"))) {
            output.print(CliOptions.HELP);
            return 0;
        }
        if (args.length > 0 && args[0].equals("splash")) {
            SplashAnimation.Variant variant;
            try {
                if (args.length > 2) throw new IllegalArgumentException("Usage: splash [brain|g1|g1-dense|brain-unicode|brain-unicode-detail|induction-engraving-unicode|induction-copper-unicode|g1-unicode|g1-unicode-sharp|g1-unicode-detail|brain-unicode-chip|brain-unicode-hardware|synapse-rotor-unicode|synapse-memory-unicode|synapse-bank-unicode]");
                variant = args.length == 1 ? SplashAnimation.Variant.G1 : SplashAnimation.Variant.parse(args[1]);
            } catch (IllegalArgumentException failure) { error.println(failure.getMessage()); return 2; }
            try (TuiConsole console = TuiConsole.open(error)) {
                return SplashScreen.show(console, variant);
            } catch (RuntimeException failure) {
                error.println(TuiView.diagnostic(failure));
                return 1;
            }
        }
        CliOptions options;
        try { options = args.length == 0 ? null : CliOptions.parse(args); }
        catch (IllegalArgumentException failure) { error.println(TuiView.diagnostic(failure)); return 2; }
        if (options != null && (options.headless() || options.command().equals("predict"))) {
            return HeadlessRunner.run(options, output, error);
        }
        try (TuiConsole console = TuiConsole.open(error)) {
            if (!SplashScreen.startup(console)) return 0;
            return new TuiApplication(console).run(options);
        } catch (TuiScreens.Interrupted interrupted) {
            return 130;
        } catch (IOException | RuntimeException failure) {
            error.println(TuiView.diagnostic(failure));
            return 1;
        } finally {
            MermaidRenderer.close();
        }
    }

}
