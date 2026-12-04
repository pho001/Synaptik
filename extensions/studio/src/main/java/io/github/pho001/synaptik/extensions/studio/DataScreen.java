package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;

/** Retains the last good independent preview after a cancelled or failed reload. */
final class DataScreen {
    @FunctionalInterface interface Open { DataInspector open(DataInspector current) throws IOException; }
    private final TuiConsole console;
    private final Open edit;
    private final Open refresh;
    private DataInspector inspector;

    DataScreen(TuiConsole console, DataInspector inspector, Open edit, Open refresh) {
        this.console = console; this.inspector = inspector; this.edit = edit; this.refresh = refresh;
    }
    DataInspector show() throws IOException {
        var previous = console.setDetails(new StudioWorkspace.Details(() -> inspector.details()));
        String notice = "";
        try {
            for (;;) {
                var size = console.size();
                console.render(inspector.frame(size.getColumns(), size.getRows(), notice, edit != null), null);
                var key = TuiScreens.read(console, 100);
                if (TuiScreens.back(key)) return inspector;
                if (key.kind() != TuiConsole.Kind.TIMEOUT) notice = "";
                try {
                    if (key.kind() == TuiConsole.Kind.F2 && edit != null || key.kind() == TuiConsole.Kind.F5 && refresh != null) {
                        boolean reloading = key.kind() == TuiConsole.Kind.F5;
                        var next = (reloading ? refresh : edit).open(inspector);
                        if (next != null) {
                            if (reloading) next.retainView(inspector);
                            inspector = next;
                        }
                    } else if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() == '/') {
                        String query = TuiScreens.prompt(console, "Find in " + inspector.tab() + " (empty clears)", inspector.query(), false);
                        if (query != null) inspector.search(query);
                    } else inspector.handle(key, size.getRows() - 4);
                } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
                catch (IOException | RuntimeException failure) { notice = "Error: " + TuiView.diagnostic(failure); }
            }
        } finally { console.setDetails(previous); }
    }
}
