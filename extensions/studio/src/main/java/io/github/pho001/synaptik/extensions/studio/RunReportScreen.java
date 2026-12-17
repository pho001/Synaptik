package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.util.List;

/** Browses a detached final report. Starting another workflow always goes through configuration. */
final class RunReportScreen {
    @FunctionalInterface interface Configure { void open(RunWorkspace report, boolean restore) throws IOException; }
    @FunctionalInterface interface Output { void open(RunWorkspace report) throws IOException; }
    private final TuiConsole console;
    private final RunWorkspace report;
    private final Configure configure;
    private final Output output;
    private String notice = "Final report | native resources are closed";

    RunReportScreen(TuiConsole console, RunWorkspace report, Configure configure, Output output) {
        this.console = console; this.report = report; this.configure = configure; this.output = output;
        if (!report.view().done()) throw new IllegalArgumentException("A final report requires a closed owner");
    }
    void show() throws IOException {
        var previousDetails = console.setDetails(new StudioWorkspace.Details(() -> report.details(false)));
        var previous = console.setActions(this::actions);
        try {
            for (;;) {
                var size = console.size();
                console.render(report.frame(size.getColumns(), size.getRows(), false, notice), null);
                var key = TuiScreens.read(console, 100);
                if (TuiScreens.back(key)) return;
                if (key.kind() == TuiConsole.Kind.CHARACTER && key.character() == '/') {
                    var query = TuiScreens.prompt(console, "Find in " + report.tab() + " (empty clears)", report.query(), false);
                    if (query != null) report.search(query);
                } else if (key.kind() == TuiConsole.Kind.CHARACTER && "rnvw".indexOf(key.character()) >= 0) perform((char) key.character());
                else report.handle(key, RunWorkspace.contentHeight(size.getRows()), Math.max(0, size.getColumns() - 1));
            }
        } finally { console.setActions(previous); console.setDetails(previousDetails); }
    }
    private void actions() throws IOException {
        var labels = new java.util.ArrayList<>(report.prediction() ? List.of("Preview saved predictions", "Configure another prediction")
                : List.of("Restore a saved run checkpoint", "Configure a new training run"));
        if (!report.prediction() && report.savedSnapshot() != null) labels.add("Save snapshot copy (.synmodel)");
        String chosen = TuiScreens.choose(console, "FINAL REPORT ACTIONS", labels, value -> value);
        if (chosen != null) perform(labels.indexOf(chosen) == 2 ? 'w' : chosen.equals(labels.get(1)) ? 'n' : report.prediction() ? 'v' : 'r');
    }
    private void perform(char action) throws IOException {
        try {
            if (action == 'n') configure.open(report, false);
            else if (action == 'r' && !report.prediction()) configure.open(report, true);
            else if (action == 'w' && !report.prediction()) {
                var source = report.savedSnapshot();
                var destination = SavedCheckpoint.promptCopy(console, report);
                if (destination != null) {
                    report.update(report.view().withSnapshotCopy(source, destination));
                    notice = report.view().notice();
                }
            }
            else if (action == 'v' && report.prediction()) {
                if (!report.outputReady()) notice = "No successfully completed output was confirmed for this prediction";
                else output.open(report);
            }
        } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
        catch (IOException | RuntimeException failure) { notice = "Error: " + TuiView.diagnostic(failure); }
    }
}
