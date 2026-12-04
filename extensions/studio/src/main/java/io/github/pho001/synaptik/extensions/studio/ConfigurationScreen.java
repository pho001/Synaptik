package io.github.pho001.synaptik.extensions.studio;

import java.io.IOException;
import java.util.List;

/** Configuration effects stay outside the editor: file dialogs, independent previews and cold checks. */
final class ConfigurationScreen {
    @FunctionalInterface interface Preview { void show(CliOptions options) throws IOException; }
    private final TuiConsole console;
    private final ConfigurationEditor editor;
    private final Preview preview;

    ConfigurationScreen(TuiConsole console, ConfigurationEditor editor, Preview preview) {
        this.console = console; this.editor = editor; this.preview = preview;
    }
    CliOptions show(String initialNotice) throws IOException {
        var previousDetails = console.setDetails(new StudioWorkspace.Details(editor::details));
        var previousActions = console.setActions(null);
        String notice = initialNotice;
        try {
            try { loadProgress(); }
            catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
            catch (IOException | RuntimeException failure) { editor.failure(failure); }
            for (;;) {
                var size = console.size();
                console.render(editor.frame(size.getColumns(), size.getRows(), notice), editor.cursor(size.getColumns(), size.getRows()));
                var key = TuiScreens.read(console, 100);
                if (key.kind() == TuiConsole.Kind.ESCAPE || key.kind() == TuiConsole.Kind.EOF) return null;
                try {
                    if (key.kind() == TuiConsole.Kind.F2) {
                        if (!editor.selectedPath()) notice = "Select a file/path field to browse; Space changes a source type";
                        else {
                            String name = editor.selectedName();
                            var path = TuiFiles.chooseField(console, editor.selectedValue(), name);
                            if (path != null) {
                                editor.selectedValue(path.toString());
                                if (name.equals("run") && (editor.form().command().equals("resume") || editor.form().command().equals("check"))) {
                                    var saved = TuiScreens.load(console, "Restore saved training configuration",
                                            () -> TrainingConfiguration.load(path));
                                    if (saved != null) editor.restoreConfiguration(saved);
                                }
                                notice = initialNotice;
                            }
                        }
                    } else if (key.kind() == TuiConsole.Kind.ENTER && editor.button()) {
                        var options = TuiScreens.load(console, "Validate workflow options", editor::options);
                        if (options != null) return options;
                    } else if (key.kind() == TuiConsole.Kind.ENTER) {
                        editor.nextField();
                    } else if (key.kind() == TuiConsole.Kind.F3 && editor.canPreview()) {
                        var options = TuiScreens.load(console, "Validate preview inputs", editor::previewOptions);
                        if (options != null) preview.show(options);
                    } else if (key.kind() == TuiConsole.Kind.F5 && editor.canCheck()) {
                        var options = TuiScreens.load(console, "Validate workflow options", editor::options);
                        if (options != null) {
                            List<String> report = TuiScreens.load(console, "Cold training preflight", () -> {
                                try (var prepared = RunPreparation.open(options)) { return prepared.summary(); }
                            });
                            if (report != null) {
                                editor.checked();
                                TuiScreens.text(console, "SETUP CHECK / no native runtime opened", report);
                                notice = "Cold setup check passed. Enter reviews/opens; training still requires confirmation after preflight.";
                            }
                        }
                    } else if (key.kind() != TuiConsole.Kind.TIMEOUT) {
                        editor.handle(key, size.getRows() - 5);
                        if (key.kind() == TuiConsole.Kind.TAB || key.kind() == TuiConsole.Kind.BACK_TAB
                                || key.kind() == TuiConsole.Kind.PAGE_UP || key.kind() == TuiConsole.Kind.PAGE_DOWN) loadProgress();
                        notice = initialNotice;
                    }
                } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
                catch (IOException | RuntimeException failure) { editor.failure(failure); }
            }
        } finally { console.setActions(previousActions); console.setDetails(previousDetails); }
    }
    private void loadProgress() throws IOException {
        var form = editor.form();
        String path = form.fieldValue("run");
        if (!form.command().equals("resume") || path.isBlank() || form.savedProgress() != null) return;
        var saved = TuiScreens.load(console, "Read saved epoch progress", () ->
                TrainingConfiguration.load(java.nio.file.Path.of(path)));
        if (saved != null) form.rememberRun(saved);
    }
}
