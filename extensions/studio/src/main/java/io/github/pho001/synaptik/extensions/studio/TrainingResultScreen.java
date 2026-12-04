package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

/** Accepting a result changes the active artifact; viewing or deferring it never does. */
final class TrainingResultScreen {
    enum Decision { USE, SAVE, EXPORT, LATER, DISCARD }
    private TrainingResultScreen() {}
    static Decision show(TuiConsole console, RunCheckpoint result, Path origin, Path active, Path saved,
                         boolean inExperiment) throws IOException {
        var actions = new java.util.ArrayList<InspectorContent.Item>();
        actions.add(new InspectorContent.Action("use", inExperiment ? "Use result in experiment"
                : saved == null ? "Save and use training snapshot" : "Use saved training snapshot", TuiTheme.Role.TRAINING_SNAPSHOT));
        if (saved == null) actions.add(new InspectorContent.Action("save", "Save result"));
        actions.add(new InspectorContent.Action("export", "Export copy…"));
        actions.add(new InspectorContent.Action("later", "Back to training results / decide later"));
        actions.add(new InspectorContent.Action("discard", "Discard unapplied training result"));
        var content = new InspectorContent.Builder().section("Actions", actions)
                .section("Training result", List.of(new InspectorContent.Field("Completed epochs", SnapshotFiles.epochs(result) + " / " + result.options().epochs()),
                        new InspectorContent.Field("Run source", String.valueOf(origin)),
                        new InspectorContent.Field("Active model / snapshot", active == null ? "No artifact selected" : active.toString()),
                        new InspectorContent.Field("Saved result", saved == null ? "Not saved; the result is retained until you decide" : saved.toString()),
                        new InspectorContent.Note("Use switches the active model and next Resume to this result. The completed training report stays unchanged."),
                        new InspectorContent.Note("Saving during training leaves the active artifact unchanged. Previously saved files are kept."))).build();
        var view = new ContentView(); boolean first = true;
        for (;;) {
            var size = console.size();
            if (first) { view.selectAction(content, "use", size.getColumns() - 1); first = false; }
            console.render(view.frame("TRAINING FINISHED / choose active snapshot", "", content,
                    TuiShortcuts.of("Enter select", "Up/Down choose", "Esc decide later"), "The loaded model stays unchanged until you use the result", size.getColumns(), size.getRows()), null);
            var key = TuiScreens.read(console, 100); if (TuiScreens.back(key)) return Decision.LATER;
            String action = view.handle(key, content, Math.max(0, size.getColumns() - 1), Math.max(0, size.getRows() - 3));
            if (action == null) continue;
            if (action.equals("use")) return Decision.USE;
            if (action.equals("save")) return Decision.SAVE;
            if (action.equals("export")) return Decision.EXPORT;
            if (action.equals("later")) return Decision.LATER;
            var choice = TuiScreens.choose(console, "Discard the unapplied result? Saved files and the training report are kept.",
                    List.of("Keep result", "Discard result and keep the active model"), value -> value);
            if ("Discard result and keep the active model".equals(choice)) return Decision.DISCARD;
        }
    }
}
