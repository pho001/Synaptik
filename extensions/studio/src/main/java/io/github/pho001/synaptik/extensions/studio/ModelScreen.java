package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.StateSlice;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import java.io.IOException;
import java.util.concurrent.CompletableFuture;
import java.util.function.IntConsumer;
import java.util.function.Consumer;

/** Tabbed model interaction. State values still use an explicit bounded saved/live reader. */
final class ModelScreen {
    @FunctionalInterface interface Open { ModelInspector open(ModelInspector current) throws IOException; }
    private final TuiConsole console;
    private final TuiScreens.StateReader liveReader;
    private final String source;
    private final Open opener;
    private final Open actions;
    private ModelInspector inspector;
    private ModelInspector pending;

    ModelScreen(TuiConsole console, ModelInspector inspector, TuiScreens.StateReader liveReader,
                String source, Open opener, Open actions) {
        this.console = console; this.inspector = inspector; this.liveReader = liveReader;
        this.source = source; this.opener = opener; this.actions = actions;
    }

    ModelInspector current() { return inspector; }

    ModelInspector show() throws IOException { return show(null, null); }

    ModelInspector show(IntConsumer editInput, Consumer<ModelStructure> editModel) throws IOException {
        var previousDetails = console.setDetails(new StudioWorkspace.Details(() -> inspector.details()));
        TuiConsole.Actions previousActions = null;
        if (actions != null) previousActions = console.setActions(() -> {
            var replacement = actions.open(inspector);
            // Child value/diagram views keep their original document until they return.
            if (replacement != null && replacement != inspector) pending = replacement;
        });
        String notice = "";
        try {
            for (;;) {
                if (pending != null) { inspector = pending; pending = null; }
                openInitialRequest();
                if (inspector.tab() == ModelInspector.Tab.DIAGRAM) {
                    if (inspector.diagram == null) inspector.diagram = MermaidScreen.model(console, inspector.document(), reader(), source);
                    if (inspector.diagram == null) inspector.tab(ModelInspector.Tab.STRUCTURE);
                    else {
                        var inputEditor = inspector.document().model().program().source().isEmpty() ? editInput : null;
                        if (!inspector.diagram.showModel(inspector, inputEditor, editModel)) return inspector;
                    }
                    continue;
                }
                var size = console.size();
                if (!inspector.actionNotice.isEmpty()) {
                    notice = inspector.actionNotice;
                    inspector.actionNotice = "";
                }
                console.render(inspector.frame(size.getColumns(), size.getRows(), notice, opener != null), null);
                var key = TuiScreens.read(console, 100);
                if (TuiScreens.back(key)) return inspector;
                if (key.kind() != TuiConsole.Kind.TIMEOUT) notice = "";
                try {
                    if (key.kind() == TuiConsole.Kind.F2 && opener != null) {
                        var replacement = opener.open(inspector);
                        if (replacement != null) { inspector = replacement; pending = null; }
                    } else if (key.kind() == TuiConsole.Kind.ENTER) openSelection();
                    else if (key.kind() == TuiConsole.Kind.CHARACTER) {
                        switch (key.character()) {
                            case '/' -> {
                                String value = TuiScreens.prompt(console, "Find in " + inspector.tab() + " (empty clears)", inspector.query(), false);
                                if (value != null) inspector.search(value);
                            }
                            case 'd' -> { if (inspector.tab() == ModelInspector.Tab.STATE) inspector.cycleDtype(); }
                            case 'r' -> { if (inspector.tab() == ModelInspector.Tab.STATE) inspector.cycleRole(); }
                            case 's' -> linkedState();
                            case 'g' -> diagram();
                            default -> inspector.handle(key, size.getRows() - 4);
                        }
                    } else inspector.handle(key, size.getRows() - 4);
                } catch (TuiScreens.Interrupted interrupted) { throw interrupted; }
                catch (IOException | RuntimeException failure) { notice = TuiView.diagnostic(failure); }
            }
        } finally {
            console.setDetails(previousDetails);
            if (actions != null) console.setActions(previousActions);
        }
    }

    private void openInitialRequest() throws IOException {
        if (!inspector.takeInitialRequest()) return;
        var initial = inspector.initial();
        var document = inspector.document();
        if (initial.state() != null) TuiScreens.tensor(console, document.model().state().schema().entry(initial.state()), reader(), initial, source);
        else if (initial.region() != null || initial.node() >= 0) {
            var region = TuiScreens.findRegion(document, initial.region() == null ? "inference" : initial.region());
            if (initial.node() >= 0) TuiScreens.text(console, region.path() + " / node " + initial.node(), document.nodeDetails(region, initial.node()));
            else TuiScreens.region(console, document, region, reader(), source);
        }
    }
    private void openSelection() throws IOException {
        switch (inspector.tab()) {
            case STRUCTURE -> {
                if (inspector.tree() != null && !inspector.tree().visibleNodes().isEmpty())
                    TuiScreens.structureDetails(console, inspector.tree(), inspector.document(), reader(), source);
            }
            case STATE -> {
                var entry = inspector.selectedState();
                if (entry != null) TuiScreens.tensor(console, entry, reader(), ViewOptions.defaults(), source);
            }
            case GRAPHS -> {
                var region = inspector.selectedGraph();
                if (region != null) TuiScreens.region(console, inspector.document(), region, reader(), source);
            }
            case IO, SUMMARY -> inspector.handle(new TuiConsole.Key(TuiConsole.Kind.ENTER, 0), console.size().getRows() - 4);
            default -> { }
        }
    }
    private void linkedState() throws IOException {
        if (inspector.tab() != ModelInspector.Tab.STRUCTURE || inspector.tree() == null || inspector.tree().visibleNodes().isEmpty()) return;
        var entries = inspector.tree().selectedStates(inspector.document().model().state().schema());
        StateEntry selected = TuiScreens.choose(console, "Referenced canonical state / Enter requests values", entries,
                entry -> entry.name() + " | " + entry.role() + " | " + entry.descriptor());
        if (selected != null) TuiScreens.tensor(console, selected, reader(), ViewOptions.defaults(), source);
    }
    private void diagram() throws IOException {
        var reader = reader();
        if (inspector.tab() == ModelInspector.Tab.STRUCTURE) {
            if (inspector.tree() != null && inspector.tree().canOpenDiagram())
                MermaidScreen.nn(console, inspector.document(), reader, source, inspector.tree().selectedStructure());
        } else if (inspector.tab() == ModelInspector.Tab.GRAPHS && inspector.selectedGraph() != null)
            MermaidScreen.ir(console, inspector.document(), reader, source, inspector.selectedGraph());
        else MermaidScreen.choose(console, inspector.document(), reader, source);
    }
    private TuiScreens.StateReader reader() {
        if (liveReader != null) return liveReader;
        var document = inspector.document();
        return (name, offset, count) -> CompletableFuture.completedFuture(StateSlice.from(document.model().state(), name, offset, count));
    }
}
