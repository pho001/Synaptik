package io.github.pho001.synaptik.extensions.studio;

import java.util.List;
import org.junit.jupiter.api.Test;
import static io.github.pho001.synaptik.extensions.studio.InspectorContent.*;
import static org.junit.jupiter.api.Assertions.*;

class ContentViewTest {
    @Test void filteringRevealsMatchingSectionsAndRestoresTheirPreviousFoldState() {
        var content = new Builder().section("Sources", List.of(new Field("Training", "/data/training.synbatches")))
                .section("Device", List.of(new Field("Backend", "cpu"))).build();
        var view = new ContentView();
        assertFalse(view.navigationLeft(content, 80), "Left must collapse an expanded section before leaving it");
        view.handle(key(TuiConsole.Kind.ENTER), content, 80, 12);
        assertTrue(view.navigationLeft(content, 80));
        assertFalse(text(view.lines(content, 80, 12)).contains("training.synbatches"));
        view.search("training");
        assertTrue(text(view.lines(content, 80, 12)).contains("Sources"));
        assertTrue(text(view.lines(content, 80, 12)).contains("training.synbatches"));
        assertFalse(text(view.lines(content, 80, 12)).contains("Backend"));
        view.search("");
        assertFalse(text(view.lines(content, 80, 12)).contains("training.synbatches"));
    }

    @Test void aSelectedActionSurvivesLiveValuesResizingAndReturnsOnlyOnExplicitActivation() {
        var view = new ContentView();
        var before = page("0", "short");
        view.selectAction(before, "save", 100);
        assertNull(view.handle(key(TuiConsole.Kind.TIMEOUT), before, 100, 6));
        var after = page("123", "long/".repeat(25));
        var frame = view.lines(after, 24, 6);
        assertTrue(text(frame).contains("Save checkpoint"));
        assertEquals("save", view.handle(key(TuiConsole.Kind.ENTER), after, 24, 6));
    }

    @Test void pagingThroughAPlotDoesNotJumpToTheNextSectionOrActivateOffscreenActions() {
        var view = new ContentView();
        var content = new Builder().section("Actions", List.of(new Action("save", "Save checkpoint")))
                .section("Loss", List.of(new Block(java.util.stream.IntStream.range(0, 40).mapToObj(i -> "plot row " + i).toList())))
                .section("Sources", List.of(new Field("Training", "file"))).build();
        view.selectAction(content, "save", 80);
        view.lines(content, 80, 6);
        view.handle(key(TuiConsole.Kind.PAGE_DOWN), content, 80, 6);
        assertTrue(text(view.lines(content, 80, 6)).contains("plot row"));
        assertNull(view.handle(key(TuiConsole.Kind.ENTER), content, 80, 6));
    }

    @Test void tablesRetainLongPathsAndExactInt64ValuesInNarrowTerminals() {
        String path = "/dataset/" + "long-directory/".repeat(10) + "samples.synbatch";
        var content = new Builder().section("Values", List.of(new Table(List.of("File", "Value"),
                List.of(List.of(path, "9007199254740993"))))).build();
        String rendered = text(new ContentView().lines(content, 30, 100));
        assertTrue(rendered.replaceAll("\\s+", "").contains(path));
        assertTrue(rendered.contains("9007199254740993"));
        for (var line : new ContentView().lines(content, 1, 100)) assertTrue(line.columnLength() <= 1);
    }

    private static InspectorContent page(String count, String path) {
        return new Builder().section("Progress", List.of(new Field("Completed", count), new Field("Source", path)))
                .section("Actions", List.of(new Action("save", "Save checkpoint"))).build();
    }
    private static TuiConsole.Key key(TuiConsole.Kind kind) { return new TuiConsole.Key(kind, 0); }
    private static String text(List<org.jline.utils.AttributedString> lines) { return String.join("\n", lines.stream().map(Object::toString).toList()); }
}
