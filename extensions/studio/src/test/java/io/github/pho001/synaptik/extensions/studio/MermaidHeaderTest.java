package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.util.ArrayList;
import java.util.List;
import org.jline.terminal.Size;
import org.jline.utils.AttributedCharSequence;
import org.jline.utils.AttributedString;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class MermaidHeaderTest {
    @Test void headerFillsEveryInteriorCellAndLeavesBordersAndOutsideCellsUnfilled() {
        var previous = TuiTheme.current();
        try {
            for (var theme : TuiTheme.Preset.values()) {
                TuiTheme.select(theme);
                for (boolean horizontal : List.of(false, true)) {
                    var canvas = canvas(horizontal);
                    for (int selected : new int[]{0, 2, 4}) {
                        var box = canvas.box(4); // MaxPool2d, as in the reported screenshot.
                        var line = canvas.line(box.y() + 1, selected);
                        for (int x = box.x() + 1; x < box.right(); x++)
                            assertEquals(TuiTheme.graphHeader(MermaidCard.Kind.POOL), line.styleAt(x), "unfilled header cell " + x);
                        var border = TuiTheme.style(selected == 4 ? TuiTheme.Role.ACCENT : TuiTheme.Role.BORDER);
                        assertEquals(border, line.styleAt(box.x()));
                        assertEquals(border, line.styleAt(box.right()));
                        if (box.x() > 0) assertNotEquals(TuiTheme.graphHeader(MermaidCard.Kind.POOL), line.styleAt(box.x() - 1));
                        if (box.right() + 1 < line.length()) assertNotEquals(TuiTheme.graphHeader(MermaidCard.Kind.POOL), line.styleAt(box.right() + 1));
                    }
                }
            }
        } finally { TuiTheme.select(previous); }
    }

    @Test void screenMarginPanningAndStudioPanelsPreserveHeaderColorsAllTheWayToAnsi() {
        var previous = TuiTheme.current();
        try {
            for (var theme : TuiTheme.Preset.values()) {
                TuiTheme.select(theme);
                var canvas = canvas(false);
                var box = canvas.box(4);
                for (int selected : new int[]{2, 4}) for (int left : new int[]{0, box.x(), box.x() + 3, box.right() - 2}) {
                    int width = 50;
                    var original = canvas.line(box.y() + 1, selected).columnSubSequence(left, left + width);
                    var row = MermaidScreen.diagramLine(canvas, box.y() + 1, selected, left, width);
                    assertEquals(original.toString(), row.toString().substring(2));
                    var workspace = new StudioWorkspace(new TuiNavigation());
                    var child = new TuiFrame(List.of(row, TuiTheme.EMPTY, TuiTheme.EMPTY), TuiShortcuts.of("Tab select"), "Diagram");
                    var physical = Size.of(150, 32);
                    var inner = StudioLayout.of(150, 32).content().inner();
                    var rendered = workspace.render(child, null, physical).frame().lines().get(inner.y());
                    for (int colors : new int[]{8, 16, 256, AttributedCharSequence.TRUE_COLORS}) {
                        var expected = AttributedString.fromAnsi(TuiTheme.ansi(original, colors));
                        var actual = AttributedString.fromAnsi(TuiTheme.ansi(rendered, colors));
                        for (int x = 0; x < original.length(); x++)
                            assertEquals(expected.styleAt(x), actual.styleAt(inner.x() + 2 + x),
                                    "screen composition overwrote diagram colors at " + x);
                    }
                }
            }
        } finally { TuiTheme.select(previous); }
    }

    @Test void titleForegroundColorsDistinguishLayerCategoriesInDarkAndLightThemes() {
        var previous = TuiTheme.current();
        try {
            for (var theme : List.of(TuiTheme.Preset.MIDNIGHT, TuiTheme.Preset.GRAPHITE, TuiTheme.Preset.PAPER)) {
                TuiTheme.select(theme);
                var foregrounds = new ArrayList<Long>();
                for (var kind : MermaidCard.Kind.values()) foregrounds.add(TuiTheme.graphHeader(kind).backgroundOff().getStyle());
                assertEquals(MermaidCard.Kind.values().length, foregrounds.stream().distinct().count());
            }
        } finally { TuiTheme.select(previous); }
    }

    private static MermaidCanvas canvas(boolean horizontal) {
        var model = Model.builder().input(DataType.FLOAT32, 100, 1, 28, 28).conv2d(16, 3, 3).relu().maxPool2d(2, 2).build();
        return MermaidRenderer.render(NnDiagrams.of(model.structure(), false, model.schema()), horizontal);
    }
}
