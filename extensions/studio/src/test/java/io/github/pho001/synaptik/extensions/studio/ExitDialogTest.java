package io.github.pho001.synaptik.extensions.studio;

import java.util.List;
import org.jline.utils.AttributedString;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class ExitDialogTest {
    @Test void selectionDefaultsToCancelAndCanBeChangedWithArrowsOrTab() {
        assertEquals(ExitDialog.Decision.CANCEL, new ExitDialog().handle(key(TuiConsole.Kind.ENTER)));
        for (var choose : List.of(TuiConsole.Kind.TAB, TuiConsole.Kind.BACK_TAB,
                TuiConsole.Kind.RIGHT, TuiConsole.Kind.DOWN)) {
            var dialog = new ExitDialog();
            assertEquals(ExitDialog.Decision.PENDING, dialog.handle(key(choose)));
            assertEquals(ExitDialog.Decision.QUIT, dialog.handle(key(TuiConsole.Kind.ENTER)));
            dialog.handle(key(TuiConsole.Kind.LEFT));
            assertEquals(ExitDialog.Decision.CANCEL, dialog.handle(key(TuiConsole.Kind.ENTER)));
        }
        for (int cancel : new int[] {'n', 'N', 'q'})
            assertEquals(ExitDialog.Decision.CANCEL, new ExitDialog().handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, cancel)));
        assertEquals(ExitDialog.Decision.QUIT,
                new ExitDialog().handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, 'Y')));
    }

    @Test void modalFitsEveryViewportAndKeepsTheBackgroundOutsideItsBounds() {
        var background = new TuiFrame(List.of(new AttributedString("background")), TuiShortcuts.of(), "Home");
        var dialog = new ExitDialog();
        for (int columns : new int[] {0, 1, 2, 18, 30, 52, 100, 160}) {
            for (int rows : new int[] {0, 1, 2, 3, 7, 8, 24, 50}) {
                var frame = dialog.frame(background, columns, rows);
                assertEquals(rows, frame.lines().size());
                for (var line : frame.lines()) assertTrue(line.columnLength() <= Math.max(0, columns - 1));
            }
        }
        var frame = dialog.frame(background, 100, 24);
        assertTrue(frame.lines().getFirst().toString().startsWith("background"));
        assertTrue(frame.lines().stream().anyMatch(line -> line.toString().contains("Quit application?")));
        assertTrue(frame.lines().stream().anyMatch(line -> line.toString().contains("[ Cancel ]")));
        dialog.handle(key(TuiConsole.Kind.TAB));
        assertTrue(dialog.frame(background, 100, 24).lines().stream()
                .anyMatch(line -> line.toString().contains("[ Quit ]")));
    }

    private static TuiConsole.Key key(TuiConsole.Kind kind) { return new TuiConsole.Key(kind, 0); }
}
