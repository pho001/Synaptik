package io.github.pho001.synaptik.extensions.studio;

import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class TuiInteractionTest {
    @Test void horizontalWindowsPreserveCellBoundariesAndAttachedCombiningMarks() {
        assertEquals(" B", TuiView.window("A界B", 2, 2));
        assertEquals("界B", TuiView.window("A界B", 1, 3));
        assertEquals("a\u0301", TuiView.window("a\u0301b", 0, 1));
        assertEquals("b", TuiView.window("a\u0301b", 1, 1));
        assertEquals("😀", TuiView.window("x😀y", 1, 2));
        assertFalse(TuiView.window("bad\033[2J\rname\u202e", 0, 100).contains("\033"));
        assertFalse(TuiView.window("bad\033[2J\rname\u202e", 0, 100).contains("\u202e"));
    }

    @Test void terminalCanReachRowsBeyondTheOldDashboardLimit() {
        var viewport = new TuiViewport();
        viewport.handle(key(TuiConsole.Kind.END), 20_000, 20);
        List<String> rows = java.util.stream.IntStream.range(0, 20_000).mapToObj(i -> "state-" + i).toList();
        assertTrue(TuiView.page(rows, TuiShortcuts.of("Esc back"), "", viewport.top(), viewport.left(), 80, 22)
                .lines().stream().anyMatch(line -> line.toString().stripTrailing().equals("state-19999")));
        viewport.handle(key(TuiConsole.Kind.RIGHT), 20_000, 20);
        viewport.handle(key(TuiConsole.Kind.HOME), 20_000, 20);
        assertEquals(0, viewport.top());
        assertEquals(0, viewport.left());
    }

    @Test void lineEditingMovesAndDeletesWholeUnicodeCodePoints() {
        LineEditor editor = new LineEditor("A😀B");
        editor.handle(key(TuiConsole.Kind.LEFT));
        editor.handle(key(TuiConsole.Kind.BACKSPACE));
        assertEquals("AB", editor.value());
        editor.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, 'x'));
        assertEquals("AxB", editor.value());
        editor.handle(key(TuiConsole.Kind.HOME));
        editor.handle(key(TuiConsole.Kind.DELETE));
        assertEquals("xB", editor.value());
        editor.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, 21));
        assertEquals("", editor.value());
    }

    @Test void contextFormsDoNotLeakHiddenSamplerSettingsIntoPipelineRequests() {
        TuiForm form = new TuiForm("train");
        focus(form, "model"); form.selectedValue("model");
        focus(form, "seed"); form.selectedValue("42");
        focus(form, "shuffle"); form.handle(new TuiConsole.Key(TuiConsole.Kind.CHARACTER, ' '));
        focus(form, "pipeline"); form.selectedValue("pipeline.properties");
        CliOptions pipeline = form.options();
        assertEquals(Path.of("pipeline.properties"), pipeline.pipeline());
        assertNull(pipeline.data());
        assertEquals(0, pipeline.seed());
        assertFalse(pipeline.shuffle());
        form.selectedValue("");
        focus(form, "data"); form.selectedValue("batches");
        CliOptions batches = form.options();
        assertNull(batches.pipeline());
        assertEquals(42, batches.seed());
        assertTrue(batches.shuffle());
    }

    @Test void boundedReadAndResumeCommandsRejectAmbiguousOrUnsafeRequests() {
        for (String[] args : List.of(
                new String[]{"inspect", "--model", "m", "--run", "r"},
                new String[]{"inspect", "--model", "m", "--index", "1"},
                new String[]{"inspect", "--model", "m", "--state", "w", "--index", "0", "--offset", "0"},
                new String[]{"inspect", "--model", "m", "--state", "w", "--region", "inference"},
                new String[]{"inspect", "--model", "m", "--limit", "257"},
                new String[]{"inspect", "--model", "m", "--offset", "-1"},
                new String[]{"inspect", "--model", "m", "--dtype", "unknown"},
                new String[]{"preview", "--data", "d", "--pipeline", "p"},
                new String[]{"preview", "--data", "d", "--run", "r", "--shuffle"},
                new String[]{"check", "--run", "r", "--data", "d", "--epochs", "2"}))
            assertThrows(IllegalArgumentException.class, () -> CliOptions.parse(args));
    }

    private static TuiConsole.Key key(TuiConsole.Kind kind) { return new TuiConsole.Key(kind, 0); }
    private static void focus(TuiForm form, String name) {
        for (int i = 0; i < 64; i++) {
            if (form.selectedName().equals(name)) return;
            form.handle(key(TuiConsole.Kind.TAB));
        }
        fail("Field is not reachable: " + name);
    }
}
