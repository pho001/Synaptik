package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Network;
import io.github.pho001.synaptik.extensions.workbench.NotebookDisplay.Plot;
import io.github.pho001.synaptik.extensions.workbench.NotebookSession.ParameterHint;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Component;
import java.awt.Container;
import java.awt.Dimension;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;
import javax.swing.JButton;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.SwingUtilities;
import javax.swing.text.StyleConstants;
import org.fife.ui.rsyntaxtextarea.Token;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WorkbenchTest {
    @Test void reappliesTheRequestedSplitAfterReachingAPaneMinimum() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            var notebook = new JPanel();
            notebook.setMinimumSize(new Dimension(420, 0));
            var console = new JPanel();
            console.setMinimumSize(new Dimension(300, 0));
            var split = new NotebookSplitPane(notebook, console);
            split.setSize(1460, 700);
            split.doLayout();
            assertEquals((int) Math.round((1460 - split.getDividerSize()) * 0.68), notebook.getWidth());

            split.setDividerLocation(0.42);
            split.doLayout();
            int chosenWidth = notebook.getWidth();
            assertEquals((int) ((1460 - split.getDividerSize()) * 0.42), chosenWidth);
            split.setSize(900, 600);
            split.doLayout();
            assertEquals(420, notebook.getWidth());
            split.setSize(1460, 700);
            split.doLayout();
            assertEquals(chosenWidth, notebook.getWidth());
        });
    }

    @Test void highlightsOutputNamesTypesAndShapesAcrossStyles() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            var original = WorkbenchTheme.current();
            var output = new NotebookOutput(true);
            String prompt = "› inspect()\n";
            String value = "výsledek = Model · 2 layers · FLOAT32 Shape[N, 6] → INT32 Shape[N, 2]\n"
                    + "Tréninková slova: 20 808\nshape = Shape[32, 36]\n";
            try {
                output.append(prompt);
                output.append(value);
                assertEquals(prompt + value, output.getText());
                var document = output.getStyledDocument();
                for (var theme : WorkbenchTheme.values()) {
                    theme.applyTo(output);
                    var fields = Map.of("výsledek", theme.javaKeyword, "Tréninková slova:", theme.javaKeyword,
                            "FLOAT32", theme.javaType, "INT32", theme.javaType,
                            "Shape[N, 6]", theme.javaNumber, "Shape[N, 2]", theme.javaNumber,
                            "Shape[32, 36]", theme.javaNumber);
                    fields.forEach((text, color) -> {
                        var style = document.getCharacterElement(prompt.length() + value.indexOf(text)).getAttributes();
                        assertTrue(StyleConstants.isBold(style), text);
                        assertEquals(color, StyleConstants.getForeground(style), text);
                    });
                    assertFalse(StyleConstants.isBold(document.getCharacterElement(2).getAttributes()));
                    assertFalse(StyleConstants.isBold(document.getCharacterElement(
                            prompt.length() + value.indexOf("2 layers")).getAttributes()));
                }
            } finally {
                original.applyTo(output);
            }
        });
    }

    @Test void rerunsASavedCellAndReportsTheFailureInItsOutput() throws Exception {
        var notebook = NotebookFile.create("throw new IllegalStateException(\"Run reached Java\");");
        var cell = notebook.cells().getFirst();
        cell.addProperty("execution_count", 3);
        NotebookFile.addText(NotebookFile.outputs(cell), "Previous result", true);
        var workbench = new Workbench[1];
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                workbench[0] = new Workbench(notebook, null, worker, () -> {});
                var button = components(workbench[0].view()).filter(JButton.class::isInstance)
                        .map(JButton.class::cast).filter(value -> "▶".equals(value.getText())).findFirst().orElseThrow();
                button.doClick();
                assertFalse(button.isEnabled());
            });
            worker.submit(() -> {}).get(10, TimeUnit.SECONDS);
            SwingUtilities.invokeAndWait(() -> {
                assertEquals(4, cell.get("execution_count").getAsInt());
                assertTrue(components(workbench[0].view()).filter(NotebookOutput.class::isInstance)
                        .map(NotebookOutput.class::cast).anyMatch(output -> output.getText().contains("Run reached Java")));
                workbench[0].close();
            });
        }
    }

    @Test void streamsOutputIntoTheRunningCellAndSavesTheCompleteResult(@TempDir Path directory) throws Exception {
        String key = WorkbenchTest.class.getName() + ".gates";
        var gates = new CountDownLatch[]{new CountDownLatch(1), new CountDownLatch(1),
                new CountDownLatch(1), new CountDownLatch(1)};
        String source = """
                {
                    System.out.write(0xc5);
                    System.out.flush();
                    System.out.write(0xbe);
                    System.err.println("luťoučký %d");
                    var gates = (java.util.concurrent.CountDownLatch[]) System.getProperties().get("%s");
                    gates[%d].countDown();
                    if (!gates[%d].await(10, java.util.concurrent.TimeUnit.SECONDS)) throw new AssertionError("Test timed out");
                }
                """;
        var document = NotebookFile.create(source.formatted(1, key, 0, 1), source.formatted(2, key, 2, 3));
        var opened = new Workbench[1];
        var saved = directory.resolve("streaming.ipynb");
        System.getProperties().put(key, gates);
        try (var worker = Executors.newSingleThreadExecutor()) {
            try {
                SwingUtilities.invokeAndWait(() -> {
                    opened[0] = new Workbench(document, null, worker, () -> {});
                    opened[0].runAll(true);
                });
                for (int i = 0; i < 2; i++) {
                    int cell = i;
                    assertTrue(gates[2 * cell].await(10, TimeUnit.SECONDS));
                    SwingUtilities.invokeAndWait(() -> {
                        assertEquals("", consoleText(opened[0]));
                        assertEquals("žluťoučký " + (cell + 1) + "\n", cellOutput(opened[0], cell + 1));
                        assertEquals(cell == 0 ? "" : "žluťoučký 1", cellOutput(opened[0], cell == 0 ? 2 : 1));
                        var busy = components(opened[0].view()).filter(JLabel.class::isInstance)
                                .map(JLabel.class::cast).filter(label ->
                                        "Cell running".equals(label.getAccessibleContext().getAccessibleName())).toList();
                        assertEquals(1, busy.size());
                        assertTrue(busy.getFirst().getIcon() != null);
                        assertTrue(document.cells().get(cell).get("execution_count").isJsonNull());
                        if (cell > 0) assertEquals(1, document.cells().getFirst().get("execution_count").getAsInt());
                    });
                    gates[2 * cell + 1].countDown();
                }
                worker.submit(() -> {}).get(10, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(() -> {
                    assertEquals(2, document.cells().getLast().get("execution_count").getAsInt());
                    assertTrue(components(opened[0].view()).filter(JLabel.class::isInstance).map(JLabel.class::cast)
                            .anyMatch(label -> "[2]".equals(label.getText()) && label.getIcon() == null));
                    assertEquals("žluťoučký 1", cellOutput(opened[0], 1));
                    assertEquals("žluťoučký 2", cellOutput(opened[0], 2));
                    assertDoesNotThrow(() -> opened[0].save(saved));
                    var command = components(opened[0].view()).filter(JavaEditor.class::isInstance)
                            .map(JavaEditor.class::cast).filter(editor ->
                                    "Java shell command".equals(editor.getAccessibleContext().getAccessibleName()))
                            .findFirst().orElseThrow();
                    command.setText("System.out.print(\"shell \"); var answer = 42; System.out.print(\"tail\");");
                    command.getActionMap().get("ENTER").actionPerformed(null);
                });
                worker.submit(() -> {}).get(10, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(() -> assertTrue(consoleText(opened[0]).endsWith("\nshell answer = 42\ntail\n"),
                        () -> consoleText(opened[0])));
                var stored = NotebookFile.outputs(NotebookFile.read(saved).cells().getLast());
                assertEquals(1, stored.size());
                assertEquals("žluťoučký 2\n", NotebookFile.outputText(stored.get(0).getAsJsonObject()));
            } finally {
                gates[1].countDown();
                gates[3].countDown();
                if (opened[0] != null) SwingUtilities.invokeAndWait(opened[0]::close);
            }
        } finally {
            System.getProperties().remove(key);
        }
    }

    private static String consoleText(Workbench workbench) {
        return components(workbench.view()).filter(NotebookOutput.class::isInstance).map(NotebookOutput.class::cast)
                .filter(pane -> !pane.isFocusable()).findFirst().orElseThrow().getText();
    }

    private static String cellOutput(Workbench workbench, int cell) {
        var output = components(workbench.view()).filter(JPanel.class::isInstance).map(JPanel.class::cast)
                .filter(pane -> ("Java cell " + cell + " output").equals(pane.getAccessibleContext().getAccessibleName()))
                .findFirst().orElseThrow();
        return components(output).filter(NotebookOutput.class::isInstance).map(NotebookOutput.class::cast)
                .map(NotebookOutput::getText).findFirst().orElse("");
    }

    private static Stream<Component> components(Component component) {
        return Stream.concat(Stream.of(component), component instanceof Container parent
                ? Arrays.stream(parent.getComponents()).flatMap(WorkbenchTest::components) : Stream.empty());
    }

    @Test void formatsModelAndTensorResultsFromMetadata() {
        try (var session = new NotebookSession()) {
            var model = session.evaluate(Workbench.MODEL_DEMO);
            assertTrue(model.ok(), model.text());
            assertTrue(model.text().contains("hidden = Model · 2 layers · FLOAT32 Shape[1, 6] → FLOAT32 Shape[1, 6]"),
                    model.text());
            assertFalse(model.text().contains("Model@"), model.text());
            assertInstanceOf(Network.class, model.figures().getFirst());

            var tensor = session.evaluate("var a = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));");
            assertTrue(tensor.ok(), tensor.text());
            assertEquals("a = Tensor · FLOAT32 Shape[2, 3]", tensor.text());
            assertEquals("desc = TensorDescriptor · FLOAT32 Shape[2, 3]",
                    session.evaluate("var desc = a.descriptor();").text());
            assertEquals("quoted = \"quoted\"", session.evaluate("var quoted = \"quoted\";").text());
            assertTrue(session.evaluate("var calls = 0; ++calls").ok());
            assertEquals("1", session.evaluate("calls").text());
        }
    }

    @Test void showsJavadocForCompletedMethodsWithoutExecutingTheirCode() {
        try (var session = new NotebookSession()) {
            String code = """
                    var values = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
                    values.su""";
            var tensor = session.methodDocumentation(code, code.length(), "sum(");
            assertTrue(tensor.stream().anyMatch(doc -> doc.signature().startsWith("Tensor.sum(")
                    && doc.summary().contains("Sums numeric values")), tensor::toString);
            var plot = session.methodDocumentation("plo", 3, "plot(");
            assertTrue(plot.stream().anyMatch(doc -> doc.summary().contains("Draws a line plot")), plot::toString);

            String substring = "\"example\".sub";
            var standard = session.methodDocumentation(substring, substring.length(), "substring(");
            assertTrue(standard.stream().anyMatch(doc -> doc.signature().startsWith("String.substring(")),
                    standard::toString);
            if (java.nio.file.Files.isReadable(java.nio.file.Path.of(System.getProperty("java.home"), "lib", "src.zip"))) {
                assertTrue(standard.stream().anyMatch(doc -> doc.summary().contains("substring")), standard::toString);
            }
            assertFalse(session.evaluate("values").ok());
        }
    }

    @Test void highlightsNotebookNamesBeforeExecution() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            String source = """
                    var values = Tensor.full(Shape.of(2, 3), DataType.FLOAT32);
                    plot("Preview", values.sum());
                    var operation = Model::builder;
                    new java.net.URL("x");
                    Math.PI;
                    // Model.hidden() and MAX_SIZE stay part of the comment.
                    """;
            var editor = new JavaEditor(source, 6, 48);
            var expected = Map.of(
                    "values", Token.IDENTIFIER,
                    "Tensor", NotebookJavaTokenMaker.TYPE_NAME,
                    "full", NotebookJavaTokenMaker.METHOD_NAME,
                    "plot", NotebookJavaTokenMaker.FUNCTION_NAME,
                    "FLOAT32", NotebookJavaTokenMaker.CONSTANT_NAME,
                    "builder", NotebookJavaTokenMaker.METHOD_NAME,
                    "URL", NotebookJavaTokenMaker.TYPE_NAME,
                    "Math", NotebookJavaTokenMaker.TYPE_NAME,
                    "PI", NotebookJavaTokenMaker.CONSTANT_NAME,
                    "MAX_SIZE", Token.COMMENT_EOL);
            expected.forEach((name, type) ->
                    assertEquals(type.intValue(), editor.modelToToken(source.indexOf(name)).getType(), name));
            int call = source.indexOf("plot");
            editor.insert("helpers.", call);
            assertEquals(NotebookJavaTokenMaker.METHOD_NAME, editor.modelToToken(call + "helpers.".length()).getType());
            editor.setText("var x = 7;\nx\n");
            assertEquals(Token.IDENTIFIER, editor.modelToToken(editor.getText().lastIndexOf('x')).getType());
        });
    }

    @Test void distinguishesJavaSyntaxByContrastAndFontInEveryStyle() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            var editor = new JavaEditor("", 1, 20);
            int[] types = {Token.IDENTIFIER, Token.RESERVED_WORD, Token.DATA_TYPE, Token.LITERAL_STRING_DOUBLE_QUOTE,
                    Token.LITERAL_NUMBER_DECIMAL_INT, Token.COMMENT_EOL, NotebookJavaTokenMaker.TYPE_NAME,
                    NotebookJavaTokenMaker.METHOD_NAME, NotebookJavaTokenMaker.FUNCTION_NAME,
                    NotebookJavaTokenMaker.CONSTANT_NAME};
            for (var theme : WorkbenchTheme.values()) {
                editor.applySyntaxColors(theme);
                var scheme = editor.getSyntaxScheme();
                assertTrue(scheme.getStyle(Token.RESERVED_WORD).font.isBold());
                assertTrue(scheme.getStyle(Token.DATA_TYPE).font.isBold());
                assertTrue(scheme.getStyle(Token.COMMENT_EOL).font.isItalic());
                assertTrue(scheme.getStyle(NotebookJavaTokenMaker.TYPE_NAME).font.isBold());
                assertTrue(scheme.getStyle(NotebookJavaTokenMaker.METHOD_NAME).underline);
                assertTrue(scheme.getStyle(NotebookJavaTokenMaker.FUNCTION_NAME).font.isBold());
                assertTrue(scheme.getStyle(NotebookJavaTokenMaker.FUNCTION_NAME).underline);
                assertTrue(scheme.getStyle(NotebookJavaTokenMaker.CONSTANT_NAME).font.isItalic());
                for (var background : List.of(theme.code, theme.console)) {
                    for (int type : types) {
                        double foreground = luminance(scheme.getStyle(type).foreground);
                        double behind = luminance(background);
                        double contrast = (Math.max(foreground, behind) + 0.05)
                                / (Math.min(foreground, behind) + 0.05);
                        assertTrue(contrast >= 8.0, () -> theme + " token " + type + " contrast " + contrast);
                    }
                }
            }
        });
    }

    private static double luminance(Color color) {
        return 0.2126 * linear(color.getRed()) + 0.7152 * linear(color.getGreen()) + 0.0722 * linear(color.getBlue());
    }

    private static double linear(int channel) {
        double value = channel / 255.0;
        return value <= 0.04045 ? value / 12.92 : Math.pow((value + 0.055) / 1.055, 2.4);
    }

    @Test void switchesTheStyleOfAnExistingCellOutput() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            var original = WorkbenchTheme.current();
            var output = new JPanel();
            try {
                var evaluation = new NotebookSession.Evaluation(true, "",
                        List.of(new Plot("Example", new double[]{0, 1}, new double[]{1, 2})));
                Workbench.setCellOutput(output, evaluation);
                var figure = (JPanel) output.getComponent(0);
                var chart = ((BorderLayout) figure.getLayout()).getLayoutComponent(BorderLayout.CENTER);
                for (var theme : List.of(WorkbenchTheme.TECHNICAL, WorkbenchTheme.PAPER, WorkbenchTheme.CLEAN)) {
                    theme.applyTo(output);
                    assertEquals(theme.chart, chart.getBackground());
                    assertEquals(figure, output.getComponent(0));
                }
            } finally {
                original.applyTo(output);
            }
        });
    }

    @Test void placesEveryFigureInTheCellAndReplacesThePreviousOutput() throws Exception {
        try (var session = new NotebookSession()) {
            assertTrue(session.evaluate(Workbench.MODEL_DEMO).ok());
            var first = session.evaluate("plot(\"first\", 1, 2); show(model); plot(\"last\", 3, 4);");
            var second = session.evaluate("plot(\"replacement\", 1, 2);");
            var empty = session.evaluate("");
            assertTrue(first.ok(), first.text());
            assertTrue(second.ok(), second.text());
            SwingUtilities.invokeAndWait(() -> {
                var output = new JPanel();
                Workbench.setCellOutput(output, first);
                assertEquals(3, output.getComponentCount());
                assertTrue(output.isVisible());

                Workbench.setCellOutput(output, second);
                assertEquals(1, output.getComponentCount());

                Workbench.setCellOutput(output, empty);
                assertEquals(0, output.getComponentCount());
                assertFalse(output.isVisible());
            });
        }
    }

    @Test void showsParametersAndTracksTheArgumentWithoutRunningTheCell() {
        try (var session = new NotebookSession()) {
            String invocation = "var a = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));\na.sum(";
            var axis = new ParameterHint("Tensor Tensor.sum(int axis, boolean keepDimensions)", 0);
            assertTrue(session.parameterHints(invocation, invocation.length()).contains(axis));

            String argument = invocation + "1, tr";
            var keep = new ParameterHint(axis.signature(), 1);
            assertTrue(session.parameterHints(argument, argument.length()).contains(keep));
            assertTrue(session.parameterHints(invocation + "1, true)", invocation.length() + 8).isEmpty());
            assertFalse(session.evaluate("a").ok());
            assertTrue(Workbench.formatParameterHint(keep).contains("<b>boolean keepDimensions</b>"));
            assertTrue(Workbench.formatParameterHint(new ParameterHint("void m(Map<K, V> map, String... names)", 2))
                    .contains("Map&lt;K, V&gt; map, <b>String... names</b>"));
        }
    }

    @Test void completesAMemberBeforeTheCellHasRun() {
        try (var session = new NotebookSession()) {
            String code = """
                    var a = Tensor.full(Shape.of(2, 3), ScalarValue.float32(2));
                    var sums = a.su
                    """;
            int cursor = code.lastIndexOf("su") + 2;
            var completion = session.complete(code, cursor);
            assertEquals(cursor - 2, completion.anchor());
            assertTrue(completion.suggestions().contains("sum("), completion.suggestions()::toString);
            assertFalse(session.evaluate("a").ok());
        }
    }

    @Test void cellsAndConsoleShareJavaStateAndPublishFigures() {
        try (var session = new NotebookSession()) {
            var plotResult = session.evaluate(Workbench.PLOT_DEMO);
            assertTrue(plotResult.ok(), plotResult.text());
            var plot = assertInstanceOf(Plot.class, plotResult.figures().getFirst());
            assertEquals(-3, plot.x()[0]);
            assertEquals(0, plot.y()[0]);
            assertEquals(3, plot.y()[48]);
            assertTrue(session.complete("x.le", 4).suggestions().contains("length"));
            assertTrue(session.evaluate("y.length").text().contains("49"));
            assertEquals("49", session.evaluate("System.out.println(y.length);").text());

            var modelResult = session.evaluate(Workbench.MODEL_DEMO);
            assertTrue(modelResult.ok(), modelResult.text());
            var model = assertInstanceOf(Network.class, modelResult.figures().getFirst());
            var layers = model.structure().children();
            assertEquals(2, layers.size());
            assertEquals(2, layers.getFirst().children().size());
            String code = "y.length;\nmodel.str";
            var completion = session.complete(code, code.length());
            assertEquals(code.indexOf("str"), completion.anchor());
            assertTrue(completion.suggestions().stream().anyMatch(value -> value.startsWith("structure(")),
                    completion.suggestions()::toString);
            assertTrue(session.evaluate("show(model)").ok());

            var badCell = session.evaluate("plot(\"invalid\", 1.0); var skipped = 1;");
            assertFalse(badCell.ok());
            assertTrue(badCell.text().contains("at least two"));
            assertFalse(session.evaluate("skipped").ok());
        }
        try (var clean = new NotebookSession()) {
            assertFalse(clean.evaluate("model").ok());
        }
    }
}
