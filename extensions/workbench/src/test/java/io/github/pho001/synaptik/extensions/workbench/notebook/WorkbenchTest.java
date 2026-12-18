package io.github.pho001.synaptik.extensions.workbench.notebook;

import com.google.gson.JsonPrimitive;
import io.github.pho001.synaptik.extensions.workbench.notebook.NotebookSession.ParameterHint;
import io.github.pho001.synaptik.extensions.workbench.ui.AudioPlayer;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.AuthoredNetwork;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Heatmap;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Plot;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure.Spectrogram;
import io.github.pho001.synaptik.extensions.workbench.ui.Figures;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.extensions.workbench.ui.FrequencyPicker;
import io.github.pho001.synaptik.extensions.workbench.ui.WavPicker;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import java.awt.BorderLayout;
import java.awt.Color;
import java.awt.Component;
import java.awt.Container;
import java.awt.Dimension;
import java.awt.Point;
import java.awt.event.MouseEvent;
import java.awt.geom.Point2D;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;
import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import javax.swing.JButton;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JSpinner;
import javax.swing.SwingUtilities;
import javax.swing.text.StyleConstants;
import org.fife.ui.rsyntaxtextarea.Token;
import org.jfree.chart.ChartPanel;
import org.jfree.chart.axis.LogAxis;
import org.jfree.chart.renderer.xy.XYBlockRenderer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WorkbenchTest {
    @Test void cellsResolveDataBesideTheNotebookAfterSaveAs(@TempDir Path temp) throws Exception {
        var first = Files.createDirectory(temp.resolve("first")).resolve("book.ipynb");
        var second = Files.createDirectory(temp.resolve("second")).resolve("copy.ipynb");
        Files.writeString(first.resolveSibling("value.txt"), "first");
        Files.writeString(second.resolveSibling("value.txt"), "second");
        var file = NotebookFile.create("System.out.print(java.nio.file.Files.readString(notebookDirectory().resolve(\"value.txt\")));");
        file.write(first);
        var editor = new NotebookEditor[1];
        try (var worker = Executors.newSingleThreadExecutor()) {
            try {
                var opened = NotebookFile.read(first);
                SwingUtilities.invokeAndWait(() -> {
                    editor[0] = new NotebookEditor(opened, first, worker, () -> {});
                    editor[0].runAll(true);
                });
                worker.submit(() -> {}).get(15, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(() -> {
                    assertEquals("first", cellOutput(editor[0], 1));
                    assertDoesNotThrow(() -> editor[0].save(second));
                    editor[0].runAll(true);
                });
                worker.submit(() -> {}).get(15, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(() -> assertEquals("second", cellOutput(editor[0], 1)));
            } finally {
                if (editor[0] != null) SwingUtilities.invokeAndWait(editor[0]::close);
            }
        }
    }

    @Test void selectingARecordingAndApplyingAClickedFrequencyRerunsFollowingCells(@TempDir Path directory) throws Exception {
        var first = directory.resolve("first.wav");
        var second = directory.resolve("second.wav");
        var format = new AudioFormat(8000, 16, 2, true, false);
        for (var path : List.of(first, second)) {
            try (var stream = new AudioInputStream(new ByteArrayInputStream(new byte[32]), format, 8)) {
                AudioSystem.write(stream, AudioFileFormat.Type.WAVE, path.toFile());
            }
        }
        var document = NotebookFile.create(
                "var wav = stereoWavInput(java.nio.file.Path.of(" + new JsonPrimitive(first.toString()) + "));",
                "var frequency = frequencyInput(\"Spectrum\", new double[]{0, 500, 1000}, "
                        + "new String[]{\"Left\"}, new double[][]{{-80, -20, -40}}, 250, 1000);",
                "{ System.out.println(wav.get().getFileName() + \" \" + frequency.getAsDouble()); }");
        var opened = new NotebookEditor[1];
        try (var worker = Executors.newSingleThreadExecutor()) {
            try {
                SwingUtilities.invokeAndWait(() -> {
                    opened[0] = new NotebookEditor(document, null, worker, () -> {});
                    opened[0].runAll(true);
                });
                worker.submit(() -> {}).get(15, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(() -> {
                    assertEquals("first.wav 250.0", cellOutput(opened[0], 3));
                    var chooser = components(opened[0].view()).filter(WavPicker.class::isInstance)
                            .map(WavPicker.class::cast).findFirst().orElseThrow();
                    chooser.select(second);
                });
                worker.submit(() -> {}).get(15, TimeUnit.SECONDS);
                var picked = new double[1];
                SwingUtilities.invokeAndWait(() -> {
                    assertEquals("second.wav 250.0", cellOutput(opened[0], 3));
                    var picker = components(opened[0].view()).filter(FrequencyPicker.class::isInstance).findFirst().orElseThrow();
                    var chart = components(picker).filter(ChartPanel.class::isInstance).map(ChartPanel.class::cast).findFirst().orElseThrow();
                    chart.setSize(650, 310);
                    var graphics = new BufferedImage(650, 310, BufferedImage.TYPE_INT_RGB).createGraphics();
                    try {
                        chart.paint(graphics);
                    } finally {
                        graphics.dispose();
                    }
                    var area = chart.getScreenDataArea();
                    var plot = chart.getChart().getXYPlot();
                    int x = (int) Math.round(plot.getDomainAxis().valueToJava2D(700, area, plot.getDomainAxisEdge()));
                    chart.dispatchEvent(new MouseEvent(chart, MouseEvent.MOUSE_CLICKED, 0, 0, x,
                            (int) Math.round(area.getCenterY()), 1, false, MouseEvent.BUTTON1));
                    var frequency = components(picker).filter(JSpinner.class::isInstance).map(JSpinner.class::cast).findFirst().orElseThrow();
                    picked[0] = ((Number) frequency.getValue()).doubleValue();
                    assertEquals(700, picked[0], 3);
                    components(picker).filter(JButton.class::isInstance).map(JButton.class::cast)
                            .filter(button -> button.getText().equals("Apply frequency")).findFirst().orElseThrow().doClick(0);
                });
                worker.submit(() -> {}).get(15, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(() -> {
                    assertEquals("second.wav " + picked[0], cellOutput(opened[0], 3));
                    assertEquals(1, document.cells().get(0).get("execution_count").getAsInt());
                    assertEquals(4, document.cells().get(1).get("execution_count").getAsInt());
                    assertEquals(6, document.cells().get(2).get("execution_count").getAsInt());
                });
            } finally {
                if (opened[0] != null) SwingUtilities.invokeAndWait(opened[0]::close);
            }
        }
    }

    @Test void savesAndRestoresAnInlineWavPlayerWithoutOpeningAnAudioDevice(@TempDir Path directory) throws Exception {
        var wav = directory.resolve("stereo.wav");
        var format = new AudioFormat(8000, 16, 2, true, false);
        try (var stream = new AudioInputStream(new ByteArrayInputStream(new byte[32]), format, 8)) {
            AudioSystem.write(stream, AudioFileFormat.Type.WAVE, wav.toFile());
        }
        var document = NotebookFile.create("audio(\"Stereo\", java.nio.file.Path.of(" + new JsonPrimitive(wav.toString()) + "));");
        var notebook = directory.resolve("stereo.ipynb");
        var opened = new NotebookEditor[1];
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                opened[0] = new NotebookEditor(document, null, worker, () -> {});
                opened[0].runAll(true);
            });
            worker.submit(() -> {}).get(15, TimeUnit.SECONDS);
            SwingUtilities.invokeAndWait(() -> {
                assertDoesNotThrow(() -> opened[0].save(notebook));
                opened[0].close();
            });
            var saved = NotebookFile.read(notebook);
            var outputs = NotebookFile.outputs(saved.cells().getFirst());
            assertEquals(1, outputs.size());
            var playback = NotebookFile.audioPreview(outputs.get(0).getAsJsonObject());
            assertEquals("Stereo", playback.title());
            assertArrayEquals(Files.readAllBytes(wav), playback.wav());
            SwingUtilities.invokeAndWait(() -> {
                var reopened = new NotebookEditor(saved, notebook, worker, () -> {});
                try {
                    var player = components(reopened.view()).filter(AudioPlayer.class::isInstance).findFirst().orElseThrow();
                    var button = components(player).filter(JButton.class::isInstance).map(JButton.class::cast).findFirst().orElseThrow();
                    assertEquals("Play Stereo", button.getAccessibleContext().getAccessibleName());
                    assertTrue(button.isEnabled());
                } finally {
                    reopened.close();
                }
            });
        }
    }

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
        var workbench = new NotebookEditor[1];
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                workbench[0] = new NotebookEditor(notebook, null, worker, () -> {});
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
        var opened = new NotebookEditor[1];
        var saved = directory.resolve("streaming.ipynb");
        System.getProperties().put(key, gates);
        try (var worker = Executors.newSingleThreadExecutor()) {
            try {
                SwingUtilities.invokeAndWait(() -> {
                    opened[0] = new NotebookEditor(document, null, worker, () -> {});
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

    private static String consoleText(NotebookEditor workbench) {
        return components(workbench.view()).filter(NotebookOutput.class::isInstance).map(NotebookOutput.class::cast)
                .filter(pane -> !pane.isFocusable()).findFirst().orElseThrow().getText();
    }

    private static String cellOutput(NotebookEditor workbench, int cell) {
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
            var model = session.evaluate("""
                    var hidden = Model.builder().input(DataType.FLOAT32, 1, 6).linear(6).relu().build();
                    show(hidden);
                    """);
            assertTrue(model.ok(), model.text());
            assertTrue(model.text().contains("hidden = Model · 2 layers · FLOAT32 Shape[1, 6] → FLOAT32 Shape[1, 6]"),
                    model.text());
            assertFalse(model.text().contains("Model@"), model.text());
            assertInstanceOf(AuthoredNetwork.class, model.figures().getFirst());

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
                        List.of(new Plot("Example", new double[]{2, 1, 1}, new double[]{1, 2, 3}, null, null)));
                NotebookEditor.setCellOutput(output, evaluation);
                var figure = (JPanel) output.getComponent(0);
                var chart = assertInstanceOf(ChartPanel.class,
                        ((BorderLayout) figure.getLayout()).getLayoutComponent(BorderLayout.CENTER));
                var plot = chart.getChart().getXYPlot();
                assertEquals(2.0, plot.getDataset().getXValue(0, 0));
                assertEquals(1.0, plot.getDataset().getXValue(0, 2));
                assertEquals(3.0, plot.getDataset().getYValue(0, 2));
                for (var theme : List.of(WorkbenchTheme.TECHNICAL, WorkbenchTheme.PAPER, WorkbenchTheme.CLEAN)) {
                    theme.applyTo(output);
                    assertEquals(theme.chart, chart.getBackground());
                    assertEquals(theme.chart, plot.getBackgroundPaint());
                    assertEquals(theme.accent, plot.getRenderer().getSeriesPaint(0));
                    assertEquals(figure, output.getComponent(0));
                }
            } finally {
                original.applyTo(output);
            }
        });
    }

    @Test void plotsPositiveFrequenciesOnALogarithmicAxis() throws Exception {
        try (var session = new NotebookSession()) {
            var result = session.evaluate("""
                    plotLogX("Bode", "Frequency (Hz)", "Gain (dB)", new double[]{1, 10, 100}, new double[]{0, -3, -20});
                    """);
            assertTrue(result.ok(), result.text());
            SwingUtilities.invokeAndWait(() -> {
                var figure = (JPanel) Figures.render(result.figures().getFirst());
                var chart = assertInstanceOf(ChartPanel.class, figure.getComponent(1));
                var plot = chart.getChart().getXYPlot();
                var axis = assertInstanceOf(LogAxis.class, plot.getDomainAxis());
                assertEquals("Frequency (Hz)", axis.getLabel());
                assertEquals(10, plot.getDataset().getXValue(0, 1));
                assertEquals("Gain (dB)", plot.getRangeAxis().getLabel());
            });
            assertFalse(session.evaluate("""
                    plotLogX("Bode", "Frequency (Hz)", "Gain (dB)", new double[]{0, 1}, new double[]{0, -3});
                    """).ok());
        }
    }

    @Test void overlaysNamedLinesWithDifferentStrokes() throws Exception {
        try (var session = new NotebookSession()) {
            var result = session.evaluate("""
                    plotLines("Comparison", "Time (s)", "Output", new double[]{0, .08},
                            new String[]{"ZOH", "FOH"}, new double[][]{{0, .1}, {.02, .12}});
                    """);
            assertTrue(result.ok(), result.text());
            SwingUtilities.invokeAndWait(() -> {
                var figure = (JPanel) Figures.render(result.figures().getFirst());
                var chart = assertInstanceOf(ChartPanel.class, figure.getComponent(1)).getChart();
                var plot = chart.getXYPlot();
                assertEquals(2, plot.getDataset().getSeriesCount());
                assertEquals("ZOH", plot.getDataset().getSeriesKey(0));
                assertEquals("FOH", plot.getDataset().getSeriesKey(1));
                assertEquals(.12, plot.getDataset().getYValue(1, 1));
                assertEquals("Time (s)", plot.getDomainAxis().getLabel());
                assertEquals(2, chart.getLegend().getSources()[0].getLegendItems().getItemCount());
                assertFalse(plot.getRenderer().getSeriesStroke(0).equals(plot.getRenderer().getSeriesStroke(1)));
            });
        }
    }

    @Test void rendersPoleZeroDiagramsWithDistinctMarkersAndEqualAxisScales() throws Exception {
        try (var session = new NotebookSession()) {
            var result = session.evaluate("""
                    import io.github.pho001.synaptik.signal.Zpk;
                    plotPoleZero("Sampled system", Zpk.Discrete.fromTransferFunction(
                            new double[]{1, 0.9}, new double[]{1, -1.6, 0.81}, 0.01));
                    """);
            assertTrue(result.ok(), result.text());
            SwingUtilities.invokeAndWait(() -> {
                var figure = (JPanel) Figures.render(result.figures().getFirst());
                var chart = assertInstanceOf(ChartPanel.class, figure.getComponent(1));
                var plot = chart.getChart().getXYPlot();
                assertEquals("Re(z)", plot.getDomainAxis().getLabel());
                assertEquals("Im(z)", plot.getRangeAxis().getLabel());
                assertEquals(1, plot.getDataset().getItemCount(0));
                assertEquals(2, plot.getDataset().getItemCount(1));
                assertEquals(1, plot.getAnnotations().size());
                assertFalse(((org.jfree.chart.renderer.xy.XYLineAndShapeRenderer) plot.getRenderer()).getItemShapeFilled(0, 0));
                chart.setSize(650, 330);
                var image = new BufferedImage(650, 330, BufferedImage.TYPE_INT_RGB);
                var graphics = image.createGraphics();
                try {
                    chart.paint(graphics);
                } finally {
                    graphics.dispose();
                }
                var area = chart.getChartRenderingInfo().getPlotInfo().getDataArea();
                assertEquals(area.getWidth(), area.getHeight(), 2.0);
            });
        }
    }

    @Test void rendersSpectrogramFramesLeftToRightAndLowFrequenciesAtTheBottom() throws Exception {
        try (var session = new NotebookSession()) {
            var result = session.evaluate("spectrogram(\"STFT\", 20, 40, 100, 2, new double[]{-60, -30, -45, 0});");
            assertTrue(result.ok(), result.text());
            var spectrogram = assertInstanceOf(Spectrogram.class, result.figures().getFirst());
            SwingUtilities.invokeAndWait(() -> {
                var figure = (JPanel) Figures.render(spectrogram);
                var chart = assertInstanceOf(ChartPanel.class,
                        ((BorderLayout) figure.getLayout()).getLayoutComponent(BorderLayout.CENTER));
                chart.setSize(520, 300);
                var image = new BufferedImage(520, 300, BufferedImage.TYPE_INT_RGB);
                var graphics = image.createGraphics();
                try {
                    chart.paint(graphics);
                } finally {
                    graphics.dispose();
                }
                assertEquals(0x000000, chartPixel(chart, image, 22, 10));
                assertEquals(0x7F7F7F, chartPixel(chart, image, 22, 90));
                assertEquals(0x3F3F3F, chartPixel(chart, image, 38, 10));
                assertEquals(0xFFFFFF, chartPixel(chart, image, 38, 90));
                var cursor = chartPoint(chart, 22, 90);
                var hover = new MouseEvent(chart, MouseEvent.MOUSE_MOVED, 0, 0, cursor.x, cursor.y, 0, false);
                assertEquals("20 ms · 100 Hz · -30 dB", chart.getToolTipText(hover));
                chart.zoomInBoth(cursor.x, cursor.y);
                var plot = chart.getChart().getXYPlot();
                assertTrue(plot.getDomainAxis().getRange().getLength() < 20);
                assertTrue(plot.getRangeAxis().getRange().getLength() < 100);
            });
            var invalid = session.evaluate("spectrogram(\"STFT\", 20, 40, 100, 2, new double[]{-60, -30, 0});");
            assertFalse(invalid.ok());
            assertTrue(invalid.figures().isEmpty());
        }
    }

    private static Point chartPoint(ChartPanel chart, double x, double y) {
        var plot = chart.getChart().getXYPlot();
        var area = chart.getChartRenderingInfo().getPlotInfo().getDataArea();
        return chart.translateJava2DToScreen(new Point2D.Double(
                plot.getDomainAxis().valueToJava2D(x, area, plot.getDomainAxisEdge()),
                plot.getRangeAxis().valueToJava2D(y, area, plot.getRangeAxisEdge())));
    }

    @Test void rendersLabeledHeatmapOnSignedAxes() throws Exception {
        try (var session = new NotebookSession()) {
            var result = session.evaluate("""
                    heatmap("2D FFT", "Horizontal frequency", "Vertical frequency", "dB",
                            new double[]{-2, 0, 2}, new double[]{-3, 0, 3}, new double[]{-.005, 0, .001, .01, .02, .03, .04, .05, .075});
                    """);
            assertTrue(result.ok(), result.text());
            SwingUtilities.invokeAndWait(() -> {
                var component = (JPanel) Figures.render(result.figures().getFirst());
                var chart = assertInstanceOf(ChartPanel.class, ((BorderLayout) component.getLayout()).getLayoutComponent(BorderLayout.CENTER));
                var plot = chart.getChart().getXYPlot();
                assertEquals("Horizontal frequency", plot.getDomainAxis().getLabel());
                assertEquals("Vertical frequency", plot.getRangeAxis().getLabel());
                assertEquals(-3, plot.getRangeAxis().getLowerBound());
                assertEquals(-2, plot.getDataset().getXValue(0, 2));
                assertEquals(3, plot.getDataset().getYValue(0, 2));
                var scale = ((XYBlockRenderer) plot.getRenderer()).getPaintScale();
                assertEquals(-.005, scale.getLowerBound());
                assertEquals(.075, scale.getUpperBound());
            });
            assertFalse(session.evaluate("""
                    heatmap("Bad", "x", "y", "z", new double[]{0, 1, 3}, new double[]{0, 1}, new double[6]);
                    """).ok());
            assertFalse(session.evaluate("""
                    heatmap("Bad scale", "x", "y", "z", new double[]{0, 1}, new double[]{0, 1}, new double[4], 1, 0, true);
                    """).ok());
        }
    }

    private static int chartPixel(ChartPanel chart, BufferedImage image, double x, double y) {
        var point = chartPoint(chart, x, y);
        return image.getRGB(point.x, point.y) & 0xFFFFFF;
    }

    @Test void fftNotebookRendersFirWeightsWithSharedScaleAndSquareCells() throws Exception {
        var cells = NotebookFile.read(Path.of("examples/fft-a-impulsni-odezva.ipynb")).cells();
        var cell = cells.stream().filter(c -> NotebookFile.value(c, "id").equals("5570ac84")).findFirst().orElseThrow();
        try (var session = new NotebookSession()) {
            var setup = session.evaluate(NotebookFile.source(cells.getFirst()));
            assertTrue(setup.ok(), setup.text());
            var result = session.evaluate(NotebookFile.source(cell));
            assertTrue(result.ok(), result.text());
            var radial = assertInstanceOf(Heatmap.class, result.figures().getFirst());
            var separable = assertInstanceOf(Heatmap.class, result.figures().get(1));
            var range = Stream.of(radial, separable).flatMapToDouble(map -> Arrays.stream(map.levels())).summaryStatistics();
            SwingUtilities.invokeAndWait(() -> {
                for (var map : List.of(radial, separable)) {
                    var chart = (ChartPanel) ((JPanel) Figures.render(map)).getComponent(1);
                    var plot = chart.getChart().getXYPlot();
                    var scale = ((XYBlockRenderer) plot.getRenderer()).getPaintScale();
                    assertEquals(range.getMin(), scale.getLowerBound());
                    assertEquals(range.getMax(), scale.getUpperBound());
                    assertEquals(-.5, plot.getDomainAxis().getLowerBound());
                    assertEquals(16.5, plot.getRangeAxis().getUpperBound());
                    for (var size : List.of(new Dimension(1200, 300), new Dimension(360, 500))) {
                        chart.setSize(size);
                        var image = new BufferedImage(size.width, size.height, BufferedImage.TYPE_INT_RGB);
                        var graphics = image.createGraphics();
                        try {
                            chart.paint(graphics);
                        } finally {
                            graphics.dispose();
                        }
                        var area = chart.getChartRenderingInfo().getPlotInfo().getDataArea();
                        assertEquals(area.getWidth(), area.getHeight(), 1);
                        int center = chartPixel(chart, image, 8, 8) & 0xFF;
                        double expected = 255 * (map.levels()[8 * 17 + 8] - range.getMin()) / (range.getMax() - range.getMin());
                        assertEquals(expected, center, 1);
                        assertTrue((chartPixel(chart, image, 0, 0) & 0xFF) < 30);
                    }
                }
            });
        }
    }

    @Test void fftNotebookShowsFirDocumentationAndPlotsTheExpectedTones() throws Exception {
        var cells = NotebookFile.read(Path.of("examples/fft-a-impulsni-odezva.ipynb")).cells();
        var fft = cells.stream().filter(cell -> NotebookFile.value(cell, "id").equals("fft")).findFirst().orElseThrow();
        try (var session = new NotebookSession()) {
            for (var cell : cells.subList(0, cells.indexOf(fft))) {
                var setup = session.evaluate(NotebookFile.source(cell));
                assertTrue(setup.ok(), setup.text());
            }
            var result = session.evaluate(NotebookFile.source(fft));
            assertTrue(result.ok(), result.text());
            assertEquals(3, result.figures().size());
            var input = assertInstanceOf(Plot.class, result.figures().getFirst());
            var filtered = assertInstanceOf(Plot.class, result.figures().get(1));
            var gain = assertInstanceOf(Plot.class, result.figures().getLast());
            assertEquals("Frequency (Hz)", input.xLabel());
            assertEquals(200, input.x()[200]);
            assertEquals(1.0, input.y()[40], 1e-10);
            assertEquals(0.6, input.y()[200], 1e-10);
            assertTrue(filtered.y()[40] > 0.95);
            assertTrue(filtered.y()[200] < 0.01);
            assertEquals("Magnitude (dB re 1)", gain.yLabel());
            assertEquals(0, gain.y()[0], 1e-10);

            String completion = "Filters.firLow";
            var documentation = session.methodDocumentation(completion, completion.length(), "firLowPass(");
            assertTrue(documentation.stream().anyMatch(doc -> doc.summary().contains("gain one at DC")),
                    documentation::toString);
            String invocation = "Filters.firLowPass(33, ";
            var hints = session.parameterHints(invocation, invocation.length());
            assertTrue(hints.stream().anyMatch(hint -> hint.activeParameter() == 1
                    && hint.signature().contains("double cutoffHz")), hints::toString);

            var runtimeCell = cells.stream().filter(cell -> NotebookFile.value(cell, "id").equals("fft-runtime"))
                    .findFirst().orElseThrow();
            var comparison = session.evaluate(NotebookFile.source(runtimeCell));
            assertTrue(comparison.ok(), comparison.text());
            if (Runtimes.catalog().stream().anyMatch(provider -> provider.id().equals("iree"))) {
                var amplitudes = assertInstanceOf(Plot.class, comparison.figures().getFirst());
                assertEquals(40, amplitudes.x()[5]);
                assertEquals(.5, amplitudes.y()[5], 1e-6);
                assertEquals(200, amplitudes.x()[25]);
                assertEquals(.3, amplitudes.y()[25], 1e-6);
                assertFalse(Runtimes.catalog().stream().anyMatch(provider -> provider.id().equals("fft-demo-iree")));
            } else {
                assertTrue(comparison.figures().isEmpty());
            }
        }
    }

    @Test void rendersASingleSpectrogramFrameAtItsCenter() throws Exception {
        try (var session = new NotebookSession()) {
            var result = session.evaluate("""
                    spectrogram("STFT", "dB re peak", 200, 200, 2, 3, new double[]{0, -30, -60}, -60, 0);
                    """);
            assertTrue(result.ok(), result.text());
            var spectrogram = assertInstanceOf(Spectrogram.class, result.figures().getFirst());
            assertEquals(1, spectrogram.frames());
            assertEquals("dB re peak", spectrogram.levelLabel());
            SwingUtilities.invokeAndWait(() -> {
                var chart = assertInstanceOf(ChartPanel.class, ((JPanel) Figures.render(spectrogram)).getComponent(1));
                var plot = chart.getChart().getXYPlot();
                assertEquals(200, plot.getDomainAxis().getRange().getCentralValue());
                assertEquals(4, plot.getRangeAxis().getUpperBound());
            });
        }
    }

    @Test void placesEveryFigureInTheCellAndReplacesThePreviousOutput() throws Exception {
        try (var session = new NotebookSession()) {
            assertTrue(session.evaluate("var model = Model.builder().input(DataType.FLOAT32, 1, 1).relu().build();").ok());
            var first = session.evaluate("plot(\"first\", 1, 2); show(model); plot(\"last\", 3, 4);");
            var second = session.evaluate("plot(\"replacement\", 1, 2);");
            var empty = session.evaluate("");
            assertTrue(first.ok(), first.text());
            assertTrue(second.ok(), second.text());
            SwingUtilities.invokeAndWait(() -> {
                var output = new JPanel();
                NotebookEditor.setCellOutput(output, first);
                assertEquals(3, output.getComponentCount());
                assertTrue(output.isVisible());

                NotebookEditor.setCellOutput(output, second);
                assertEquals(1, output.getComponentCount());

                NotebookEditor.setCellOutput(output, empty);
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
            assertTrue(NotebookEditor.formatParameterHint(keep).contains("<b>boolean keepDimensions</b>"));
            assertTrue(NotebookEditor.formatParameterHint(new ParameterHint("void m(Map<K, V> map, String... names)", 2))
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

    @Test void bundledExamplesRunInOrderAndShareTheirStateWithTheConsole() throws Exception {
        var cells = NotebookFile.read(Path.of("examples/Examples.ipynb")).cells();
        assertEquals(2, cells.size());
        try (var session = new NotebookSession()) {
            var plotResult = session.evaluate(NotebookFile.source(cells.getFirst()));
            assertTrue(plotResult.ok(), plotResult.text());
            var plot = assertInstanceOf(Plot.class, plotResult.figures().getFirst());
            assertEquals(-3, plot.x()[0]);
            assertEquals(0, plot.y()[0]);
            assertEquals(3, plot.y()[48]);
            assertTrue(session.complete("x.le", 4).suggestions().contains("length"));
            assertTrue(session.evaluate("y.length").text().contains("49"));
            assertEquals("49", session.evaluate("System.out.println(y.length);").text());

            var modelResult = session.evaluate(NotebookFile.source(cells.getLast()));
            assertTrue(modelResult.ok(), modelResult.text());
            var model = assertInstanceOf(AuthoredNetwork.class, modelResult.figures().getFirst());
            var residual = model.source().structure().children().getFirst();
            assertEquals("Residual", residual.layer().kind());
            var branchLayers = residual.children().getFirst().children();
            assertEquals(List.of("hidden/projection", "hidden/activation"),
                    branchLayers.stream().map(block -> block.layer().name()).toList());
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
