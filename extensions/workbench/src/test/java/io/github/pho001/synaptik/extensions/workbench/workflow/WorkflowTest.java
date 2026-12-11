package io.github.pho001.synaptik.extensions.workbench.workflow;

import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.workbench.ui.AudioPlayer;
import io.github.pho001.synaptik.extensions.workbench.ui.Figure;
import io.github.pho001.synaptik.extensions.workbench.ui.Figures;
import io.github.pho001.synaptik.extensions.workbench.ui.FrequencyPicker;
import io.github.pho001.synaptik.extensions.workbench.ui.WavPicker;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.WireRoutes;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.Component;
import java.awt.Container;
import java.awt.Point;
import java.awt.event.ActionEvent;
import java.awt.event.InputEvent;
import java.awt.event.KeyEvent;
import java.awt.event.MouseEvent;
import java.awt.geom.Line2D;
import java.awt.geom.Rectangle2D;
import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;
import javax.swing.JButton;
import javax.swing.JComboBox;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JSpinner;
import javax.swing.JTabbedPane;
import javax.swing.JToggleButton;
import javax.swing.JTree;
import javax.swing.KeyStroke;
import javax.swing.SwingUtilities;
import org.eclipse.elk.graph.ElkPort;
import org.jfree.chart.ChartPanel;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class WorkflowTest {
    private static final Path EXAMPLE = Path.of("examples/stereo/stereo.workflow.json").toAbsolutePath();
    private static final Path FIR_EXAMPLE = EXAMPLE.resolveSibling("stereo-fir.workflow.json");

    @Test void doubleClickOpensTheReferencedSubworkflowAndBackKeepsTheSameView() throws Exception {
        var path = EXAMPLE.getParent().resolveSibling("audio-classification").resolve("Audio Classification.workflow.json");
        var graph = Workflow.read(path);
        var preparation = path.resolveSibling("prepare-audio.workflow.json");
        var nested = Workflow.read(preparation);
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, path, worker, () -> {}, (parent, block) -> {
                    assertEquals(preparation, parent.referencePath(block));
                    var child = new WorkflowEditor(nested, preparation, worker, () -> {});
                    parent.showInline(child, "Audio Classification", "prepare-audio", parent::backFromInline);
                });
                try {
                    var view = editor.view();
                    var reshape = button(canvas(view), "Tensor Inspect / Transform").getParent();
                    assertTrue(hasStatus(reshape, "Reshape 1 -1"));
                    assertTrue(hasStatus(reshape, "FLOAT32"));
                    var call = button(view, "Subworkflow");
                    call.dispatchEvent(new MouseEvent(call, MouseEvent.MOUSE_CLICKED, 0, 0, 8, 8, 2, false, MouseEvent.BUTTON1));
                    var child = (WorkflowEditor) editor.inlineDocument();
                    assertEquals(preparation, child.path());
                    assertFalse(child.canRun());
                    var diagram = canvas(child.view());
                    assertTrue(hasStatus(button(diagram, "Workflow Input").getParent(), "FLOAT64"));
                    assertTrue(hasStatus(button(diagram, "STFT").getParent(), "FLOAT64"));
                    var mel = button(diagram, "Mel Features").getParent();
                    assertTrue(hasStatus(mel, "FLOAT64"));
                    var pool = button(diagram, "Tensor Inspect / Transform").getParent();
                    assertTrue(hasStatus(pool, "Mean axes 0 1"));
                    assertTrue(hasStatus(pool, "FLOAT64"));
                    var cast = button(diagram, "Cast").getParent();
                    assertTrue(hasStatus(cast, "FLOAT64 → FLOAT32") || hasStatus(cast, "F64 → F32"));
                    assertTrue(hasStatus(button(diagram, "Workflow Output").getParent(), "FLOAT32"));
                    button(view, "← Audio Classification").doClick(0);
                    assertNull(editor.inlineDocument());
                    assertTrue(view == editor.view());
                    assertFalse(editor.needsSave());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void inlineCastShowsTheEvaluatedTypeFromTheSelectedParentOutlet(@TempDir Path directory) throws Exception {
        var path = directory.resolve("convert.json");
        var child = new Workflow();
        var input = child.add(WorkflowCatalog.WORKFLOW_INPUT, 0, 0);
        var cast = child.add(WorkflowCatalog.CAST, 150, 0, Map.of("dtype", "FLOAT16"));
        var output = child.add(WorkflowCatalog.WORKFLOW_OUTPUT, 300, 0);
        child.connect(input.id(), "value", cast.id(), 0);
        child.connect(cast.id(), "value", output.id(), 0);
        Workflow.write(path, child.snapshot());
        var parent = new Workflow();
        var batch = parent.add(WorkflowCatalog.DATASET_BATCH, 0, 0);
        var call = parent.add(WorkflowCatalog.SUBWORKFLOW, 150, 0).withFile(path.getFileName().toString());
        parent.update(call);
        parent.connect(batch.id(), "targets", call.id(), 0);
        var features = new WorkflowValue.TensorValue(HostValue.floats(Shape.of(1), 1));
        var targets = new WorkflowValue.TensorValue(HostValue.ints(Shape.of(1), 0));
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(parent, directory.resolve("parent.json"), worker, () -> {}, (caller, block) ->
                        caller.showInline(new WorkflowEditor(child, path, worker, () -> {}), "Parent", "Convert", caller::backFromInline));
                try {
                    editor.cached.put(batch.id(), new WorkflowRun.Node(features, null, List.of(), null, Map.of("features", features, "targets", targets)));
                    editor.openReferencedDocument(call.id());
                    var inline = (WorkflowEditor) editor.inlineDocument();
                    var diagram = canvas(inline.view());
                    assertTrue(hasStatus(button(diagram, "Workflow Input").getParent(), "INT32"));
                    assertTrue(hasStatus(button(diagram, "Cast").getParent(), "INT32 → FLOAT16"));
                    assertTrue(hasStatus(button(diagram, "Workflow Output").getParent(), "FLOAT16"));
                    inline.select(cast.id());
                    var form = component(inline.view(), JTabbedPane.class).getSelectedComponent();
                    assertTrue(hasStatus(form, "INT32"));
                    control(form, JComboBox.class, "Output data type").setSelectedIndex(0);
                    button(form, "Apply parameters").doClick(0);
                    assertTrue(hasStatus(button(diagram, "Workflow Output").getParent(), "INT32"));
                    assertDoesNotThrow(() -> inline.save(path));
                    editor.sourceSaved(path);
                    editor.backFromInline();
                    assertTrue(hasStatus(button(canvas(editor.view()), "Subworkflow").getParent(), "INT32"));
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void lagInspectorShowsReferenceOnlyForCorrelation() throws Exception {
        var graph = new Workflow();
        var correlation = graph.add(WorkflowCatalog.CORRELATION, 0, 0, Map.of("referenceLag", "1"));
        var nested = graph.add(WorkflowCatalog.SUBWORKFLOW, 0, 0);
        var result = new WorkflowRun.Node(new WorkflowValue.Lag(3, 1000), null, List.of(), null);
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    editor.cached.put(correlation.id(), result);
                    editor.cached.put(nested.id(), result);
                    editor.select(correlation.id());
                    assertTrue(hasStatus(editor.view(), "Reference: +1 samples · Delta: +2 samples"));
                    editor.select(nested.id());
                    assertTrue(hasStatus(editor.view(), "Estimated: +3 samples (+3.000 ms)"));
                    assertFalse(hasStatus(editor.view(), "Reference: +1 samples · Delta: +2 samples"));
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void rejectsCyclesAndIncompatibleConnectionsWithoutChangingExistingWire() {
        var graph = new Workflow();
        var wav = graph.add(WorkflowCatalog.WAV, 0, 0);
        var spectrum = graph.add(WorkflowCatalog.SPECTRUM, 0, 0);
        var notch = graph.add(WorkflowCatalog.NOTCH, 0, 0);
        var downstream = graph.add(WorkflowCatalog.NOTCH, 0, 0);
        graph.connect(wav.id(), spectrum.id(), 0);
        graph.connect(wav.id(), notch.id(), 0);
        graph.connect(notch.id(), downstream.id(), 0);
        var saved = graph.snapshot();
        assertThrows(IllegalArgumentException.class, () -> graph.connect(spectrum.id(), notch.id(), 0));
        assertThrows(IllegalArgumentException.class, () -> graph.connect(spectrum.id(), notch.id(), 1));
        assertThrows(IllegalArgumentException.class, () -> graph.connect(notch.id(), notch.id(), 0));
        assertThrows(IllegalArgumentException.class, () -> graph.connect(downstream.id(), notch.id(), 0));
        assertEquals(saved, graph.snapshot());
    }

    @Test void draggingSnapsInBothDirectionsAndStillAllowsClicking() throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            for (boolean down : new boolean[]{false, true}) SwingUtilities.invokeAndWait(() -> {
                var graph = new Workflow();
                graph.setVertical(down);
                var wav = graph.add(WorkflowCatalog.WAV, 35, 38);
                var notch = graph.add(WorkflowCatalog.NOTCH, 275, 123);
                var spectrum = graph.add(WorkflowCatalog.SPECTRUM, 440, 128);
                var playback = graph.add(WorkflowCatalog.AUDIO_OUTPUT, 440, 255);
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    var view = editor.view();
                    view.setSize(1180, 790);
                    layout(view);
                    var output = port(view, "Audio Input Output Stereo");
                    var signal = port(view, "IIR notch Input Signal Sampled signal");
                    var hz = port(view, "IIR notch Input Frequency Hz");
                    var origin = new Point(output.getWidth() / 2, output.getHeight() / 2);
                    var wrongType = SwingUtilities.convertPoint(hz, hz.getWidth() / 2, hz.getHeight() / 2, output);
                    var near = SwingUtilities.convertPoint(signal, -5, signal.getHeight() / 2, output);

                    mouse(output, MouseEvent.MOUSE_PRESSED, origin);
                    mouse(output, MouseEvent.MOUSE_DRAGGED, wrongType);
                    mouse(output, MouseEvent.MOUSE_RELEASED, wrongType);
                    assertTrue(graph.snapshot().wires().isEmpty());

                    mouse(output, MouseEvent.MOUSE_PRESSED, origin);
                    mouse(output, MouseEvent.MOUSE_DRAGGED, near);
                    assertTrue(hasStatus(view, "Release to connect to IIR notch · Signal"));
                    view.getActionMap().get("cancelConnection").actionPerformed(new ActionEvent(view, 0, "escape"));
                    mouse(output, MouseEvent.MOUSE_RELEASED, near);
                    assertTrue(graph.snapshot().wires().isEmpty());

                    mouse(output, MouseEvent.MOUSE_PRESSED, origin);
                    mouse(output, MouseEvent.MOUSE_DRAGGED, near);
                    assertTrue(graph.snapshot().wires().isEmpty());
                    mouse(output, MouseEvent.MOUSE_RELEASED, near);
                    assertEquals(new Workflow.Wire(wav.id(), notch.id(), 0), graph.incoming(notch.id(), 0));

                    layout(view);
                    output = port(view, "Audio Input Output Stereo");
                    mouse(output, MouseEvent.MOUSE_PRESSED, origin);
                    mouse(output, MouseEvent.MOUSE_RELEASED, origin);
                    var input = port(view, "Spectrum Input Signal Sampled signal");
                    var center = new Point(input.getWidth() / 2, input.getHeight() / 2);
                    mouse(input, MouseEvent.MOUSE_PRESSED, center);
                    mouse(input, MouseEvent.MOUSE_RELEASED, center);
                    assertEquals(new Workflow.Wire(wav.id(), spectrum.id(), 0), graph.incoming(spectrum.id(), 0));

                    layout(view);
                    var branch = port(view, "Audio Input Output Stereo · Spectrum · Signal");
                    var additional = port(view, "Audio Output Input Signal Sampled signal");
                    var additionalCenter = SwingUtilities.convertPoint(additional, additional.getWidth() / 2,
                            additional.getHeight() / 2, branch);
                    mouse(branch, MouseEvent.MOUSE_PRESSED, origin);
                    mouse(branch, MouseEvent.MOUSE_DRAGGED, additionalCenter);
                    mouse(branch, MouseEvent.MOUSE_RELEASED, additionalCenter);
                    assertEquals(new Workflow.Wire(wav.id(), playback.id(), 0), graph.incoming(playback.id(), 0));
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void deleteDisconnectsOnlyTheSelectedBranchOfAManualLayout() throws Exception {
        var graph = new Workflow();
        var input = graph.add(WorkflowCatalog.WAV, 40, 60);
        var spectrum = graph.add(WorkflowCatalog.SPECTRUM, 360, 60);
        var compare = graph.add(WorkflowCatalog.COMPARE, 360, 210);
        graph.connect(input.id(), spectrum.id(), 0);
        graph.connect(input.id(), compare.id(), 0);
        var snapshot = graph.snapshot();
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    var view = editor.view();
                    view.setSize(1180, 790);
                    layout(view);
                    var canvas = canvas(view);
                    mouse(canvas, MouseEvent.MOUSE_PRESSED, new Point(220, 89));
                    disconnectKey(canvas, KeyEvent.VK_DELETE);
                    assertEquals(snapshot, graph.snapshot());
                    mouse(canvas, MouseEvent.MOUSE_PRESSED, new Point(300, 93));
                    assertTrue(hasStatus(view, "Delete to disconnect Spectrum · Signal"));
                    disconnectKey(canvas, KeyEvent.VK_DELETE);
                    assertNull(graph.incoming(spectrum.id(), 0));
                    assertEquals(new Workflow.Wire(input.id(), compare.id(), 0), graph.incoming(compare.id(), 0));
                    assertEquals(snapshot.blocks(), graph.snapshot().blocks());
                    assertTrue(editor.needsSave());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void backspaceDisconnectsAnElkRoutedWire() throws Exception {
        var graph = Workflow.read(EXAMPLE);
        var old = graph.snapshot();
        var wire = graph.incoming("compare", 1);
        var edge = WorkflowLayout.compute(graph.snapshot()).edges().get(wire).getSections().getFirst();
        var point = new Point((int) Math.round(edge.getEndX()) - 11, (int) Math.round(edge.getEndY()));
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, EXAMPLE, worker, () -> {});
                try {
                    var view = editor.view();
                    view.setSize(1180, 790);
                    layout(view);
                    var canvas = canvas(view);
                    mouse(canvas, MouseEvent.MOUSE_PRESSED, point);
                    assertTrue(hasStatus(view, "Delete to disconnect Before / after · After"));
                    disconnectKey(canvas, KeyEvent.VK_BACK_SPACE);
                    assertNull(graph.incoming("compare", 1));
                    assertEquals("wav", graph.incoming("compare", 0).from());
                    var disconnected = graph.snapshot();
                    historyKey(canvas, false);
                    assertEquals(old, graph.snapshot());
                    assertFalse(editor.needsSave());
                    historyKey(canvas, true);
                    assertEquals(disconnected, graph.snapshot());
                    historyKey(canvas, false);
                    disconnectKey(canvas, KeyEvent.VK_DELETE);
                    assertFalse(editor.canRedo());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void deleteRemovesTheSelectedBlockAndItsAttachedWires() throws Exception {
        var graph = Workflow.read(EXAMPLE);
        var old = graph.snapshot();
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, EXAMPLE, worker, () -> {});
                try {
                    var view = editor.view();
                    view.setSize(1180, 790);
                    layout(view);
                    var tile = button(view, "IIR notch").getParent();
                    mouse(tile, MouseEvent.MOUSE_PRESSED, new Point(14, 33));
                    mouse(tile, MouseEvent.MOUSE_RELEASED, new Point(14, 33));
                    assertTrue(hasStatus(view, "IIR notch"));

                    var canvas = canvas(view);
                    var delete = canvas.getInputMap(JComponent.WHEN_ANCESTOR_OF_FOCUSED_COMPONENT)
                            .get(KeyStroke.getKeyStroke(KeyEvent.VK_DELETE, 0));
                    assertEquals(canvas.getInputMap(JComponent.WHEN_FOCUSED)
                            .get(KeyStroke.getKeyStroke(KeyEvent.VK_BACK_SPACE, 0)), delete);
                    canvas.getActionMap().get(delete).actionPerformed(new ActionEvent(canvas, 0, "Delete"));

                    assertEquals(old.blocks().stream().map(Workflow.Block::id).filter(id -> !id.equals("notch")).toList(),
                            graph.snapshot().blocks().stream().map(Workflow.Block::id).toList());
                    assertEquals(old.wires().stream().filter(wire -> !wire.from().equals("notch") && !wire.to().equals("notch")).toList(),
                            graph.snapshot().wires());
                    assertTrue(editor.needsSave());
                    var deleted = graph.snapshot();
                    historyKey(canvas, false);
                    assertEquals(old, graph.snapshot());
                    assertFalse(editor.needsSave());
                    historyKey(canvas, true);
                    assertEquals(deleted, graph.snapshot());
                    assertTrue(editor.needsSave());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void undoKeepsRecordingPathsValidAfterSaveAs(@TempDir Path directory) throws Exception {
        var graph = Workflow.read(EXAMPLE);
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, EXAMPLE, worker, () -> {});
                try {
                    var view = editor.view();
                    button(view, "Audio Input").doClick(0);
                    button(view, "Delete block").doClick(0);
                    var target = directory.resolve("saved.workflow.json");
                    assertDoesNotThrow(() -> editor.save(target));
                    assertFalse(editor.needsSave());
                    editor.undo();
                    assertEquals(EXAMPLE.getParent().resolve("stereo-vstup.wav"), Path.of(graph.block("wav").file()));
                    assertTrue(editor.needsSave());
                    editor.redo();
                    assertFalse(editor.needsSave());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void aBlockDragIsOneUndoableEdit() throws Exception {
        var graph = Workflow.read(EXAMPLE);
        var old = graph.snapshot();
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, EXAMPLE, worker, () -> {});
                try {
                    var view = editor.view();
                    view.setSize(1180, 790);
                    layout(view);
                    var title = button(view, "IIR notch");
                    mouse(title, MouseEvent.MOUSE_PRESSED, new Point(10, 10));
                    mouse(title, MouseEvent.MOUSE_DRAGGED, new Point(30, 20));
                    mouse(title, MouseEvent.MOUSE_DRAGGED, new Point(30, 20));
                    mouse(title, MouseEvent.MOUSE_RELEASED, new Point(10, 10));
                    var moved = graph.snapshot();
                    assertFalse(old.equals(moved));
                    var original = old.blocks().stream().filter(block -> block.id().equals("notch")).findFirst().orElseThrow();
                    assertEquals(original.x() + 40, graph.block("notch").x());
                    assertEquals(original.y() + 20, graph.block("notch").y());
                    assertEquals(old.wires(), moved.wires());
                    editor.undo();
                    assertEquals(old, graph.snapshot());
                    assertFalse(editor.canUndo());
                    editor.redo();
                    assertEquals(moved, graph.snapshot());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void droppingATargetReordersItsSourceOutletsInBothDirections() throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            for (boolean down : new boolean[]{false, true}) SwingUtilities.invokeAndWait(() -> {
                var graph = new Workflow();
                graph.setVertical(down);
                var wav = graph.add(WorkflowCatalog.WAV, down ? 180 : 30, down ? 30 : 180);
                var spectrum = graph.add(WorkflowCatalog.SPECTRUM, down ? 50 : 340, down ? 340 : 50);
                var compare = graph.add(WorkflowCatalog.COMPARE, down ? 260 : 340, down ? 340 : 260);
                graph.connect(wav.id(), compare.id(), 1);
                graph.connect(wav.id(), spectrum.id(), 0);
                graph.connect(wav.id(), compare.id(), 0);
                var before = graph.snapshot();
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    var view = editor.view();
                    view.setSize(1180, 790);
                    layout(view);
                    var title = button(view, "Spectrum");
                    var spectrumOutlet = port(view, "Audio Input Output Stereo · Spectrum · Signal");
                    var beforeOutlet = port(view, "Audio Input Output Stereo · Before / after · Before");
                    var afterOutlet = port(view, "Audio Input Output Stereo · Before / after · After");
                    var positions = List.of(spectrumOutlet.getLocation(), beforeOutlet.getLocation(), afterOutlet.getLocation());
                    assertAscending(positions, down);

                    mouse(title, MouseEvent.MOUSE_PRESSED, new Point(10, 10));
                    mouse(title, MouseEvent.MOUSE_DRAGGED, down ? new Point(365, 10) : new Point(10, 365));
                    var moved = graph.snapshot();
                    assertEquals(positions,
                            List.of(spectrumOutlet.getLocation(), beforeOutlet.getLocation(), afterOutlet.getLocation()));
                    mouse(title, MouseEvent.MOUSE_RELEASED, new Point(10, 10));
                    assertEquals(moved, graph.snapshot());
                    assertEquals(before.wires(), moved.wires());
                    assertEquals(wav, graph.block(wav.id()));
                    assertEquals(compare, graph.block(compare.id()));
                    assertEquals(spectrum.moveTo(down ? 405 : 340, down ? 340 : 405), graph.block(spectrum.id()));
                    assertEquals(positions,
                            List.of(beforeOutlet.getLocation(), afterOutlet.getLocation(), spectrumOutlet.getLocation()));

                    var canvas = canvas(view);
                    var onWire = new Point(spectrumOutlet.getX() + spectrumOutlet.getWidth() / 2 + (down ? 0 : 11),
                            spectrumOutlet.getY() + spectrumOutlet.getHeight() / 2 + (down ? 11 : 0));
                    mouse(canvas, MouseEvent.MOUSE_PRESSED, onWire);
                    assertTrue(hasStatus(view, "Delete to disconnect Spectrum · Signal"));

                    editor.undo();
                    assertEquals(before, graph.snapshot());
                    assertEquals(positions.getFirst(), port(view, "Audio Input Output Stereo · Spectrum · Signal").getLocation());
                    editor.redo();
                    assertEquals(moved, graph.snapshot());
                    assertEquals(positions.getLast(), port(view, "Audio Input Output Stereo · Spectrum · Signal").getLocation());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void droppingASourceReordersItsTargetInputsWithoutChangingTheirRoles() throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            for (boolean down : new boolean[]{false, true}) SwingUtilities.invokeAndWait(() -> {
                var graph = new Workflow();
                graph.setVertical(down);
                var wav = graph.add(WorkflowCatalog.WAV, down ? 120 : 30, down ? 30 : 120);
                var notch = graph.add(WorkflowCatalog.NOTCH, down ? 270 : 30, down ? 30 : 270);
                var compare = graph.add(WorkflowCatalog.COMPARE, down ? 190 : 350, down ? 350 : 190);
                graph.connect(notch.id(), compare.id(), 1);
                graph.connect(wav.id(), compare.id(), 0);
                var before = graph.snapshot();
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    var view = editor.view();
                    view.setSize(1180, 790);
                    layout(view);
                    var beforeInput = port(view, "Before / after Input Before Sampled signal");
                    var afterInput = port(view, "Before / after Input After Sampled signal");
                    var positions = List.of(beforeInput.getLocation(), afterInput.getLocation());
                    assertAscending(positions, down);

                    var title = button(view, "IIR notch");
                    mouse(title, MouseEvent.MOUSE_PRESSED, new Point(10, 10));
                    mouse(title, MouseEvent.MOUSE_DRAGGED, down ? new Point(-200, 10) : new Point(10, -200));
                    var moved = graph.snapshot();
                    assertEquals(positions, List.of(beforeInput.getLocation(), afterInput.getLocation()));
                    mouse(title, MouseEvent.MOUSE_RELEASED, new Point(10, 10));

                    assertEquals(moved, graph.snapshot());
                    assertEquals(before.wires(), moved.wires());
                    assertEquals(wav, graph.block(wav.id()));
                    assertEquals(compare, graph.block(compare.id()));
                    assertEquals(notch.moveTo(down ? 60 : 30, down ? 30 : 60), graph.block(notch.id()));
                    assertEquals(positions, List.of(afterInput.getLocation(), beforeInput.getLocation()));

                    var canvas = canvas(view);
                    var onWire = new Point(afterInput.getX() + afterInput.getWidth() / 2 - (down ? 0 : 11),
                            afterInput.getY() + afterInput.getHeight() / 2 - (down ? 11 : 0));
                    mouse(canvas, MouseEvent.MOUSE_PRESSED, onWire);
                    assertTrue(hasStatus(view, "Delete to disconnect Before / after · After"));

                    editor.undo();
                    assertEquals(before, graph.snapshot());
                    assertEquals(positions.getLast(), port(view, "Before / after Input After Sampled signal").getLocation());
                    editor.redo();
                    assertEquals(moved, graph.snapshot());
                    assertEquals(positions.getFirst(), port(view, "Before / after Input After Sampled signal").getLocation());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void draggingAWireBendKeepsBlocksFixedAndSurvivesSaving(@TempDir Path directory) throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            for (boolean down : new boolean[]{false, true}) SwingUtilities.invokeAndWait(() -> {
                var graph = assertDoesNotThrow(() -> Workflow.read(EXAMPLE));
                var editor = new WorkflowEditor(graph, EXAMPLE, worker, () -> {});
                try {
                    var view = editor.view();
                    view.setSize(1180, 790);
                    layout(view);
                    if (down) components(view).filter(JToggleButton.class::isInstance)
                            .map(JToggleButton.class::cast).filter(toggle -> "Arrange ↓".equals(toggle.getText()))
                            .findFirst().orElseThrow().doClick(0);
                    var state = graph.snapshot();
                    var wire = graph.incoming("compare", 0);
                    var layout = WorkflowLayout.compute(state);
                    var section = layout.edges().get(wire).getSections().getFirst();
                    var corner = section.getBendPoints().getFirst();
                    var bend = new Point((int) Math.round(corner.getX()), (int) Math.round(corner.getY()));
                    var nearInput = new Point((int) Math.round(section.getEndX()) - (down ? 0 : 11),
                            (int) Math.round(section.getEndY()) - (down ? 11 : 0));
                    var canvas = canvas(view);
                    mouse(canvas, MouseEvent.MOUSE_PRESSED, nearInput);
                    mouse(canvas, MouseEvent.MOUSE_RELEASED, nearInput);
                    assertTrue(hasStatus(view, "Delete to disconnect Before / after · Before"));

                    var destination = new Point(bend.x + 45, bend.y + 35);
                    mouse(canvas, MouseEvent.MOUSE_PRESSED, bend);
                    mouse(canvas, MouseEvent.MOUSE_DRAGGED, destination);
                    assertEquals(state, graph.snapshot());
                    view.getActionMap().get("cancelConnection").actionPerformed(new ActionEvent(view, 0, "escape"));
                    mouse(canvas, MouseEvent.MOUSE_RELEASED, destination);
                    assertEquals(state, graph.snapshot());

                    mouse(canvas, MouseEvent.MOUSE_PRESSED, bend);
                    mouse(canvas, MouseEvent.MOUSE_DRAGGED, destination);
                    mouse(canvas, MouseEvent.MOUSE_RELEASED, destination);
                    assertEquals(state.blocks(), graph.snapshot().blocks());
                    assertEquals(state.wires(), graph.snapshot().wires());
                    assertTrue(graph.route(wire).bends().contains(new WireRoutes.Bend(destination.x, destination.y)));
                    assertTrue(editor.needsSave());
                    var edited = graph.snapshot();
                    editor.undo();
                    assertEquals(state, graph.snapshot());
                    editor.redo();
                    assertEquals(edited, graph.snapshot());

                    var target = directory.resolve(down ? "vertical.workflow.json" : "horizontal.workflow.json");
                    assertDoesNotThrow(() -> editor.save(target));
                    assertEquals(graph.snapshot(), assertDoesNotThrow(() -> Workflow.read(target)).snapshot());
                    assertFalse(editor.needsSave());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void legacySpectrumConnectionBecomesANotchParameter(@TempDir Path directory) throws Exception {
        var graph = Workflow.read(EXAMPLE);
        var json = JsonParser.parseString(Files.readString(EXAMPLE)).getAsJsonObject();
        for (var entry : json.getAsJsonArray("blocks")) {
            var block = entry.getAsJsonObject();
            if (block.get("id").getAsString().equals("spectrum")) block.addProperty("frequency", 840);
        }
        var wire = new JsonObject();
        wire.addProperty("from", "spectrum");
        wire.addProperty("to", "notch");
        wire.addProperty("input", 1);
        json.getAsJsonArray("wires").add(wire);
        var old = directory.resolve("legacy.workflow.json");
        Files.writeString(old, json.toString());
        var migrated = Workflow.read(old);
        assertEquals(840, migrated.block("notch").frequency());
        assertEquals(graph.snapshot().wires(), migrated.snapshot().wires());
        assertTrue(migrated.block("spectrum").kind().outputs.isEmpty());
        assertEquals("WELCH", migrated.block("spectrum").parameters().get("method"));
    }

    @Test void originalVersionOpensWithItsManualRouteAndSavesTheNamedPorts(@TempDir Path directory) throws Exception {
        var json = JsonParser.parseString(Files.readString(EXAMPLE)).getAsJsonObject();
        json.add("routes", JsonParser.parseString("""
                [{"wire":{"from":"notch","to":"compare","input":1},
                  "bends":[{"x":318,"y":260},{"x":480,"y":260},{"x":480,"y":110}]}]
                """));
        var old = directory.resolve("legacy-routed.workflow.json");
        Files.writeString(old, json.toString());
        var graph = Workflow.read(old);
        var original = Workflow.read(EXAMPLE).snapshot();
        var edited = graph.snapshot();
        assertEquals(original.blocks(), edited.blocks());
        assertEquals(original.wires(), edited.wires());
        var wire = graph.incoming("compare", 1);
        assertEquals(List.of(new WireRoutes.Bend(318, 260), new WireRoutes.Bend(480, 260), new WireRoutes.Bend(480, 110)),
                graph.route(wire).bends());
        var saved = directory.resolve("named-ports.workflow.json");
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, old, worker, () -> {});
                try {
                    editor.view().setSize(1180, 790);
                    layout(editor.view());
                    mouse(canvas(editor.view()), MouseEvent.MOUSE_PRESSED, new Point(390, 260));
                    assertTrue(hasStatus(editor.view(), "Delete to disconnect Before / after · After"));
                    assertFalse(editor.needsSave());
                    assertDoesNotThrow(() -> editor.save(saved));
                } finally {
                    editor.close();
                }
            });
        }
        var savedJson = JsonParser.parseString(Files.readString(saved)).getAsJsonObject();
        assertEquals(2, savedJson.get("version").getAsInt());
        var route = savedJson.getAsJsonArray("routes").get(0).getAsJsonObject().getAsJsonObject("wire");
        assertEquals("after", route.get("inputPort").getAsString());
        assertEquals("signal", route.get("outputPort").getAsString());
        assertEquals(edited, Workflow.read(saved).snapshot());
    }

    @Test void firStereoWorkflowProducesBothResponsesForEachMode() throws Exception {
        var graph = Workflow.read(FIR_EXAMPLE);
        var filters = List.of(
                new String[]{"BAND_STOP", "HAMMING", "0", "1000"},
                new String[]{"LOW_PASS", "HANN", "0", "4000"},
                new String[]{"HIGH_PASS", "BLACKMAN", "4000", "0"},
                new String[]{"BAND_PASS", "KAISER", "1000", "0"},
                new String[]{"LOW_PASS", "RECTANGULAR", "0", "4000"},
                new String[]{"BAND_PASS", "FLAT_TOP", "1000", "0"});
        for (var filter : filters) {
            var block = graph.block("fir");
            var options = new java.util.LinkedHashMap<>(block.parameters());
            options.put("mode", filter[0]);
            options.put("window", filter[1]);
            graph.update(block.withParameters(options));
            var results = WorkflowRun.evaluate(graph.snapshot(), FIR_EXAMPLE.getParent(), Map.of());
            results.forEach((id, node) -> assertNull(node.error(), id + " · " + filter[0]));
            var fir = results.get("fir");
            var impulse = (Figure.Plot) fir.figures().getFirst();
            var response = (Figure.Plot) fir.figures().getLast();
            assertEquals("Impulse response", impulse.title());
            assertEquals(511, impulse.y().length);
            assertEquals("Frequency response", response.title());
            assertEquals("Gain (dB)", response.yLabel());
            var source = results.get("wav").samples().signal();
            var filtered = results.get("play-filtered").samples().signal();
            assertEquals(source.sampleRate(), filtered.sampleRate());
            assertEquals(source.frames(), filtered.frames());
            double binWidth = response.x()[1];
            assertTrue(response.y()[(int) Math.round(Double.parseDouble(filter[2]) / binWidth)] > -1, filter[0]);
            assertTrue(response.y()[(int) Math.round(Double.parseDouble(filter[3]) / binWidth)] < -35, filter[0]);
            if (filter[0].equals("BAND_STOP")) {
                for (int channel = 0; channel < 2; channel++)
                    assertTrue(toneAmplitude(filtered, channel) < toneAmplitude(source, channel) / 100);
            }
        }
    }

    @Test void castInspectorAndCanvasFollowTheConnectedPort() throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var graph = new Workflow();
                var wav = graph.add(WorkflowCatalog.WAV, 0, 0);
                graph.add(WorkflowCatalog.TABLE_TENSOR, 0, 120);
                graph.add(WorkflowCatalog.WORKFLOW_INPUT, 0, 240);
                var cast = graph.add(WorkflowCatalog.CAST, 220, 0);
                graph.connect(wav.id(), cast.id(), 0);
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    editor.select(cast.id());
                    var view = editor.view();
                    var form = component(view, JTabbedPane.class).getSelectedComponent();
                    assertTrue(hasStatus(form, "FLOAT64"));
                    var output = control(form, JComboBox.class, "Output data type");
                    assertEquals("Zachovat", output.getSelectedItem().toString());
                    output.setSelectedItem(new WorkflowCatalog.Choice("FLOAT16", "FLOAT16"));
                    button(form, "Apply parameters").doClick(0);
                    assertTrue(hasStatus(canvas(view), "FLOAT64 → FLOAT16"));
                    port(view, "Table to Tensor Output Tensor").doClick(0);
                    port(view, "Cast Input Value Signal or tensor").doClick(0);
                    assertTrue(hasStatus(form, "FLOAT32"));
                    assertTrue(hasStatus(canvas(view), "FLOAT32 → FLOAT16"));
                    assertEquals("FLOAT16", control(form, JComboBox.class, "Output data type").getSelectedItem().toString());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void tensorTransformTileShowsAnExplicitPrecisionChange() throws Exception {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var transform = graph.add(WorkflowCatalog.TENSOR_TRANSFORM, 200, 0, Map.of("dtype", "FLOAT64"));
        graph.connect(source.id(), "tensor", transform.id(), 0);
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    var tile = button(canvas(editor.view()), "Tensor Inspect / Transform").getParent();
                    assertTrue(hasStatus(tile, "FLOAT32 → FLOAT64") || hasStatus(tile, "F32 → F64"));
                } finally {
                    editor.close();
                }
            });
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"FLOAT32", "FLOAT64"})
    void featureScalingTileShowsTheConnectedPrecision(String type) throws Exception {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.TABLE_TENSOR, 0, 0);
        var cast = graph.add(WorkflowCatalog.CAST, 200, 0, Map.of("dtype", type));
        var scale = graph.add(WorkflowCatalog.FEATURE_SCALING, 400, 0);
        graph.connect(source.id(), "tensor", cast.id(), 0);
        graph.connect(cast.id(), "value", scale.id(), 0);
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    var tile = button(canvas(editor.view()), scale.kind().label).getParent();
                    assertTrue(hasStatus(tile, type));
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void signalTilesShowTypesFromTheirOwnPortsAndRefreshAfterEditingCast() throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            for (boolean down : List.of(false, true)) SwingUtilities.invokeAndWait(() -> {
                var graph = new Workflow();
                graph.setVertical(down);
                var wav = graph.add(WorkflowCatalog.WAV, 20, 20);
                var cast = graph.add(WorkflowCatalog.CAST, 200, 20, Map.of("dtype", "FLOAT32"));
                var gain = graph.add(WorkflowCatalog.GAIN, 450, 20);
                var align = graph.add(WorkflowCatalog.ALIGN_SIGNALS, 450, 150);
                var view = graph.add(WorkflowCatalog.WAVEFORM, 650, 150);
                var audio = graph.add(WorkflowCatalog.AUDIO_OUTPUT, 650, 20);
                var filter = graph.add(WorkflowCatalog.KALMAN_FILTER, 450, 260);
                var smoother = graph.add(WorkflowCatalog.KALMAN_SMOOTHER, 650, 260);
                graph.add(WorkflowCatalog.WORKFLOW_INPUT, 20, 150);
                graph.connect(wav.id(), cast.id(), 0);
                graph.connect(cast.id(), "value", gain.id(), 0);
                graph.connect(wav.id(), align.id(), 0);
                graph.connect(gain.id(), align.id(), 1);
                graph.connect(align.id(), "b", view.id(), 0);
                graph.connect(align.id(), "a", audio.id(), 0);
                graph.connect(cast.id(), "value", filter.id(), 0);
                graph.connect(cast.id(), "value", smoother.id(), 0);
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    editor.view().setSize(1180, 790);
                    layout(editor.view());
                    var diagram = canvas(editor.view());
                    assertTrue(hasStatus(button(diagram, "Audio Input").getParent(), "FLOAT64"));
                    var gainTile = button(diagram, "Gain").getParent();
                    var kalmanTiles = List.of(button(diagram, "Kalman Filter").getParent(), button(diagram, "Kalman Smoother").getParent());
                    for (var tile : kalmanTiles) assertTrue(hasStatus(tile, "FLOAT32 → FLOAT64"));
                    assertTrue(hasStatus(gainTile, "0.0 dB"));
                    assertTrue(hasStatus(gainTile, "FLOAT32"));
                    var alignTile = button(diagram, "Align Signals").getParent();
                    var alignTypes = components(alignTile).filter(JLabel.class::isInstance).map(JLabel.class::cast)
                            .filter(l -> "Output A · FLOAT64 | Output B · FLOAT32".equals(l.getToolTipText())).findFirst().orElseThrow();
                    assertTrue(List.of("FLOAT64 / FLOAT32", "F64 / F32").contains(alignTypes.getText()));
                    assertTrue(port(diagram, "Align Signals Output B Stereo · Waveform · Signal").getToolTipText().contains("FLOAT32"));
                    var sink = button(diagram, "Waveform").getParent();
                    assertTrue(hasStatus(sink, "FLOAT32"));
                    for (var tile : List.of(sink, button(diagram, "Audio Output").getParent())) {
                        var dtype = components(tile).filter(JLabel.class::isInstance).map(JLabel.class::cast)
                                .filter(label -> label.getText().startsWith("FLOAT")).findFirst().orElseThrow();
                        assertTrue(dtype.getParent().getHeight() >= dtype.getY() + dtype.getPreferredSize().height,
                                () -> dtype.getToolTipText() + " at " + dtype.getBounds() + " inside " + dtype.getParent().getBounds());
                        assertTrue(dtype.getWidth() >= dtype.getPreferredSize().width);
                        assertTrue(dtype.getHeight() >= dtype.getPreferredSize().height);
                    }

                    editor.select(cast.id());
                    var form = component(editor.view(), JTabbedPane.class).getSelectedComponent();
                    control(form, JComboBox.class, "Output data type").setSelectedIndex(0);
                    button(form, "Apply parameters").doClick(0);
                    assertTrue(hasStatus(gainTile, "FLOAT64"));
                    assertTrue(hasStatus(sink, "FLOAT64"));
                    for (var tile : kalmanTiles) assertTrue(hasStatus(tile, "FLOAT64"));
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void firCatalogAddsTheBlockAndTheInspectorUsesItsParameterDefinitions() throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var graph = new Workflow();
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    var tree = component(editor.view(), JTree.class);
                    for (int i = 0; i < tree.getRowCount(); i++) {
                        var path = tree.getPathForRow(i);
                        if ("Low-pass".equals(path.getLastPathComponent().toString())
                                && "FIR".equals(path.getParentPath().getLastPathComponent().toString()))
                            tree.setSelectionPath(path);
                    }
                    var selected = tree.getSelectionPath();
                    assertEquals("FIR", selected.getParentPath().getLastPathComponent().toString());
                    assertEquals("Filters", selected.getParentPath().getParentPath().getLastPathComponent().toString());
                    button(editor.view(), "Add block").doClick(0);
                    assertEquals(WorkflowCatalog.FIR, graph.snapshot().blocks().getFirst().kind());

                    var form = component(editor.view(), JTabbedPane.class).getSelectedComponent();
                    var mode = control(form, JComboBox.class, "Filter type");
                    var window = control(form, JComboBox.class, "Window");
                    var upper = control(form, JSpinner.class, "Upper edge (Hz)");
                    var beta = control(form, JSpinner.class, "Kaiser beta");
                    assertEquals(4, mode.getItemCount());
                    assertEquals(6, window.getItemCount());
                    assertFalse(upper.isEnabled());
                    assertFalse(beta.isEnabled());
                    mode.setSelectedIndex(3);
                    window.setSelectedIndex(5);
                    assertTrue(upper.isEnabled());
                    assertTrue(beta.isEnabled());
                    var defaults = graph.snapshot();
                    upper.setValue(800.0);
                    button(form, "Apply parameters").doClick(0);
                    assertEquals(defaults, graph.snapshot());
                    assertTrue(hasStatus(editor.view(), "The upper band edge must exceed the lower band edge."));
                    upper.setValue(1100.0);
                    button(form, "Apply parameters").doClick(0);
                    var saved = graph.snapshot().blocks().getFirst().parameters();
                    assertEquals("BAND_STOP", saved.get("mode"));
                    assertEquals("KAISER", saved.get("window"));
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void iirPresetsSelectTheModeAndKeepNotchInTheSameGroup() throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var graph = new Workflow();
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    var tree = component(editor.view(), JTree.class);
                    var iirChoices = new ArrayList<String>();
                    for (int i = 0; i < tree.getRowCount(); i++) {
                        var path = tree.getPathForRow(i);
                        if (path.getPathCount() < 5 || !"IIR".equals(path.getParentPath().getLastPathComponent().toString()))
                            continue;
                        var name = path.getLastPathComponent().toString();
                        iirChoices.add(name);
                        if ("High-pass".equals(name)) tree.setSelectionPath(path);
                    }
                    assertEquals(List.of("Low-pass", "High-pass", "Band-pass", "Band-stop", "Notch", "Peak", "Comb"), iirChoices);
                    button(editor.view(), "Add block").doClick(0);
                    var block = graph.snapshot().blocks().getFirst();
                    assertEquals(WorkflowCatalog.BUTTERWORTH, block.kind());
                    assertEquals("HIGH_PASS", block.parameters().get("mode"));
                    assertEquals("BUTTERWORTH", block.parameters().get("family"));
                    var form = component(editor.view(), JTabbedPane.class).getSelectedComponent();
                    assertEquals(5, control(form, JComboBox.class, "Design family").getItemCount());
                } finally {
                    editor.close();
                }
            });
        }
    }

    @Test void splitOutputsKeepTheirNamesWhenReconnectedAndSaved(@TempDir Path directory) throws Exception {
        var graph = new Workflow();
        var split = graph.add(WorkflowCatalog.SPLIT, 40, 100);
        var join = graph.add(WorkflowCatalog.JOIN, 370, 140);
        var wav = graph.add(WorkflowCatalog.WAV, 40, 240);
        assertThrows(IllegalArgumentException.class, () -> graph.connect(wav.id(), join.id(), 0));
        assertThrows(IllegalArgumentException.class, () -> graph.connect(split.id(), "left", split.id(), 0));
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    var view = editor.view();
                    view.setSize(1180, 790);
                    layout(view);
                    port(view, "Split Channels Output Right Mono").doClick(0);
                    port(view, "Join Channels Input Left Mono").doClick(0);
                    assertEquals("right", graph.incoming(join.id(), 0).output());
                    layout(view);
                    var from = port(view, "Split Channels Output Left Mono");
                    var to = port(view, "Join Channels Input Left Mono");
                    var start = new Point(from.getWidth() / 2, from.getHeight() / 2);
                    var drop = SwingUtilities.convertPoint(to, to.getWidth() / 2, to.getHeight() / 2, from);
                    mouse(from, MouseEvent.MOUSE_PRESSED, start);
                    mouse(from, MouseEvent.MOUSE_DRAGGED, drop);
                    mouse(from, MouseEvent.MOUSE_RELEASED, drop);
                    assertEquals("left", graph.incoming(join.id(), 0).output());
                    editor.undo();
                    assertEquals("right", graph.incoming(join.id(), 0).output());
                } finally {
                    editor.close();
                }
            });
        }
        var wire = graph.incoming(join.id(), 0);
        graph.setRoute(new Workflow.ManualRoute(wire, List.of(new WireRoutes.Bend(250, 140))));
        var path = directory.resolve("channels.workflow.json");
        Workflow.write(path, graph.snapshot());
        assertEquals(graph.snapshot(), Workflow.read(path).snapshot());
    }

    @Test void channelMixWorkflowAlignsTheOriginalLeftChannelWithTheFir(@TempDir Path directory) throws Exception {
        var fixture = EXAMPLE.resolveSibling("channel-mix.workflow.json");
        var graph = Workflow.read(fixture);
        var saved = directory.resolve("channel-mix.workflow.json");
        Workflow.write(saved, graph.snapshot());
        assertEquals(graph.snapshot(), Workflow.read(saved).snapshot());
        var results = WorkflowRun.evaluate(graph.snapshot(), fixture.getParent(), Map.of());
        results.forEach((id, node) -> assertNull(node.error(), id));
        var input = results.get("wav").samples().signal();
        var rawLeft = results.get("split").atOutput("left").samples().signal();
        var rawRight = results.get("split").atOutput("right").samples().signal();
        var fir = results.get("fir-left").samples().signal();
        var left = results.get("gain").samples().signal();
        var right = results.get("iir-right").samples().signal();
        var delayed = results.get("delay").samples().signal();
        var dry = results.get("dry-join").samples().signal();
        var joined = results.get("join").samples().signal();
        var mixed = results.get("mix").samples().signal();
        int samples = Integer.parseInt(graph.block("delay").parameters().get("samples"));
        int taps = Integer.parseInt(graph.block("fir-left").parameters().get("taps"));
        assertEquals((taps - 1) / 2, samples);
        var lag = results.get("correlation").lag();
        assertEquals(samples, lag.samples());
        assertEquals(7.9375, lag.milliseconds(), 1e-12);
        assertEquals(Integer.toString(samples), graph.block("correlation").parameters().get("referenceLag"));
        var corr = (Figure.Plot) results.get("correlation").figures().getFirst();
        assertEquals(samples, corr.x()[corr.markedIndices()[0]]);
        assertEquals(.75848, corr.y()[corr.markedIndices()[0]], 1e-5);
        var aligned = results.get("align-signals");
        assertArrayEquals(delayed.samples(), aligned.atOutput("a").samples().signal().samples(), 1e-12);
        assertArrayEquals(fir.samples(), aligned.atOutput("b").samples().signal().samples(), 1e-12);
        var residual = results.get("difference").samples().signal();
        assertEquals(1, results.get("difference").figures().size());
        assertEquals(input.frames(), residual.frames());
        assertEquals(input.sources(), residual.sources());
        var metrics = (Figure.SignalMetrics) results.get("metrics").figures().getFirst();
        assertEquals(List.of("A · Split Channels · Left", "B · FIR Filter", "C · Difference"),
                metrics.rows().stream().map(Figure.MetricRow::signal).toList());
        var measured = List.of(rawLeft, fir, residual);
        for (int i = 0; i < measured.size(); i++) {
            double[] values = measured.get(i).samples();
            var row = metrics.rows().get(i);
            assertEquals(Math.sqrt(Arrays.stream(values).map(value -> value * value).average().orElseThrow()), row.rms(), 1e-12);
            assertEquals(Arrays.stream(values).map(Math::abs).max().orElseThrow(), row.peak(), 1e-12);
        }
        var impulse = (Figure.Plot) results.get("fir-left").figures().getFirst();
        assertEquals(1000 * samples / (double) input.sampleRate(), impulse.x()[samples], 1e-12);
        assertEquals(Arrays.stream(impulse.y()).max().orElseThrow(), impulse.y()[samples], 1e-12);
        assertEquals(rawLeft.frames(), delayed.frames());
        assertEquals(rawLeft.sampleRate(), delayed.sampleRate());
        assertEquals(rawLeft.sources(), delayed.sources());
        assertEquals(1, fir.channels());
        assertEquals(1, right.channels());
        assertEquals(2, mixed.channels());
        assertEquals(input.frames(), mixed.frames());
        assertEquals(input.sampleRate(), mixed.sampleRate());
        assertEquals(input.sources(), mixed.sources());
        assertEquals(2, results.get("waveform").figures().size());
        var alignment = results.get("alignment").figures();
        assertEquals(1, alignment.size());
        var overlay = (Figure.PlotLines) alignment.getFirst();
        assertEquals(List.of("A · Split Channels · Left", "B · Delay", "C · FIR Filter"), overlay.names());
        assertEquals("Time (ms)", overlay.xLabel());
        assertEquals(3, overlay.y().length);
        int start = (int) Math.round(overlay.x()[0] * input.sampleRate() / 1000);
        int end = start + overlay.x().length;
        assertEquals(1000 * (end - 1) / (double) input.sampleRate(), overlay.x()[overlay.x().length - 1], 1e-12);
        assertArrayEquals(Arrays.copyOfRange(rawLeft.samples(), start, end), overlay.y()[0]);
        assertArrayEquals(Arrays.copyOfRange(delayed.samples(), start, end), overlay.y()[1]);
        assertArrayEquals(Arrays.copyOfRange(fir.samples(), start, end), overlay.y()[2]);
        graph.disconnect("alignment", 2);
        graph.connect("wav", "alignment", 0);
        graph.connect("join", "alignment", 1);
        var unaffected = new java.util.HashMap<>(results);
        unaffected.remove("alignment");
        var rewired = WorkflowRun.evaluate(graph.snapshot(), fixture.getParent(), unaffected).get("alignment");
        assertNull(rewired.error());
        assertEquals(2, rewired.figures().size());
        var rightOverlay = (Figure.PlotLines) rewired.figures().get(1);
        assertEquals(List.of("A · Audio Input", "B · Join Channels"), rightOverlay.names());
        assertEquals("Right waveform", rightOverlay.title());
        assertEquals(input.sampleAt(2 * start + 1), rightOverlay.y()[0][0]);
        var shortDelay = new WorkflowSignal.Samples(delayed.sources(), delayed.sampleRate(), 1, new double[]{0});
        assertThrows(IllegalArgumentException.class, () -> WorkflowSignal.overlay(overlay.names(), rawLeft, shortDelay, fir));
        assertEquals(new Workflow.Wire("split", "left", "spectrum-comparison", 0), graph.incoming("spectrum-comparison", 0));
        var spectra = (Figure.SpectrumComparison) results.get("spectrum-comparison").figures().getFirst();
        var welch = spectra.welch();
        var periodogram = spectra.periodogram();
        var amplitude = spectra.amplitude();
        assertEquals("PSD (dB/Hz)", welch.yLabel());
        assertEquals("PSD (dB/Hz)", periodogram.yLabel());
        assertEquals("Amplitude", amplitude.yLabel());
        assertTrue(periodogram.x()[1] < welch.x()[1]);
        assertArrayEquals(periodogram.x(), amplitude.x());
        int interference = (int) Math.round(1000 / amplitude.x()[1]);
        assertTrue(amplitude.y()[0][interference] > .15);
        SwingUtilities.invokeAndWait(() -> {
            var charts = components(Figures.render(spectra)).filter(ChartPanel.class::isInstance)
                    .map(ChartPanel.class::cast).toList();
            var psdPlot = charts.getFirst().getChart().getXYPlot();
            var amplitudePlot = charts.getLast().getChart().getXYPlot();
            assertEquals(List.of("PSD (dB/Hz)", "Amplitude"),
                    charts.stream().map(panel -> panel.getChart().getXYPlot().getRangeAxis().getLabel()).toList());
            var psd = psdPlot.getDataset();
            assertEquals(2, psd.getSeriesCount());
            assertEquals("Welch PSD", psd.getSeriesKey(0));
            assertEquals("Periodogram", psd.getSeriesKey(1));
            assertEquals(welch.x().length, psd.getItemCount(0));
            assertEquals(periodogram.x().length, psd.getItemCount(1));
            assertEquals(welch.x()[1], psd.getXValue(0, 1));
            assertEquals(periodogram.x()[1], psd.getXValue(1, 1));

            var psdFrequency = psdPlot.getDomainAxis();
            var amplitudeFrequency = amplitudePlot.getDomainAxis();
            var fullBand = psdFrequency.getRange();
            var amplitudeRange = amplitudePlot.getRangeAxis().getRange();
            psdFrequency.setRange(900, 1100);
            psdPlot.getRangeAxis().setRange(-80, -10);
            assertEquals(psdFrequency.getRange(), amplitudeFrequency.getRange());
            assertEquals(amplitudeRange, amplitudePlot.getRangeAxis().getRange());
            amplitudeFrequency.setRange(975, 1025);
            assertEquals(amplitudeFrequency.getRange(), psdFrequency.getRange());
            for (var chart : charts) {
                psdFrequency.setRange(900, 1100);
                chart.restoreAutoDomainBounds();
                assertTrue(psdFrequency.isAutoRange());
                assertTrue(amplitudeFrequency.isAutoRange());
                assertEquals(fullBand, psdFrequency.getRange());
                assertEquals(fullBand, amplitudeFrequency.getRange());
            }
        });
        assertFalse(Arrays.equals(rawLeft.samples(), fir.samples()));
        assertFalse(Arrays.equals(rawRight.samples(), right.samples()));
        for (int sample = 0; sample < input.frames(); sample += 49) {
            int frame = 2 * sample;
            assertEquals(input.sampleAt(frame), rawLeft.sampleAt(sample));
            assertEquals(input.sampleAt(frame + 1), rawRight.sampleAt(sample));
            assertEquals(sample < samples ? 0 : rawLeft.sampleAt(sample - samples), delayed.sampleAt(sample));
            assertEquals(delayed.sampleAt(sample) - fir.sampleAt(sample), residual.sampleAt(sample), 1e-12);
            assertEquals(delayed.sampleAt(sample), dry.sampleAt(frame));
            assertEquals(rawRight.sampleAt(sample), dry.sampleAt(frame + 1));
            assertEquals(fir.sampleAt(sample) * Math.pow(10, -6.0 / 20), left.sampleAt(sample), 1e-12);
            assertEquals(left.sampleAt(sample), joined.sampleAt(frame));
            assertEquals(right.sampleAt(sample), joined.sampleAt(frame + 1));
            assertEquals((dry.sampleAt(frame) + joined.sampleAt(frame)) / 2, mixed.sampleAt(frame), 1e-12);
            assertEquals((dry.sampleAt(frame + 1) + joined.sampleAt(frame + 1)) / 2, mixed.sampleAt(frame + 1), 1e-12);
        }
        var cached = new java.util.LinkedHashMap<>(results);
        cached.remove("mix");
        var otherRate = new WorkflowSignal.Samples(joined.sources(), joined.sampleRate() / 2, 2, joined.samples());
        cached.put("join", new WorkflowRun.Node(new WorkflowRun.SignalOutput(otherRate, null), null, List.of(), null));
        var incompatible = WorkflowRun.evaluate(graph.snapshot(), fixture.getParent(), cached).get("mix");
        assertTrue(incompatible.error().contains("Use Resample"));
    }

    @Test void signalMetricsMeasuresStereoChannelsIndependentlyWithOneConnection() {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.GENERATOR, 20, 20);
        var metrics = graph.add(WorkflowCatalog.SIGNAL_METRICS, 200, 20);
        graph.connect(source.id(), metrics.id(), 0);
        var input = new WorkflowSignal.Samples(null, 16000, new double[]{-1e200, 1e-200, 5e199, 0});
        var sourceNode = new WorkflowRun.Node(new WorkflowRun.SignalOutput(input, null), null, List.of(), null);
        var result = WorkflowRun.evaluate(graph.snapshot(), EXAMPLE.getParent(), Map.of(source.id(), sourceNode)).get(metrics.id());
        assertNull(result.error());
        var rows = ((Figure.SignalMetrics) result.figures().getFirst()).rows();
        assertEquals(List.of("A · Signal Generator · Left", "A · Signal Generator · Right"),
                rows.stream().map(Figure.MetricRow::signal).toList());
        assertEquals(1e200, rows.getFirst().peak());
        assertEquals(Math.sqrt(.625), rows.getFirst().rms() / 1e200, 1e-12);
        assertEquals(1e-200, rows.getLast().peak());
        assertEquals(Math.sqrt(.5), rows.getLast().rms() / 1e-200, 1e-12);
    }

    @Test void signedLagDelaysTheEarlierBranchAndCannotBeWiredAsASignal() {
        var graph = new Workflow();
        var split = graph.add(WorkflowCatalog.SPLIT, 10, 10);
        var correlation = graph.add(WorkflowCatalog.CORRELATION, 210, 10);
        var align = graph.add(WorkflowCatalog.ALIGN_SIGNALS, 410, 10);
        var difference = graph.add(WorkflowCatalog.DIFFERENCE, 610, 10);
        for (var destination : List.of(correlation, align)) {
            graph.connect(split.id(), "left", destination.id(), 0);
            graph.connect(split.id(), "right", destination.id(), 1);
        }
        graph.connect(correlation.id(), "lag", align.id(), 2);
        graph.connect(align.id(), "a", difference.id(), 0);
        graph.connect(align.id(), "b", difference.id(), 1);
        assertThrows(IllegalArgumentException.class, () -> graph.connect(split.id(), "left", align.id(), 2));
        assertThrows(IllegalArgumentException.class, () -> graph.connect(correlation.id(), "lag", difference.id(), 0));
        var early = new double[64];
        early[8] = .8;
        early[19] = -.45;
        var late = new double[64];
        System.arraycopy(early, 0, late, 7, early.length - 7);
        var first = new WorkflowRun.SignalOutput(new WorkflowSignal.Samples(java.util.Set.of(), 16000, 1, early), null);
        var second = new WorkflowRun.SignalOutput(new WorkflowSignal.Samples(java.util.Set.of(), 16000, 1, late), null);
        for (int samples : new int[]{7, -7}) {
            var splitResult = new WorkflowRun.Node(null, null, List.of(), null, Map.of(
                    "left", samples > 0 ? first : second, "right", samples > 0 ? second : first));
            var results = WorkflowRun.evaluate(graph.snapshot(), EXAMPLE.getParent(), Map.of(split.id(), splitResult));
            results.forEach((id, node) -> assertNull(node.error(), id));
            assertEquals(new WorkflowValue.Lag(samples, 16000), results.get(correlation.id()).lag());
            assertArrayEquals(new double[64], results.get(difference.id()).samples().signal().samples(), 1e-12);
        }
    }

    @Test void spectralMaskWorkflowCarriesTypedFramesAndReconstructsTheRecording(@TempDir Path directory) throws Exception {
        var fixture = EXAMPLE.resolveSibling("stereo-spectral-mask.workflow.json");
        var graph = Workflow.read(fixture);
        var copy = directory.resolve("spectral-mask.workflow.json");
        Workflow.write(copy, graph.snapshot());
        assertEquals(graph.snapshot(), Workflow.read(copy).snapshot());
        assertThrows(IllegalArgumentException.class, () -> graph.connect("wav", "signal", "mask", 0));
        assertThrows(IllegalArgumentException.class, () -> graph.connect("stft", "frames", "output", 0));
        assertEquals(Workflow.Type.SIGNAL, graph.outputType("inverse", "signal"));
        assertDoesNotThrow(() -> graph.connect("inverse", "signal", "output", 0));
        var castTypes = Set.of(Workflow.Type.MONO, Workflow.Type.STEREO, Workflow.Type.SIGNAL, Workflow.Type.TENSOR);
        for (var expected : Workflow.Type.values())
            for (var actual : Workflow.Type.values())
                if ((!expected.signal() || !actual.signal()) && expected != Workflow.Type.FREQUENCY_DATA
                        && actual != Workflow.Type.FREQUENCY_DATA && expected != Workflow.Type.VALUE && actual != Workflow.Type.VALUE)
                    assertEquals(expected == actual || expected == Workflow.Type.SIGNAL_OR_TENSOR && castTypes.contains(actual)
                            || actual == Workflow.Type.SIGNAL_OR_TENSOR && castTypes.contains(expected)
                            || expected == Workflow.Type.TRAINING_SOURCE
                            && (actual == Workflow.Type.MODEL || actual == Workflow.Type.CHECKPOINT)
                            || expected == Workflow.Type.TRAINING_DATA
                            && (actual == Workflow.Type.DATASET || actual == Workflow.Type.CHARACTER_BATCHES), expected.accepts(actual));
        assertTrue(Workflow.Type.FREQUENCY_DATA.accepts(Workflow.Type.COMPLEX_SPECTRUM));
        assertTrue(Workflow.Type.TIME_FREQUENCY.accepts(Workflow.Type.FREQUENCY_DATA));
        assertFalse(Workflow.Type.FREQUENCY_DATA.accepts(Workflow.Type.SIGNAL));
        var results = WorkflowRun.evaluate(graph.snapshot(), fixture.getParent(), Map.of());
        results.forEach((id, node) -> assertNull(node.error(), id));
        var frames = (WorkflowValue.TimeFrequency) results.get("stft").value();
        assertEquals(1024, frames.windowSize());
        assertEquals(512, frames.hop());
        var original = results.get("wav").samples().signal();
        var filtered = results.get("inverse").samples().signal();
        assertEquals(original.frames(), filtered.frames());
        assertEquals(original.channels(), filtered.channels());
        assertEquals(original.sampleRate(), filtered.sampleRate());
        assertEquals(original.sources(), filtered.sources());
        for (int channel = 0; channel < original.channels(); channel++)
            assertTrue(amplitudeAt(filtered, channel, 1000) < .05 * amplitudeAt(original, channel, 1000));
        var mask = graph.block("mask");
        var parameters = new java.util.LinkedHashMap<>(mask.parameters());
        parameters.put("gainDb", "0");
        graph.update(mask.withParameters(parameters));
        var restored = WorkflowRun.evaluate(graph.snapshot(), fixture.getParent(),
                Map.of("wav", results.get("wav"), "stft", results.get("stft")));
        restored.forEach((id, node) -> assertNull(node.error(), id));
        assertArrayEquals(original.samples(), restored.get("inverse").samples().signal().samples(), 1e-10);
    }

    @Test void fftAmplitudePreservesPeakUnitsForStereoTonesDcAndNyquist() {
        int frames = 8192;
        var samples = new double[frames * 2];
        for (int i = 0; i < frames; i++) {
            samples[2 * i] = .125 + .5 * Math.cos(2 * Math.PI * 512 * i / frames);
            samples[2 * i + 1] = i % 2 == 0 ? .25 : -.25;
        }
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.GENERATOR, 20, 20);
        var spectrum = graph.add(WorkflowCatalog.SPECTRUM, 200, 20, Map.of("method", "FFT_AMPLITUDE"));
        graph.connect(source.id(), spectrum.id(), 0);
        var signal = new WorkflowSignal.Samples(null, frames, samples);
        var cache = Map.of(source.id(), new WorkflowRun.Node(new WorkflowRun.SignalOutput(signal, null), null, List.of(), null));
        var result = WorkflowRun.evaluate(graph.snapshot(), EXAMPLE.getParent(), cache).get(spectrum.id());
        assertNull(result.error());
        var plot = (Figure.PlotLines) result.figures().getFirst();
        assertEquals(List.of("Left", "Right"), plot.names());
        assertEquals(512, plot.x()[512], 1e-12);
        assertEquals(.5, plot.y()[0][512], 1e-12);
        assertEquals(.125, plot.y()[0][0], 1e-12);
        assertEquals(.25, plot.y()[1][frames / 2], 1e-12);
    }

    @Test void delayShiftsBothStereoChannelsWithoutChangingTheLength() {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.GENERATOR, 20, 20);
        var delay = graph.add(WorkflowCatalog.DELAY, 200, 20);
        graph.connect(source.id(), delay.id(), 0);
        assertThrows(IllegalArgumentException.class, () -> delay.withParameters(Map.of("samples", "-1")));
        var stereo = new WorkflowSignal.Samples(null, 16000, new double[]{1, -1, 2, -2, 3, -3});
        var sourceNode = new WorkflowRun.Node(new WorkflowRun.SignalOutput(stereo, null), null, List.of(), null);
        for (int frames : new int[]{0, 1, 3, Integer.MAX_VALUE}) {
            graph.update(delay.withParameters(Map.of("samples", Integer.toString(frames))));
            var result = WorkflowRun.evaluate(graph.snapshot(), EXAMPLE.getParent(), Map.of(source.id(), sourceNode))
                    .get(delay.id());
            assertNull(result.error());
            var actual = result.samples().signal();
            assertEquals(stereo.frames(), actual.frames());
            assertEquals(stereo.sampleRate(), actual.sampleRate());
            assertEquals(2, actual.channels());
            var expected = switch (frames) {
                case 0 -> stereo.samples();
                case 1 -> new double[]{0, 0, 1, -1, 2, -2};
                default -> new double[6];
            };
            assertArrayEquals(expected, actual.samples());
        }
    }

    @Test void generatedChirpCanBeViewedBeforeAndAfterLowPassFiltering(@TempDir Path directory) throws Exception {
        var fixture = FIR_EXAMPLE.getParent().getParent().resolve("signal-generator-fir.workflow.json");
        var graph = Workflow.read(fixture);
        var saved = directory.resolve("generated.workflow.json");
        Workflow.write(saved, graph.snapshot());
        var reopened = Workflow.read(saved).snapshot();
        assertEquals(graph.snapshot(), reopened);
        var results = WorkflowRun.evaluate(reopened, directory, Map.of());
        results.forEach((id, node) -> assertNull(node.error(), id));

        var generated = results.get("generator").samples().signal();
        var filtered = results.get("fir").samples().signal();
        assertTrue(generated.sources().isEmpty());
        assertEquals(8000, generated.sampleRate());
        assertEquals(16000, generated.frames());
        assertEquals(generated.frames(), filtered.frames());
        for (String id : List.of("waveform-before", "waveform-after", "spectrogram-before", "spectrogram-after")) {
            assertNull(results.get(id).samples());
            assertEquals(2, results.get(id).figures().size(), id);
        }

        for (int channel = 0; channel < 2; channel++) {
            var before = (Figure.PlotLines) results.get("waveform-before").figures().get(channel);
            var after = (Figure.PlotLines) results.get("waveform-after").figures().get(channel);
            assertArrayEquals(before.x(), after.x());
            assertFalse(Arrays.equals(before.y()[0], after.y()[0]));
            var raw = (Figure.Spectrogram) results.get("spectrogram-before").figures().get(channel);
            var clean = (Figure.Spectrogram) results.get("spectrogram-after").figures().get(channel);
            assertEquals(raw.frames(), clean.frames());
            assertEquals(4000, (raw.frequencyBins() - 1) * raw.frequencyStepHz());
            assertTrue(raw.firstTimeMs() + (raw.frames() - 1) * raw.timeStepMs() > 1900);
            int early = chirpPeak(raw, raw.frames() / 8);
            int late = chirpPeak(raw, 3 * raw.frames() / 4);
            assertTrue(raw.levelsDb()[early] > -35);
            assertTrue(raw.levelsDb()[late] > -35);
            assertTrue(clean.levelsDb()[early] > raw.levelsDb()[early] - 3);
            assertTrue(clean.levelsDb()[late] < raw.levelsDb()[late] - 30);
        }
    }

    @Test void generatorProducesBoundedStereoSamplesForEveryWaveform() {
        var graph = new Workflow();
        var generator = graph.add(WorkflowCatalog.GENERATOR, 20, 20);
        assertThrows(IllegalArgumentException.class,
                () -> generator.withParameters(Map.of("frequencyHz", "4000", "sampleRate", "8000")));
        assertThrows(IllegalArgumentException.class,
                () -> generator.withParameters(Map.of("duration", "1000")));
        for (String wave : List.of("SINE", "SQUARE", "TRIANGLE", "SAWTOOTH", "CHIRP")) {
            graph.update(generator.withParameters(Map.of("wave", wave, "sampleRate", "8000", "duration", "0.02")));
            var result = WorkflowRun.evaluate(graph.snapshot(), FIR_EXAMPLE.getParent(), Map.of()).get(generator.id());
            assertNull(result.error(), wave);
            var stereo = result.samples().signal();
            assertEquals(160, stereo.frames());
            for (int i = 0; i < stereo.frames() * stereo.channels(); i += 2) {
                assertEquals(stereo.sampleAt(i), stereo.sampleAt(i + 1));
                assertTrue(Math.abs(stereo.sampleAt(i)) <= 0.8000001, wave);
            }
        }
    }

    @Test void wienerWorkflowUsesIndependentReferenceNoiseAndImprovesBothChannels(@TempDir Path directory) throws Exception {
        var fixture = FIR_EXAMPLE.getParent().getParent().resolve("wiener-denoising.workflow.json");
        var graph = Workflow.read(fixture);
        assertEquals("Signal/Denoising", graph.block("wiener").kind().category);
        assertEquals("noise-reference", graph.incoming("wiener", 1).from());
        var saved = directory.resolve("wiener.workflow.json");
        Workflow.write(saved, graph.snapshot());
        assertEquals(graph.snapshot(), Workflow.read(saved).snapshot());

        var results = WorkflowRun.evaluate(graph.snapshot(), directory, Map.of());
        results.forEach((id, node) -> assertNull(node.error(), id));
        var original = results.get("generator").samples().signal();
        var reference = results.get("noise-reference").samples().signal();
        var filtered = results.get("wiener").samples().signal();
        assertEquals(8000, original.frames());
        assertEquals(4000, reference.frames());
        assertEquals(original.frames(), filtered.frames());
        assertEquals(original.sampleRate(), filtered.sampleRate());
        for (int channel = 0; channel < 2; channel++) {
            double beforeError = 0;
            double afterError = 0;
            double referencePower = 0;
            double noiseCorrelation = 0;
            for (int frame = 0; frame < original.frames(); frame++) {
                int sample = 2 * frame + channel;
                double clean = 0.45 * Math.sin(2 * Math.PI * 1000 * frame / original.sampleRate());
                double before = original.sampleAt(sample) - clean;
                double after = filtered.sampleAt(sample) - clean;
                beforeError += before * before;
                afterError += after * after;
                if (frame < reference.frames()) {
                    double noise = reference.sampleAt(sample);
                    referencePower += noise * noise;
                    noiseCorrelation += before * noise;
                }
            }
            assertEquals(0.04, referencePower / reference.frames(), 0.004);
            assertEquals(0, noiseCorrelation / reference.frames(), 0.003);
            assertTrue(afterError < beforeError * 0.5);
            assertEquals(toneAmplitude(original, channel), toneAmplitude(filtered, channel),
                    0.02 * toneAmplitude(original, channel));
            var before = (Figure.PlotLines) results.get("waveform-before").figures().get(channel);
            var after = (Figure.PlotLines) results.get("waveform-after").figures().get(channel);
            assertArrayEquals(before.x(), after.x());
            assertFalse(Arrays.equals(before.y()[0], after.y()[0]));
            var raw = (Figure.Spectrogram) results.get("spectrogram-before").figures().get(channel);
            var denoised = (Figure.Spectrogram) results.get("spectrogram-after").figures().get(channel);
            assertEquals(raw.frames(), denoised.frames());
            assertFalse(Arrays.equals(raw.levelsDb(), denoised.levelsDb()));
        }

        var options = new java.util.LinkedHashMap<>(graph.block("noise-reference").parameters());
        options.put("sampleRate", "16000");
        graph.update(graph.block("noise-reference").withParameters(options));
        var mismatched = WorkflowRun.evaluate(graph.snapshot(), directory, Map.of("generator", results.get("generator")));
        assertEquals("The noise reference and signal must have the same sample rate.", mismatched.get("wiener").error());
    }

    @Test void localWienerAndMedianImproveTheirOwnSignalsAndPopulateBothViews() throws Exception {
        var fixture = FIR_EXAMPLE.getParent().getParent().resolve("wiener-denoising.workflow.json");
        var graph = Workflow.read(fixture);
        assertEquals(1, graph.block("local-wiener").kind().inputs.size());
        assertEquals("generator", graph.incoming("local-wiener", 0).from());
        assertEquals("impulse-source", graph.incoming("median", 0).from());
        for (String id : List.of("local-wiener", "median"))
            assertThrows(IllegalArgumentException.class, () -> graph.block(id).withParameters(Map.of("window", "4")));

        var results = WorkflowRun.evaluate(graph.snapshot(), fixture.getParent(), Map.of());
        results.forEach((id, node) -> assertNull(node.error(), id));
        var noisy = results.get("generator").samples().signal();
        var local = results.get("local-wiener").samples().signal();
        var spiky = results.get("impulse-source").samples().signal();
        var median = results.get("median").samples().signal();
        assertEquals(noisy.sampleRate(), local.sampleRate());
        assertEquals(noisy.frames(), local.frames());
        assertEquals(spiky.sampleRate(), median.sampleRate());
        assertEquals(spiky.frames(), median.frames());

        for (int channel = 0; channel < 2; channel++) {
            double noisyError = 0;
            double localError = 0;
            for (int frame = 0; frame < noisy.frames(); frame++) {
                var tone = .45 * Math.sin(2 * Math.PI * 1000 * frame / noisy.sampleRate());
                int sample = 2 * frame + channel;
                noisyError += Math.pow(noisy.sampleAt(sample) - tone, 2);
                localError += Math.pow(local.sampleAt(sample) - tone, 2);
            }
            assertTrue(localError < noisyError * 0.75, "Local Wiener reduced the error in channel " + channel);
            for (int frame = 0; frame < spiky.frames(); frame += 1000) {
                var tone = .25 * Math.sin(2 * Math.PI * 250 * frame / spiky.sampleRate());
                int sample = 2 * frame + channel;
                assertEquals(tone + (frame == 0 ? 0 : .9), spiky.sampleAt(sample), 1e-10);
                assertEquals(tone, median.sampleAt(sample), 0.06);
            }
            assertChangedViews(results, "", "local-", channel);
            assertChangedViews(results, "median-", "median-", channel);
        }
    }

    private static void assertChangedViews(Map<String, WorkflowRun.Node> results, String before, String after, int channel) {
        var rawWave = (Figure.PlotLines) results.get(before + "waveform-before").figures().get(channel);
        var filteredWave = (Figure.PlotLines) results.get(after + "waveform-after").figures().get(channel);
        assertArrayEquals(rawWave.x(), filteredWave.x());
        assertFalse(Arrays.equals(rawWave.y()[0], filteredWave.y()[0]));
        var rawSpectrum = (Figure.Spectrogram) results.get(before + "spectrogram-before").figures().get(channel);
        var filteredSpectrum = (Figure.Spectrogram) results.get(after + "spectrogram-after").figures().get(channel);
        assertEquals(rawSpectrum.frames(), filteredSpectrum.frames());
        assertFalse(Arrays.equals(rawSpectrum.levelsDb(), filteredSpectrum.levelsDb()));
    }

    @Test void filtersAndEstimationExampleRunsAndButterworthSupportsEveryBand(@TempDir Path directory) throws Exception {
        var fixture = FIR_EXAMPLE.getParent().getParent().resolve("filters-and-estimation.workflow.json");
        var graph = Workflow.read(fixture);
        var saved = directory.resolve("filters.workflow.json");
        Workflow.write(saved, graph.snapshot());
        var restored = Workflow.read(saved).snapshot();
        assertEquals(graph.snapshot(), restored);
        var results = WorkflowRun.evaluate(restored, directory, Map.of());
        results.forEach((id, node) -> assertNull(node.error(), id));
        var measured = results.get("measurement").samples().signal();
        var causal = results.get("kalman-filter").samples().signal();
        var smooth = results.get("kalman-smoother").samples().signal();
        assertEquals(measured.frames(), causal.frames());
        assertEquals(causal.frames(), smooth.frames());
        assertEquals(measured.sampleRate(), smooth.sampleRate());
        for (int channel = 0; channel < 2; channel++) {
            double rawError = estimationError(measured, channel);
            double causalError = estimationError(causal, channel);
            assertTrue(causalError < rawError * .5);
            assertTrue(estimationError(smooth, channel) < causalError);
        }
        for (String id : List.of("noisy-waveform", "sg-waveform", "kalman-waveform", "smoother-waveform",
                "chirp-spectrum", "filtered-spectrum")) assertEquals(2, results.get(id).figures().size(), id);

        assertThrows(IllegalArgumentException.class, () -> graph.block("butterworth")
                .withParameters(Map.of("mode", "BAND_STOP", "cutoffHz", "1500", "upperHz", "1000")));
        var cached = new java.util.LinkedHashMap<>(results);
        cached.remove("butterworth");
        cached.remove("filtered-spectrum");
        for (var mode : List.of("LOW_PASS", "HIGH_PASS", "BAND_PASS", "BAND_STOP")) {
            graph.update(graph.block("butterworth").withParameters(Map.of("mode", mode, "order", "6",
                    "cutoffHz", "1000", "upperHz", "1500")));
            var filtered = WorkflowRun.evaluate(graph.snapshot(), directory, cached).get("butterworth");
            assertNull(filtered.error(), mode);
            var impulse = (Figure.Plot) filtered.figures().getFirst();
            var response = (Figure.Plot) filtered.figures().getLast();
            assertEquals(512, impulse.y().length);
            assertTrue(Arrays.stream(impulse.y()).allMatch(Double::isFinite));
            int pass = switch (mode) {
                case "HIGH_PASS" -> 3000;
                case "BAND_PASS" -> 1250;
                default -> 0;
            };
            int stop = switch (mode) {
                case "LOW_PASS" -> 3000;
                case "BAND_STOP" -> 1250;
                default -> 0;
            };
            var bin = response.x()[1];
            assertTrue(response.y()[(int) Math.round(pass / bin)] > -1, mode);
            assertTrue(response.y()[(int) Math.round(stop / bin)] < -30, mode);
            assertEquals(-3.0103, response.y()[(int) Math.round(1000 / bin)], 0.02, mode);
        }
        for (String family : List.of("CHEBYSHEV_I", "CHEBYSHEV_II", "ELLIPTIC")) {
            graph.update(graph.block("butterworth").withParameters(Map.of("family", family, "order", "6", "cutoffHz", "1000")));
            var filtered = WorkflowRun.evaluate(graph.snapshot(), directory, cached).get("butterworth");
            assertNull(filtered.error(), family);
            var response = (Figure.Plot) filtered.figures().getLast();
            assertTrue(response.y()[0] >= -1.01, family);
            assertTrue(response.y()[(int) Math.round(3000 / response.x()[1])] < -35, family);
        }
    }

    @Test void savitzkyGolayDerivativeKeepsUnitsAndInterpolatesTheEnds() {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.GENERATOR, 20, 20);
        var filter = graph.add(WorkflowCatalog.SAVITZKY_GOLAY, 200, 20);
        graph.connect(source.id(), filter.id(), 0);
        assertThrows(IllegalArgumentException.class,
                () -> filter.withParameters(Map.of("window", "5", "order", "5")));
        assertThrows(IllegalArgumentException.class,
                () -> filter.withParameters(Map.of("derivative", "3", "order", "2")));
        graph.update(filter.withParameters(Map.of("window", "7", "order", "2", "derivative", "1")));
        int frames = 16, rate = 8;
        var samples = new double[frames * 2];
        var expected = new double[samples.length];
        for (int i = 0; i < frames; i++) {
            double time = (double) i / rate;
            samples[2 * i] = 2 + 3 * time - 4 * time * time;
            samples[2 * i + 1] = -7 + .25 * time * time;
            expected[2 * i] = 3 - 8 * time;
            expected[2 * i + 1] = .5 * time;
        }
        var input = new WorkflowSignal.Samples(null, rate, samples);
        var sourceResult = new WorkflowRun.Node(new WorkflowRun.SignalOutput(input, null), null, List.of(), null);
        var filtered = WorkflowRun.evaluate(graph.snapshot(), FIR_EXAMPLE.getParent(), Map.of(source.id(), sourceResult))
                .get(filter.id());
        assertNull(filtered.error());
        assertArrayEquals(expected, filtered.samples().signal().samples(), 1e-10);
    }

    @Test void kalmanInspectorDisplaysAndCommitsSmallVariances() throws Exception {
        var graph = new Workflow();
        graph.add(WorkflowCatalog.KALMAN_FILTER, 20, 20);
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, null, worker, () -> {});
                try {
                    var view = editor.view();
                    button(view, "Kalman Filter").doClick(0);
                    var control = control(view, JSpinner.class, "Process variance");
                    var numberEditor = (JSpinner.NumberEditor) control.getEditor();
                    var text = numberEditor.getTextField().getText();
                    assertEquals(.0004, assertDoesNotThrow(() -> numberEditor.getFormat().parse(text)).doubleValue());
                    assertDoesNotThrow(control::commitEdit);
                    assertEquals(.0004, ((Number) control.getValue()).doubleValue());
                } finally {
                    editor.close();
                }
            });
        }
    }

    private static double estimationError(WorkflowSignal.Samples signal, int channel) {
        double error = 0;
        for (int i = 0; i < signal.frames(); i++) {
            double truth = .4 * Math.sin(2 * Math.PI * 6 * i / signal.sampleRate());
            double difference = signal.sampleAt(2 * i + channel) - truth;
            error += difference * difference;
        }
        return error / signal.frames();
    }

    @Test void resamplingExampleShowsTimeAndFrequencyAtAllThreeRates(@TempDir Path directory) throws Exception {
        var fixture = FIR_EXAMPLE.getParent().getParent().resolve("resample.workflow.json");
        var graph = Workflow.read(fixture);
        assertEquals("Signal/Sampling", graph.block("upsample").kind().category);
        var saved = directory.resolve("resample.workflow.json");
        Workflow.write(saved, graph.snapshot());
        var reopened = Workflow.read(saved).snapshot();
        assertEquals(graph.snapshot(), reopened);
        var results = WorkflowRun.evaluate(reopened, directory, Map.of());
        results.forEach((id, node) -> assertNull(node.error(), id));
        for (var entry : Map.of("before", "source", "up", "upsample", "down", "downsample").entrySet()) {
            var label = entry.getKey();
            var signal = results.get(entry.getValue()).samples().signal();
            int rate = switch (label) {
                case "before" -> 16000;
                case "up" -> 24000;
                default -> 6000;
            };
            assertEquals(rate, signal.sampleRate());
            assertEquals(.064, signal.frames() / (double) signal.sampleRate(), 1e-12);
            for (var figure : results.get("waveform-" + label).figures()) {
                var waveform = (Figure.PlotLines) figure;
                assertEquals(signal.frames(), waveform.x().length);
                assertEquals((signal.frames() - 1) / (double) rate, waveform.x()[waveform.x().length - 1], 1e-12);
            }
            assertEquals(2, results.get("waveform-" + label).figures().size());
            var spectrum = (Figure.PlotLines) results.get("spectrum-" + label).figures().getFirst();
            assertEquals(rate / 2.0, spectrum.x()[spectrum.x().length - 1]);
            for (var levels : spectrum.y()) {
                int peak = 0;
                for (int i = 1; i < levels.length; i++) if (levels[i] > levels[peak]) peak = i;
                assertEquals(250, spectrum.x()[peak], spectrum.x()[1]);
            }
        }
    }

    @Test void resamplingPreservesTheChannelsAndSuppressesAliasFrequencies() {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.GENERATOR, 20, 20);
        var resampler = graph.add(WorkflowCatalog.RESAMPLE, 200, 20);
        graph.connect(source.id(), resampler.id(), 0);
        assertThrows(IllegalArgumentException.class, () -> resampler.withParameters(Map.of("sampleRate", "0")));
        int frames = 4096;
        var samples = new double[frames * 2];
        for (int i = 0; i < frames; i++) {
            double time = i / 16000.0;
            samples[2 * i] = .35 * (Math.sin(2 * Math.PI * 1000 * time) + Math.sin(2 * Math.PI * 5000 * time));
            samples[2 * i + 1] = .5 * Math.sin(2 * Math.PI * 750 * time);
        }
        var stereo = new WorkflowSignal.Samples(null, 16000, samples);
        var sourceNode = new WorkflowRun.Node(new WorkflowRun.SignalOutput(stereo, null), null, List.of(), null);
        for (int rate : new int[]{8000, 16000, 24000}) {
            graph.update(resampler.withParameters(Map.of("sampleRate", Integer.toString(rate))));
            var result = WorkflowRun.evaluate(graph.snapshot(), FIR_EXAMPLE.getParent(), Map.of(source.id(), sourceNode))
                    .get(resampler.id());
            assertNull(result.error());
            var actual = result.samples().signal();
            assertEquals(rate, actual.sampleRate());
            assertEquals(frames * rate / 16000, actual.frames());
            assertEquals(.35, amplitudeAt(actual, 0, 1000), .003);
            assertEquals(.5, amplitudeAt(actual, 1, 750), .003);
            assertTrue(amplitudeAt(actual, 1, 1000) < .001);
            if (rate == 8000) assertTrue(amplitudeAt(actual, 0, 3000) < .001);
            else assertEquals(.35, amplitudeAt(actual, 0, 5000), .003);
            if (rate == 16000) assertEquals(stereo, actual);
        }
    }

    @Test void aSingleResampledFrameCanStillBeShown() throws Exception {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.GENERATOR, 20, 20);
        var resampler = graph.add(WorkflowCatalog.RESAMPLE, 200, 20);
        var waveform = graph.add(WorkflowCatalog.WAVEFORM, 400, 20);
        var spectrum = graph.add(WorkflowCatalog.SPECTRUM, 400, 100);
        var spectrogram = graph.add(WorkflowCatalog.SPECTROGRAM, 400, 180);
        graph.connect(source.id(), resampler.id(), 0);
        for (var view : List.of(waveform, spectrum, spectrogram)) graph.connect(resampler.id(), view.id(), 0);
        graph.update(resampler.withParameters(Map.of("sampleRate", "8000")));
        var stereo = new WorkflowSignal.Samples(null, 16000, new double[]{.5, .25, .5, .25});
        var sourceNode = new WorkflowRun.Node(new WorkflowRun.SignalOutput(stereo, null), null, List.of(), null);
        var results = WorkflowRun.evaluate(graph.snapshot(), FIR_EXAMPLE.getParent(), Map.of(source.id(), sourceNode));
        results.forEach((id, node) -> assertNull(node.error(), id));
        assertEquals(1, results.get(resampler.id()).samples().signal().frames());
        SwingUtilities.invokeAndWait(() -> {
            for (var view : List.of(waveform, spectrum, spectrogram)) {
                for (var figure : results.get(view.id()).figures())
                    assertDoesNotThrow(() -> Figures.render(figure));
            }
        });
    }

    private static double amplitudeAt(WorkflowSignal.Samples signal, int channel, double frequency) {
        double inPhase = 0, quadrature = 0;
        int trim = signal.frames() / 4;
        for (int frame = trim; frame < signal.frames() - trim; frame++) {
            double phase = frame * 2 * Math.PI * frequency / signal.sampleRate();
            double value = signal.sampleAt(2 * frame + channel);
            inPhase += value * Math.cos(phase);
            quadrature += value * Math.sin(phase);
        }
        return 2 * Math.hypot(inPhase, quadrature) / (signal.frames() - 2 * trim);
    }

    private static int chirpPeak(Figure.Spectrogram spectrogram, int frame) {
        int first = frame * spectrogram.frequencyBins();
        int peak = first;
        for (int i = first + 1; i < first + spectrogram.frequencyBins(); i++)
            if (spectrogram.levelsDb()[i] > spectrogram.levelsDb()[peak]) peak = i;
        return peak;
    }

    @Test void elkRoutesBetweenTheActualPortsInBothDirections() throws Exception {
        var graph = Workflow.read(EXAMPLE);
        var snapshot = graph.snapshot();
        assertTrue(WorkflowLayout.compute(snapshot).placed(snapshot.blocks()));
        for (boolean down : new boolean[]{false, true}) {
            var layout = WorkflowLayout.compute(snapshot, down);
            assertEquals(snapshot.wires().size(), layout.edges().size());
            var departures = new java.util.HashMap<String, java.util.Set<Double>>();
            var segments = new ArrayList<Line2D.Double>();
            layout.edges().forEach((wire, edge) -> {
                var fromPosition = layout.location(wire.from());
                var toPosition = layout.location(wire.to());
                assertTrue(edge.getSources().getFirst() instanceof ElkPort);
                assertTrue(edge.getTargets().getFirst() instanceof ElkPort);
                var fromAnchor = (ElkPort) edge.getSources().getFirst();
                var toAnchor = layout.nodes().get(wire.to()).inputs().get(wire.input());
                assertEquals(toAnchor, edge.getTargets().getFirst());
                assertTrue(departures.computeIfAbsent(wire.from(), id -> new java.util.HashSet<>())
                        .add(down ? fromAnchor.getX() : fromAnchor.getY()));
                var section = edge.getSections().getFirst();
                assertEquals(fromPosition.x + fromAnchor.getX(), section.getStartX(), .51);
                assertEquals(fromPosition.y + fromAnchor.getY(), section.getStartY(), .51);
                assertEquals(toPosition.x + toAnchor.getX(), section.getEndX(), .51);
                assertEquals(toPosition.y + toAnchor.getY(), section.getEndY(), .51);
                double x = section.getStartX(), y = section.getStartY();
                for (var bend : section.getBendPoints()) {
                    assertClearSegment(layout, x, y, bend.getX(), bend.getY());
                    segments.add(new Line2D.Double(x, y, bend.getX(), bend.getY()));
                    x = bend.getX();
                    y = bend.getY();
                }
                assertClearSegment(layout, x, y, section.getEndX(), section.getEndY());
                segments.add(new Line2D.Double(x, y, section.getEndX(), section.getEndY()));
            });
            for (var node : layout.nodes().values()) {
                var inputOrder = node.inputs().stream().map(port -> down ? port.getX() : port.getY()).toList();
                assertEquals(inputOrder.stream().sorted().toList(), inputOrder);
                var destinations = node.outlets().stream().map(WorkflowLayout.Outlet::wire)
                        .filter(java.util.Objects::nonNull).map(wire -> layout.edges().get(wire).getSections().getFirst())
                        .map(section -> down ? section.getEndX() : section.getEndY()).toList();
                assertEquals(destinations.stream().sorted().toList(), destinations);
            }
            assertNoCrossings(segments);
        }
    }

    @Test void orientationSwitchMovesTheClickablePortsAndPersists(@TempDir Path directory) throws Exception {
        var graph = Workflow.read(EXAMPLE);
        var target = directory.resolve("vertical.workflow.json");
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, EXAMPLE, worker, () -> {});
                try {
                    var view = editor.view();
                    var vertical = components(view).filter(JToggleButton.class::isInstance)
                            .map(JToggleButton.class::cast).filter(toggle -> toggle.getText().equals("Arrange ↓"))
                            .findFirst().orElseThrow();
                    vertical.doClick(0);
                    assertTrue(vertical.isSelected());
                    assertTrue(graph.vertical());
                    var input = graph.block("wav");
                    var node = WorkflowLayout.compute(graph.snapshot()).nodes().get(input.id());
                    var port = port(view, "Audio Input Output Stereo · Spectrum · Signal");
                    var anchor = node.outlets().stream().filter(outlet -> "spectrum".equals(outlet.wire().to()))
                            .findFirst().orElseThrow().port();
                    assertEquals(input.x() + anchor.getX(), port.getX() + port.getWidth() / 2, .51);
                    assertEquals(input.y() + node.geometry().getHeight(), port.getY() + port.getHeight() / 2, .51);
                    assertDoesNotThrow(() -> editor.save(target));
                } finally {
                    editor.close();
                }
            });
        }
        assertEquals(graph.snapshot(), Workflow.read(target).snapshot());
    }

    @Test void stereoExampleFiltersBothChannelsAndExportsWav(@TempDir Path directory) throws Exception {
        var graph = Workflow.read(EXAMPLE);
        var values = WorkflowRun.evaluate(graph.snapshot(), EXAMPLE.getParent(), Map.of());
        values.forEach((id, node) -> assertNull(node.error(), id));
        assertEquals(6, values.get("compare").figures().size());
        var input = values.get("wav").samples();
        var source = input.signal();
        assertArrayEquals(WorkflowSignal.encode(WorkflowSignal.read(EXAMPLE.getParent().resolve("stereo-vstup.wav"))), input.wav());
        var playback = values.get("play-filtered").samples();
        var export = directory.resolve("filtered.wav");
        WorkflowSignal.export(export, playback.wav(), false);
        var filtered = WorkflowSignal.read(export);
        assertEquals(source.sampleRate(), filtered.sampleRate());
        assertEquals(source.frames(), filtered.frames());
        for (int channel = 0; channel < 2; channel++)
            assertTrue(toneAmplitude(filtered, channel) < toneAmplitude(source, channel) / 100);
    }

    @Test void stillOpensTheCombinedPlaybackBlockFromThePrototype(@TempDir Path directory) throws Exception {
        var graph = new Workflow();
        var source = graph.add(WorkflowCatalog.WAV, 0, 0);
        graph.update(source.withFile(EXAMPLE.getParent().resolve("stereo-vstup.wav").toString()));
        var playback = graph.add(WorkflowCatalog.PLAYBACK, 0, 0);
        graph.connect(source.id(), playback.id(), 0);
        var file = directory.resolve("original.workflow.json");
        Workflow.write(file, graph.snapshot());
        var result = WorkflowRun.evaluate(Workflow.read(file).snapshot(), directory, Map.of()).get(playback.id());
        assertNull(result.error());
        assertTrue(result.figures().getFirst() instanceof Figure.Audio);
        assertTrue(result.samples().wav().length > 44);
    }

    @Test void clickingTheFilterSpectrumRetunesTheFilterAndSavesTheGraph(@TempDir Path directory) throws Exception {
        var graph = Workflow.read(EXAMPLE);
        var saved = directory.resolve("retuned.workflow.json");
        var editor = new WorkflowEditor[1];
        var initialAudio = new byte[2][];
        try (var worker = Executors.newSingleThreadExecutor()) {
            try {
                SwingUtilities.invokeAndWait(() -> {
                    editor[0] = new WorkflowEditor(graph, EXAMPLE, worker, () -> {});
                    var view = editor[0].view();
                    button(view, "Audio Input").doClick(0);
                    assertTrue(components(view).anyMatch(WavPicker.class::isInstance));
                    assertFalse(components(view).anyMatch(AudioPlayer.class::isInstance));
                    assertFalse(button(view, "Export…").isEnabled());
                    button(view, "Run workflow").doClick(0);
                });
                worker.submit(() -> {}).get(25, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(() -> {
                    var view = editor[0].view();
                    assertTrue(button(view, "Export…").isEnabled());
                    initialAudio[0] = audioOutput(view, "Audio Input");
                    initialAudio[1] = audioOutput(view, "Audio Output");
                    button(view, "Spectrum").doClick(0);
                    var tabs = component(view, JTabbedPane.class);
                    assertEquals(2, tabs.getTabCount());
                    assertEquals("PSD (dB/Hz)", component(tabs.getSelectedComponent(), ChartPanel.class)
                            .getChart().getXYPlot().getRangeAxis().getLabel());
                    assertFalse(components(tabs.getSelectedComponent()).anyMatch(FrequencyPicker.class::isInstance));
                    button(view, "IIR notch").doClick(0);
                    assertEquals("Parameters", tabs.getTitleAt(0));
                    assertEquals("Spectrum", tabs.getTitleAt(1));
                    assertEquals("Output", tabs.getTitleAt(2));
                    tabs.setSelectedIndex(1);
                    var chart = component(tabs.getSelectedComponent(), ChartPanel.class);
                    chart.setSize(650, 310);
                    var graphics = new BufferedImage(650, 310, BufferedImage.TYPE_INT_RGB).createGraphics();
                    try {
                        chart.paint(graphics);
                    } finally {
                        graphics.dispose();
                    }
                    var area = chart.getScreenDataArea();
                    var plot = chart.getChart().getXYPlot();
                    int x = (int) Math.round(plot.getDomainAxis().valueToJava2D(820, area, plot.getDomainAxisEdge()));
                    chart.dispatchEvent(new MouseEvent(chart, MouseEvent.MOUSE_CLICKED, 0, 0, x,
                            (int) Math.round(area.getCenterY()), 1, false, MouseEvent.BUTTON1));
                    tabs.setSelectedIndex(0);
                    var frequency = component(tabs.getSelectedComponent(), JSpinner.class);
                    assertEquals(820, ((Number) frequency.getValue()).doubleValue(), 12);
                    tabs.setSelectedIndex(1);
                    assertEquals(frequency.getValue(), component(tabs.getSelectedComponent(), JSpinner.class).getValue());
                    button(tabs.getSelectedComponent(), "Apply frequency").doClick(0);
                });
                worker.submit(() -> {}).get(25, TimeUnit.SECONDS);
                SwingUtilities.invokeAndWait(() -> {
                    var view = editor[0].view();
                    assertEquals(820, graph.block("notch").frequency(), 12);
                    assertEquals("WELCH", graph.block("spectrum").parameters().get("method"));
                    assertArrayEquals(initialAudio[0], audioOutput(view, "Audio Input"));
                    assertFalse(Arrays.equals(initialAudio[1], audioOutput(view, "Audio Output")));
                    assertDoesNotThrow(() -> editor[0].save(saved));
                });
                assertEquals(graph.snapshot(), Workflow.read(saved).snapshot());
                assertEquals(EXAMPLE.getParent().resolve("stereo-vstup.wav"), Path.of(graph.block("wav").file()));
            } finally {
                if (editor[0] != null) SwingUtilities.invokeAndWait(editor[0]::close);
            }
        }
    }

    private static double toneAmplitude(WorkflowSignal.Samples signal, int channel) {
        double cosine = 0, sine = 0;
        int trim = signal.frames() / 4;
        for (int frame = trim; frame < signal.frames() - trim; frame++) {
            double phase = frame * 2 * Math.PI * 1000 / signal.sampleRate();
            double sample = signal.sampleAt(2 * frame + channel);
            cosine += sample * Math.cos(phase);
            sine += sample * Math.sin(phase);
        }
        return Math.hypot(cosine, sine);
    }

    private static void assertClearSegment(WorkflowLayout.Layout layout, double x1, double y1, double x2, double y2) {
        assertTrue(Math.abs(x2 - x1) < .001 || Math.abs(y2 - y1) < .001);
        for (var block : layout.nodes().values()) {
            var node = block.geometry();
            var inside = new Rectangle2D.Double(node.getX() + 1, node.getY() + 1, node.getWidth() - 2, node.getHeight() - 2);
            assertFalse(inside.intersectsLine(x1, y1, x2, y2), node.getIdentifier());
        }
    }

    private static void assertNoCrossings(List<Line2D.Double> segments) {
        for (var horizontal : segments) {
            if (horizontal.y1 != horizontal.y2) continue;
            for (var vertical : segments) {
                if (vertical.x1 != vertical.x2) continue;
                boolean crosses = between(vertical.x1, horizontal.x1, horizontal.x2)
                        && between(horizontal.y1, vertical.y1, vertical.y2);
                assertFalse(crosses, "Crossing at " + vertical.x1 + ", " + horizontal.y1);
            }
        }
    }

    private static boolean between(double point, double start, double end) {
        return point > Math.min(start, end) && point < Math.max(start, end);
    }

    private static void assertAscending(List<Point> positions, boolean down) {
        var offsets = positions.stream().map(point -> down ? point.x : point.y).toList();
        assertEquals(offsets.stream().distinct().sorted().toList(), offsets);
    }

    private static JButton button(Component root, String text) {
        return components(root).filter(JButton.class::isInstance).map(JButton.class::cast)
                .filter(button -> text.equals(button.getText())).findFirst().orElseThrow();
    }

    private static JButton port(Component root, String name) {
        return components(root).filter(JButton.class::isInstance).map(JButton.class::cast)
                .filter(button -> name.equals(button.getAccessibleContext().getAccessibleName())).findFirst().orElseThrow();
    }

    private static boolean hasStatus(Component root, String text) {
        return components(root).filter(JLabel.class::isInstance).map(JLabel.class::cast)
                .anyMatch(label -> text.equals(label.getText()));
    }

    private static JComponent canvas(Component root) {
        return components(root).filter(JComponent.class::isInstance).map(JComponent.class::cast)
                .filter(component -> component.getAccessibleContext() != null
                        && "Workflow canvas".equals(component.getAccessibleContext().getAccessibleName()))
                .findFirst().orElseThrow();
    }

    private static void disconnectKey(JComponent canvas, int key) {
        var binding = canvas.getInputMap(JComponent.WHEN_FOCUSED).get(KeyStroke.getKeyStroke(key, 0));
        canvas.getActionMap().get(binding).actionPerformed(new ActionEvent(canvas, 0, "Delete"));
    }

    private static void historyKey(JComponent canvas, boolean redo) {
        int platform = com.formdev.flatlaf.util.SystemInfo.isMacOS ? InputEvent.META_DOWN_MASK : InputEvent.CTRL_DOWN_MASK;
        var key = KeyStroke.getKeyStroke(KeyEvent.VK_Z, redo ? platform | InputEvent.SHIFT_DOWN_MASK : platform);
        var binding = canvas.getInputMap(JComponent.WHEN_FOCUSED).get(key);
        canvas.getActionMap().get(binding).actionPerformed(new ActionEvent(canvas, 0, "Undo or redo"));
    }

    private static void mouse(Component port, int event, Point point) {
        int modifiers = event == MouseEvent.MOUSE_RELEASED ? 0 : InputEvent.BUTTON1_DOWN_MASK;
        int button = event == MouseEvent.MOUSE_DRAGGED ? MouseEvent.NOBUTTON : MouseEvent.BUTTON1;
        port.dispatchEvent(new MouseEvent(port, event, 0, modifiers, point.x, point.y, 1, false, button));
    }

    private static void layout(Container root) {
        root.doLayout();
        for (var child : root.getComponents()) if (child instanceof Container container) layout(container);
    }

    private static byte[] audioOutput(Component view, String block) {
        button(view, block).doClick(0);
        var tabs = component(view, JTabbedPane.class);
        tabs.setSelectedIndex(tabs.indexOfTab("Output"));
        var panel = tabs.getSelectedComponent();
        var player = component(panel, AudioPlayer.class);
        assertTrue(button(player, "Play").isEnabled());
        assertEquals(1, components(view).filter(AudioPlayer.class::isInstance).count());
        var channels = components(panel).filter(ChartPanel.class::isInstance).map(ChartPanel.class::cast)
                .map(chart -> chart.getChart().getXYPlot().getDataset().getSeriesKey(0).toString()).toList();
        assertEquals(java.util.List.of("Left", "Right"), channels);
        return player.audio().wav();
    }

    private static <T> T component(Component root, Class<T> type) {
        return components(root).filter(type::isInstance).map(type::cast).findFirst().orElseThrow();
    }

    private static <T extends JComponent> T control(Component root, Class<T> type, String name) {
        return components(root).filter(type::isInstance).map(type::cast)
                .filter(control -> name.equals(control.getAccessibleContext().getAccessibleName())).findFirst().orElseThrow();
    }

    private static Stream<Component> components(Component component) {
        return Stream.concat(Stream.of(component), component instanceof Container parent
                ? Arrays.stream(parent.getComponents()).flatMap(WorkflowTest::components) : Stream.empty());
    }
}
