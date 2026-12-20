package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.BatchSourceState;
import io.github.pho001.synaptik.execution.run.MetricProgress;
import io.github.pho001.synaptik.execution.run.MetricTotal;
import io.github.pho001.synaptik.execution.run.RunCheckpoint;
import io.github.pho001.synaptik.execution.run.RunFiles;
import io.github.pho001.synaptik.execution.run.RunMetrics;
import io.github.pho001.synaptik.execution.run.RunOptions;
import io.github.pho001.synaptik.execution.run.RunProgress;
import io.github.pho001.synaptik.execution.run.RunStage;
import io.github.pho001.synaptik.execution.run.RunTrace;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.TrainingRunner;
import io.github.pho001.synaptik.execution.run.ValidationMonitor;
import io.github.pho001.synaptik.execution.run.ValidationProgress;
import io.github.pho001.synaptik.execution.run.data.BatchFiles;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.extensions.workbench.ui.graph.CatalogDrag;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.layers.transformer.Positions;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.operation.Conv2dAttrs;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.awt.Component;
import java.awt.Container;
import java.awt.Dimension;
import java.awt.Point;
import java.awt.event.ActionEvent;
import java.awt.event.InputEvent;
import java.awt.event.KeyEvent;
import java.awt.event.MouseEvent;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.UUID;
import java.util.stream.Stream;
import javax.swing.JButton;
import javax.swing.JCheckBox;
import javax.swing.JComboBox;
import javax.swing.JLabel;
import javax.swing.JList;
import javax.swing.JMenuItem;
import javax.swing.JTextField;
import javax.swing.JToggleButton;
import javax.swing.JTree;
import javax.swing.KeyStroke;
import javax.swing.SwingUtilities;
import javax.swing.tree.DefaultMutableTreeNode;
import javax.swing.tree.TreePath;
import org.eclipse.elk.core.options.Direction;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfEnvironmentVariable;
import org.junit.jupiter.api.function.Executable;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class ModelEditorTest {
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void batchDiagnosticsFitTheWindowAlongsideSaveAndReplace(boolean repair) throws Exception {
        var path = Path.of("src/test/resources/onnx/batch-shape.onnx");
        var loaded = ModelEditor.readSource(path, repair);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, loaded, () -> {});
            try {
                editor.installSaveAction(new javax.swing.AbstractAction("Save") {
                    @Override public void actionPerformed(ActionEvent event) {}
                });
                editor.replaceNetworkWith(() -> {});
                var title = repair ? "Repaired ONNX batch annotations" : "Fixed ONNX batch annotations";
                var report = button(editor.view(), title + " (" + loaded.file().batchShapeConflicts().size() + ")");
                for (int width : List.of(900, 1180)) {
                    editor.view().setSize(width, 620);
                    layoutComponents(editor.view());
                    assertTrue(report.getWidth() > 0 && report.getHeight() > 0);
                    assertTrue(((javax.swing.JComponent) report.getParent()).getVisibleRect().contains(report.getBounds()));
                }
            } finally { editor.close(); }
        });
    }

    @Test void emptyEditorOffersSourceSelectionWithoutUnsavedChanges(@TempDir Path temp) throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(() -> {});
            var selections = new java.util.concurrent.atomic.AtomicInteger();
            editor.chooseSourceWith(selections::incrementAndGet);
            var choose = control(editor.view(), JButton.class, "Choose model…");
            editor.loadingSource(true);
            assertFalse(choose.isEnabled());
            editor.loadingSource(false);
            choose.doClick(0);
            assertEquals(1, selections.get());
            assertFalse(editor.needsSave());
            assertThrows(IOException.class, () -> editor.save(temp.resolve("empty.synmodel")));
            editor.close();
        });
    }

    @ParameterizedTest
    @ValueSource(strings = {"onnx", "synmodel", "java"})
    void editsNamedBlocksAndConnectionsAcrossNativeAndImportedModels(String format, @TempDir Path temp) throws Exception {
        var path = temp.resolve("source." + (format.equals("onnx") ? "onnx" : "synmodel"));
        if (format.equals("java")) {
            var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3));
            var linear = Model.builder().inputExact(data).named("linear").linear(2).build();
            var relu = Model.builder().inputExact(linear.outputDescriptor()).named("activation").relu().build();
            var model = ModelRevision.createNative(List.of(data), PrecisionPolicy.FLOAT32)
                    .withBlockAtPublication(0, "linear", linear, 0, List.of())
                    .withBlockAtPublication(0, "activation", relu, 0, List.of());
            Artifacts.save(path, model.build(true).artifact());
        } else {
            var onnx = temp.resolve("source.onnx");
            try (var stream = getClass().getResourceAsStream("/onnx/named-linear-relu.onnx")) {
                Files.copy(stream, onnx);
            }
            if (!path.equals(onnx)) {
                Artifacts.save(path, Onnx.read(onnx));
                Files.delete(onnx);
            }
        }
        var original = ModelFixtures.load(path);
        var source = authored(original.artifact());
        var activation = namedUse(source, "activation").useId().orElseThrow();
        var linear = namedUse(source, "linear");
        var target = temp.resolve("edited.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, original, () -> {});
            try {
                assertTrue(editor.editable());
                button(canvas(editor), "activation").doClick(0);
                control(editor.parameters, JTextField.class, "Use name").setText("rectify");
                button(editor.parameters, "Rename use").doClick(0);
                assertEquals(activation.toString(), control(editor.parameters, JTextField.class, "Use ID").getText());
                button(canvas(editor), "Input").doClick(0);
                control(editor.parameters, JTextField.class, "New input name").setText("other");
                control(editor.parameters, JTextField.class, "New input shape").setText("1 3");
                button(editor.parameters, "Add model input").doClick(0);

                button(canvas(editor), "linear").doClick(0);
                assertEquals(2, linear.stateUses().size());
                for (var role : linear.stateUses()) {
                    var field = control(editor.parameters, JTextField.class, "State " + role.role());
                    assertEquals(role.slot(), field.getText());
                    assertFalse(field.isEditable());
                }
                var inlet = format.equals("java") ? "linear · Input 1" : "linear · data";
                dragWire(canvas(editor), "Input · Output " + (source.inputs().size() + 1), inlet, 0);
                assertTrue(labels(editor.connections).contains("← other"), editor.status::getText);
                button(editor.view(), "Undo").doClick(0);
                button(canvas(editor), "linear").doClick(0);
                assertFalse(labels(editor.connections).contains("← other"));
                button(editor.view(), "Redo").doClick(0);
                button(canvas(editor), "linear").doClick(0);
                var tree = layoutCatalog(editor, "tanh");
                var canvas = canvas(editor);
                dragCatalogLayer(tree, ModelLayerCatalog.TANH, canvas, inlet);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });
        Files.deleteIfExists(temp.resolve("source.onnx"));
        var edited = ModelFixtures.load(target);
        var result = authored(edited.artifact());
        assertEquals(activation, namedUse(result, "rectify").useId().orElseThrow());
        var ports = new AuthoredPorts(result.graph());
        var updated = namedUse(result, "linear");
        assertEquals(linear.useId(), updated.useId());
        var tanh = result.structure().children().stream()
                .filter(child -> child.layer().kind().equals("Tanh")).findFirst().orElseThrow();
        assertEquals(unalias(ports, tanh.anchor().orElseThrow().result()), unalias(ports, ports.inputs(updated).getFirst()));
        assertEquals(result.graph().inputs().get(result.inputs().getLast().graphInputIndex()),
                unalias(ports, ports.inputs(tanh).getFirst()));
        assertSnapshot(original.artifact().state(), edited.artifact().state());
        if (!format.equals("java")) {
            assertEquals(List.of("features/čísla", "state_1", "other"), edited.artifact().program().inputNames());
            assertEquals(List.of("activated", "scores", "state_1"), result.outputNames());
            float t = (float) Math.tanh(1);
            try (var runtime = Runtimes.open();
                 var inference = Execution.on(runtime).load(edited.artifact()).compileInference()) {
                for (float x : new float[]{1, -8}) {
                    var values = inference.run(List.of(HostValue.floats(Shape.of(1, 3), x, 0, 0),
                            HostValue.floats(Shape.scalar(), 7), HostValue.floats(Shape.of(1, 3), -1, 0, 0)));
                    assertArrayEquals(new float[]{0, 1.5f + 2 * t}, values.get(0).toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{-1 - 2 * t, 1.5f + 2 * t}, values.get(1).toFloatArray(), 1e-6f);
                    assertArrayEquals(new float[]{7}, values.get(2).toFloatArray());
                }
            }
        }
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(target, edited, () -> {});
            try {
                button(canvas(editor), "rectify").doClick(0);
                assertEquals(activation.toString(), control(editor.parameters, JTextField.class, "Use ID").getText());
                assertTrue(labels(editor.connections).contains("← linear"));
            } finally { editor.close(); }
        });
    }

    @Test
    @EnabledIfEnvironmentVariable(named = "SYNAPTIK_EDITOR_EXCHANGE", matches = ".+")
    void editStudioDocumentInPlace() throws Exception {
        var path = Path.of(System.getenv("SYNAPTIK_EDITOR_EXCHANGE"), "shared.synmodel");
        var opened = ModelFixtures.load(path);
        assertEquals(1, authored(opened.artifact()).trainableParameters().size());
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                assertTrue(editor.editable());
                dragCatalogLayer(layoutCatalog(editor, "sigmoid"), ModelLayerCatalog.SIGMOID,
                        canvas(editor), "Output · Input 1");
                assertDoesNotThrow(() -> editor.save(path));
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
        var edited = ModelFixtures.load(path);
        assertEquals(opened.artifact().program().portNames(), edited.artifact().program().portNames());
        assertSnapshot(opened.artifact().state(), edited.artifact().state());
        assertEquals(authored(opened.artifact()).trainableParameters(), authored(edited.artifact()).trainableParameters());
        try (var runtime = Runtimes.open();
             var before = Execution.on(runtime).load(opened.artifact()).compileInference();
             var after = Execution.on(runtime).load(edited.artifact()).compileInference()) {
            var input = List.of(HostValue.floats(Shape.of(1, 1), -2));
            assertArrayEquals(new float[]{0}, before.run(input).getFirst().toFloatArray());
            assertArrayEquals(new float[]{.5f}, after.run(input).getFirst().toFloatArray());
        }
    }

    @Test void nestedGroupsWithIdenticalMembersKeepLiteralNamesAfterReopening(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("b").relu().named("c").tanh().build();
        var file = temp.resolve("nested.synmodel");
        Artifacts.save(file, ModelPreparation.inference(model, model.initialState()));
        var outer = "<html><b>block</b></html>";
        for (int step = 0; step < 3; step++) {
            int pass = step;
            var opened = ModelFixtures.load(file);
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(file, opened, () -> {});
                try {
                    if (pass == 0) {
                        for (var group : List.of(outer, "Stages")) {
                            for (var layer : List.of("b", "c")) {
                                button(canvas(editor), layer).doClick(0);
                                control(editor.parameters, JCheckBox.class, "Select for group").doClick(0);
                            }
                            control(editor.parameters, JTextField.class, "Group name").setText(group);
                            button(editor.parameters, "Create group").doClick(0);
                        }
                    }
                    var b = button(canvas(editor), "b");
                    b.doClick(0);
                    var choices = control(editor.parameters, JComboBox.class, "Layer group");
                    assertEquals(2, choices.getItemCount(), editor.status::getText);
                    assertEquals("Stages", choices.getSelectedItem());
                    choices.setSelectedItem(outer);
                    var renderer = (javax.swing.DefaultListCellRenderer) choices.getRenderer();
                    var label = (JLabel) renderer.getListCellRendererComponent(new javax.swing.JList<>(), outer, 0, false, false);
                    assertEquals(outer, label.getText());
                    assertNull(label.getClientProperty(javax.swing.plaf.basic.BasicHTML.propertyKey));
                    assertEquals("Group " + outer + " / Stages · b", b.getToolTipText());
                    var tip = b.createToolTip();
                    tip.setTipText(b.getToolTipText());
                    assertNull(tip.getClientProperty(javax.swing.plaf.basic.BasicHTML.propertyKey));
                    if (pass == 2) {
                        button(editor.parameters, "Dissolve group").doClick(0);
                        button(editor.parameters, "Select group").doClick(0);
                        control(editor.parameters, JTextField.class, "Group name").setText(outer);
                        button(editor.parameters, "Create group").doClick(0);
                        assertTrue(editor.needsSave());
                        assertEquals("Group Stages / " + outer + " · b", button(canvas(editor), "b").getToolTipText());
                    }
                    assertDoesNotThrow(() -> editor.save(file));
                } finally { editor.close(); }
            });
        }
        var layout = ModelLayout.read(Artifacts.load(file).program().metadata().orElseThrow().applicationProperties());
        assertEquals(List.of("Stages", outer), List.copyOf(layout.groups().keySet()));
    }

    @Test void groupsFollowUseIdsAcrossRenameInsertionUndoAndNativeReopen(@TempDir Path temp) throws Exception {
        var input = temp.resolve("source.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/named-linear-relu.onnx")) {
            Files.copy(stream, input);
        }
        var original = ModelFixtures.load(input);
        Files.delete(input);
        var saved = temp.resolve("grouped.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, original, () -> {});
            try {
                for (String layer : List.of("linear", "activation")) {
                    button(canvas(editor), layer).doClick(0);
                    control(editor.parameters, JCheckBox.class, "Select for group").doClick(0);
                }
                control(editor.parameters, JTextField.class, "Group name").setText("block");
                button(editor.parameters, "Create group").doClick(0);
                assertEquals("block", control(editor.parameters, JComboBox.class, "Layer group").getSelectedItem());
                var node = displayedUse(canvas(editor), original, authored(original.artifact()).structure(), "activation");
                var tree = layoutCatalog(editor, "tanh");
                dragCatalogLayer(tree, ModelLayerCatalog.TANH, canvas(editor), node.title() + " · " + node.portName(false, 0));
                button(canvas(editor), "activation").doClick(0);
                control(editor.parameters, JTextField.class, "Use name").setText("rectify");
                button(editor.parameters, "Rename use").doClick(0);
                button(editor.parameters, "Move out of group").doClick(0);
                assertFalse(String.valueOf(button(canvas(editor), "rectify").getToolTipText()).startsWith("Group block ·"));
                button(editor.parameters, "Move into group").doClick(0);
                button(editor.view(), "Undo").doClick(0);
                button(editor.view(), "Redo").doClick(0);
                assertTrue(button(canvas(editor), "rectify").getToolTipText().startsWith("Group block ·"));
                assertDoesNotThrow(() -> editor.save(saved));
            } finally { editor.close(); }
        });
        var loaded = ModelFixtures.load(saved);
        assertSnapshot(original.artifact().state(), loaded.artifact().state());
        var source = authored(loaded.artifact());
        var layout = ModelLayout.read(loaded.artifact().program().metadata().orElseThrow().applicationProperties());
        assertEquals(3, layout.groups().get("block").size());
        for (var layer : List.of("linear", "tanh-1", "rectify"))
            assertTrue(layout.groups().get("block").contains("use/" + namedUse(source, layer).useId().orElseThrow()));
        var exported = temp.resolve("export.onnx");
        Onnx.write(exported, loaded.artifact());
        assertFalse(new String(Files.readAllBytes(exported), java.nio.charset.StandardCharsets.ISO_8859_1).contains("workbench.group/"));
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(saved, loaded, () -> {});
            try {
                button(canvas(editor), "rectify").doClick(0);
                button(editor.parameters, "Select group").doClick(0);
                button(canvas(editor), "linear").doClick(0);
                assertTrue(control(editor.parameters, JCheckBox.class, "Select for group").isSelected());
                button(editor.parameters, "Move into group").doClick(0);
                button(canvas(editor), "rectify").doClick(0);
                assertTrue(control(editor.parameters, JCheckBox.class, "Select for group").isSelected());
                button(editor.parameters, "Move out of group").doClick(0);
                button(editor.view(), "Undo").doClick(0);
                assertEquals("block", control(editor.parameters, JComboBox.class, "Layer group").getSelectedItem());
                button(editor.view(), "Redo").doClick(0);
                assertDoesNotThrow(() -> editor.save(saved));
            } finally { editor.close(); }
        });
        var reopened = Artifacts.load(saved);
        assertTrue(ModelLayout.read(reopened.program().metadata().orElseThrow().applicationProperties()).groups().isEmpty());
        assertSnapshot(loaded.artifact().state(), reopened.state());
    }

    @Test void showsExternalWeightsFromTheNativeSnapshotWithoutChangingTheSelectedPort(@TempDir Path temp) throws Exception {
        var external = Files.createDirectory(temp.resolve("external"));
        var file = external.resolve("dense.onnx");
        var source = temp.resolve("original.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/named-linear-relu.onnx")) {
            Files.copy(stream, source);
        }
        Onnx.write(file, Onnx.read(source), Onnx.WeightStorage.EXTERNAL);
        var saved = temp.resolve("saved.synmodel");
        Artifacts.save(saved, Onnx.read(file));
        try (var files = Files.list(external)) {
            var paths = files.toList();
            assertTrue(paths.size() > 1);
            for (var path : paths) Files.delete(path);
        }
        var original = ModelFixtures.load(saved);
        var state = original.artifact().state();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(saved, original, () -> {});
            try {
                var slots = control(editor.view(), JComboBox.class, "State slot");
                var text = control(editor.view(), javax.swing.JTextArea.class, "Value preview");
                var canvas = canvas(editor);
                button(canvas, "Output").doClick(0);
                var ports = labels(editor.connections);
                var toggle = control(editor.view(), JCheckBox.class, "Show buffers and constants");
                toggle.doClick(0);
                assertEquals(0, slots.getItemCount());
                assertEquals("No visible values", text.getText());
                toggle.doClick(0);
                assertEquals(state.schema().entries().size(), slots.getItemCount());
                for (var entry : state.schema().entries()) {
                    slots.setSelectedItem(entry.name());
                    assertEquals("BUFFER · " + ValueInspector.dense(entry.descriptor(), state.data(entry.name())), text.getText());
                }
                assertSame(canvas, canvas(editor));
                assertEquals(ports, labels(editor.connections));
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
    }

    @Test void slotNamesAreLiteralAndPreviewUsesFollowRenameUndoRedo(@TempDir Path temp) throws Exception {
        var layer = "<html><b>projection</b></html>";
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named(layer).linear(1).build();
        var path = temp.resolve("names.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var opened = ModelFixtures.load(path);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                var slots = control(editor.view(), JComboBox.class, "State slot");
                var name = layer + "/weight";
                slots.setSelectedItem(name);
                var renderer = (javax.swing.DefaultListCellRenderer) slots.getRenderer();
                var label = (JLabel) renderer.getListCellRendererComponent(new javax.swing.JList<>(), name, 0, false, false);
                assertEquals(name, label.getText());
                assertNull(label.getClientProperty(javax.swing.plaf.basic.BasicHTML.propertyKey));
                var text = control(editor.view(), javax.swing.JTextArea.class, "Value preview");
                control(editor.view(), JCheckBox.class, "Show uses").doClick(0);
                assertTrue(text.getText().endsWith(layer + " · weight"), text::getText);
                button(canvas(editor), layer).doClick(0);
                control(editor.parameters, JTextField.class, "Use name").setText("projection");
                button(editor.parameters, "Rename use").doClick(0);
                assertTrue(text.getText().endsWith("projection · weight"), text::getText);
                button(editor.view(), "Undo").doClick(0);
                assertTrue(text.getText().endsWith(layer + " · weight"));
                button(editor.view(), "Redo").doClick(0);
                assertTrue(text.getText().endsWith("projection · weight"));
            } finally { editor.close(); }
        });
    }

    @Test void displaysOneSharedSlotAndBothUsesFromTheTrainedSnapshot(@TempDir Path temp) throws Exception {
        var shared = Model.builder().input(DataType.FLOAT32, 1, 1).named("projection").linear(1).build();
        var model = Model.builder().input(DataType.FLOAT32, 1, 1).then("first", shared).then("second", shared).build();
        var training = monitoredTraining(model);
        var file = temp.resolve("trained.synmodel");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(training).compileTraining()) {
            session.run(List.of(HostValue.floats(Shape.of(1, 1), 2), HostValue.floats(Shape.of(1, 1), 1)));
            session.save(file);
        }
        var loaded = ModelFixtures.load(file);
        var state = loaded.artifact().state();
        var weight = model.schema().entries().stream().filter(entry -> entry.name().endsWith("/weight")).findFirst().orElseThrow();
        assertNotEquals(-1L, training.state().data(weight.name()).mismatch(state.data(weight.name())));
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(file, loaded, () -> {});
            try {
                var slots = control(editor.view(), JComboBox.class, "State slot");
                assertEquals(1, java.util.stream.IntStream.range(0, slots.getItemCount())
                        .filter(i -> slots.getItemAt(i).equals(weight.name())).count());
                slots.setSelectedItem(weight.name());
                var text = control(editor.view(), javax.swing.JTextArea.class, "Value preview");
                assertEquals("PARAMETER · " + ValueInspector.dense(weight.descriptor(), state.data(weight.name())), text.getText());
                control(editor.view(), JCheckBox.class, "Show uses").doClick(0);
                assertEquals(2, text.getText().lines().filter(line -> line.endsWith(" · weight")).count(), text::getText);
            } finally { editor.close(); }
        });
    }

    @Test void opensImportedReluForEditingInBothFormats(@TempDir Path temp) throws Exception {
        var relu = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, Shape.of(2))).relu().build();
        var onnx = temp.resolve("relu.onnx");
        Onnx.write(onnx, ModelPreparation.inference(relu, relu.initialState()));
        var saved = temp.resolve("relu.synmodel");
        for (var file : List.of(onnx, saved)) {
            var loaded = ModelFixtures.load(file);
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(file, loaded, () -> {});
                try {
                    assertTrue(editor.editable());
                } finally { editor.close(); }
            });
            if (file.equals(onnx)) Artifacts.save(saved, loaded.artifact());
        }
    }

    @Test void opensAuthoredModelsForEditingAndSavesImportedInferenceAsANativeCapture(@TempDir Path temp) throws Exception {
        var nativePath = Path.of("examples/audio-classification/tone-classifier.synmodel");
        var nativeSource = ModelFixtures.load(nativePath);
        var onnxPath = temp.resolve("classifier.onnx");
        Onnx.write(onnxPath, nativeSource.artifact());
        var imported = ModelFixtures.load(onnxPath);
        assertNull(imported.origin());
        var converted = temp.resolve("classifier.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var authored = new ModelEditor(nativePath, nativeSource, () -> {});
            try {
                assertTrue(authored.editable());
                assertEquals(nativePath, authored.path());
                control(authored.view(), JButton.class, "Undo");
                control(authored.view(), JTree.class, "Model catalog");
            } finally { authored.close(); }
        });

        for (var path : List.of(onnxPath, converted)) {
            var loaded = path.equals(onnxPath) ? imported : ModelFixtures.load(path);
            assertEquals("Captured", loaded.definition().layer().kind());
            assertEquals(imported.artifact().program(), loaded.artifact().program());
            assertSnapshot(imported.artifact().state(), loaded.artifact().state());
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(path, loaded, () -> {});
                try {
                    assertFalse(editor.editable());
                    assertNull(editor.path());
                    assertEquals("Parameters", editor.inspector.getTitleAt(0));
                    assertEquals("Connections", editor.inspector.getTitleAt(1));
                    control(editor.view(), JToggleButton.class, "Arrange →");
                    control(editor.view(), javax.swing.JScrollPane.class, "Model canvas");
                    button(canvas(editor), "Output").doClick(0);
                    var output = imported.artifact().program().outputNames().getFirst();
                    assertTrue(components(editor.connections).filter(JLabel.class::isInstance)
                            .map(JLabel.class::cast).anyMatch(label -> label.getText().startsWith(output + " · ")));
                    if (path.equals(onnxPath)) {
                        assertDoesNotThrow(() -> editor.save(converted));
                        assertEquals(converted, editor.path());
                        assertFalse(editor.needsSave());
                    }
                } finally { editor.close(); }
            });
            if (path.equals(onnxPath)) Files.delete(onnxPath);
        }
    }

    @Test void migratesArchivedGustyV5WithoutLosingPortsWeightsPredictionOrEditing(@TempDir Path temp) throws Exception {
        var legacy = Path.of("src/test/resources/legacy/gusty-forecast-v5.synmodel");
        var migrated = temp.resolve("forecast.synmodel");
        assertThrows(IOException.class, () -> ModelEditor.readSource(legacy, false));
        var old = ArtifactMigration.load(legacy).model();
        ArtifactMigration.migrate(legacy, migrated);
        var loaded = ModelFixtures.load(migrated);
        var opened = loaded.artifact();
        assertEquals(old.program().inputNames(), opened.program().inputNames());
        assertEquals(old.program().outputNames(), opened.program().outputNames());
        assertEquals(old.program().inputTypes(), opened.program().inputTypes());
        assertEquals(old.program().outputTypes(), opened.program().outputTypes());
        assertEquals(old.state().schema(), opened.state().schema());
        for (var entry : old.state().schema().entries())
            assertEquals(-1L, old.state().data(entry.name()).mismatch(opened.state().data(entry.name())), entry.name());
        assertEquals("Wired", loaded.definition().layer().kind());
        assertTrue(ModelFixtures.hasDiagramNodes(loaded.definition()));

        var edited = temp.resolve("edited.synmodel");
        var direction = modelDirection(opened) == Direction.RIGHT ? Direction.DOWN : Direction.RIGHT;
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(migrated, loaded, () -> {});
            try {
                assertTrue(editor.editable());
                control(editor.view(), JToggleButton.class, direction == Direction.RIGHT ? "Arrange →" : "Arrange ↓").doClick(0);
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });
        var reopened = ModelFixtures.load(edited);
        assertEquals(direction, modelDirection(reopened.artifact()));
        assertEquals(old.program().inputNames(), reopened.artifact().program().inputNames());
        assertEquals(old.program().outputNames(), reopened.artifact().program().outputNames());
        var inputs = old.program().inputTypes().stream().map(type -> {
            var shape = ((ValueType.Tensor) type).descriptor().shape();
            var values = new float[Math.toIntExact(shape.elementCount())];
            for (int i = 0; i < values.length; i++) values[i] = (i % 7 - 3) * .125f;
            return HostValue.floats(shape, values);
        }).toList();
        try (var runtime = Runtimes.open();
             var before = Execution.on(runtime).load(old).compileInference();
             var after = Execution.on(runtime).load(reopened.artifact()).compileInference()) {
            var expected = before.run(inputs).getFirst().toFloatArray();
            assertTrue(java.util.stream.IntStream.range(0, expected.length).allMatch(i -> Float.isFinite(expected[i])));
            assertArrayEquals(expected, after.run(inputs).getFirst().toFloatArray(), 1e-6f);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void insertsOnAnAdmittedV6ToneConnectionWithoutRebuildingTheUneditedFile(boolean atPublication, @TempDir Path temp)
            throws Exception {
        var archive = Path.of("src/test/resources/legacy/tone-classifier-v6.synmodel");
        var migrated = temp.resolve("tone.synmodel");
        var unchanged = temp.resolve("tone-copy.synmodel");
        var edited = temp.resolve("tone-edited.synmodel");
        ArtifactMigration.migrate(archive, migrated);
        var opened = ModelFixtures.load(migrated);
        var original = authored(opened.artifact());
        assertEquals("Sequential", original.structure().layer().kind());
        var producer = atPublication ? original.structure().children().getLast() : original.structure().children().getFirst();
        var activation = opened.definition().children().get(1);
        assertEquals("Tanh", activation.layer().kind());

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(migrated, opened, () -> {});
            try {
                var tree = layoutCatalog(editor, "leaky");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.LEAKY_RELU));
                assertTrue(button(editor.view(), "Add block").isEnabled());
                assertFalse(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(unchanged));
                if (atPublication) button(editor.view(), "Add block").doClick(0);
                else {
                    var canvas = canvas(editor);
                    var node = canvas.nodeFor(activation);
                    dragCatalogLayer(tree, ModelLayerCatalog.LEAKY_RELU, canvas, node.title() + " · " + node.portName(false, 0));
                }
                assertTrue(editor.needsSave(), editor.status::getText);
                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave());
                button(editor.view(), "Redo").doClick(0);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var copy = Artifacts.load(unchanged);
        assertEquals(opened.artifact().program(), copy.program());
        assertSnapshot(opened.artifact().state(), copy.state());

        var reopened = ModelFixtures.load(edited);
        var updated = authored(reopened.artifact());
        assertEquals("Wired", updated.structure().layer().kind());
        assertEquals(List.of("features"), reopened.artifact().program().inputNames());
        assertEquals(List.of("prediction"), reopened.artifact().program().outputNames());
        var oldIds = original.structure().children().stream().map(ModelStructure::useId).toList();
        var remainingIds = updated.structure().children().stream().map(ModelStructure::useId).filter(oldIds::contains).toList();
        assertEquals(oldIds, remainingIds);
        var relu = namedUse(updated, "leaky-relu-1");
        var newTanh = namedUse(updated, activation.layer().name());
        var ports = new AuthoredPorts(updated.graph());
        assertEquals(unalias(ports, namedUse(updated, producer.layer().name()).anchor().orElseThrow().result()),
                unalias(ports, ports.inputs(relu).getFirst()));
        var consumerOperand = atPublication ? updated.computation().graph().forwardOutputs().getFirst() : ports.inputs(newTanh).getFirst();
        assertEquals(unalias(ports, relu.anchor().orElseThrow().result()), unalias(ports, consumerOperand));
        assertSnapshot(opened.artifact().state(), reopened.artifact().state());
    }

    private static Direction modelDirection(ModelArtifact artifact) {
        return ModelLayout.direction(artifact.program().metadata().map(ModelMetadata::applicationProperties).orElseGet(Map::of));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void authoredCanvasShowsSavedGatherAndConcatOperandsInOrder(boolean dropoutFirst, @TempDir Path temp) throws Exception {
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(4));
        var builder = Model.builder().input(DataType.FLOAT32, 4)
                .named("selected").gather("ids", 0).input("ids", ids);
        var fork = builder.fork("features");
        if (dropoutFirst) {
            fork.branch("regularized", branch -> branch.named("drop").dropout(.5));
            fork.branch("plain", branch -> branch.identity());
        } else {
            fork.branch("plain", branch -> branch.identity());
            fork.branch("regularized", branch -> branch.named("drop").dropout(.5));
        }
        var model = fork.concat(0).named("classifier").linear(3).build();
        var original = model.source().orElseThrow().structure();
        String regularized = "features/regularized/drop";
        String plain = "features/plain";
        var branches = dropoutFirst ? List.of("features/regularized", plain) : List.of(plain, "features/regularized");
        var operands = dropoutFirst ? List.of(regularized, plain) : List.of(plain, regularized);
        var snapshot = model.initialState(Map.of("features/regularized/drop/rng",
                HostValue.longs(Shape.of(2), 42, 7).toByteArray()));
        var path = temp.resolve("authored.synmodel");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).inference(model).initialState(snapshot).compile()) {
            session.save(path);
        }

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        assertAuthoredConcat(authored(opened.artifact()), original, branches, operands);
        var copy = temp.resolve("moved.synmodel");
        var position = new Point();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                var canvas = canvas(editor);
                assertTrue(editor.editable());
                var gather = displayedUse(canvas, opened, original, "selected");
                assertEquals(List.of("Input", "Input"), List.of(
                        canvas.sourceOf(gather, 0).node().name(), canvas.sourceOf(gather, 1).node().name()));
                assertEquals(0, canvas.sourceOf(gather, 0).index());
                assertEquals(1, canvas.sourceOf(gather, 1).index());
                button(canvas, "selected").doClick(0);
                assertEquals(List.of("Data · FLOAT32 Shape[4]", "← input", "Indices · INT64 Shape[4]", "← ids",
                        "Output 1 · FLOAT32 Shape[4]"), labels(editor.connections));

                var dropout = displayedUse(canvas, opened, original, regularized);
                assertEquals(1, dropout.inputs().size(), "mode and saved RNG are not user data inlets");
                assertSame(gather, canvas.sourceOf(dropout, 0).node());
                displayedUse(canvas, opened, original, plain);
                var concat = displayedUse(canvas, opened, original, "features/merge");
                assertEquals(operands, List.of(canvas.sourceOf(concat, 0).node().name(), canvas.sourceOf(concat, 1).node().name()));
                var classifier = displayedUse(canvas, opened, original, "classifier");
                assertSame(concat, canvas.sourceOf(classifier, 0).node());
                assertTrue(concat.geometry().getPorts().get(0).getX() < concat.geometry().getPorts().get(1).getX());
                button(canvas, "features/merge").doClick(0);
                var id = control(editor.parameters, JTextField.class, "Use ID");
                assertEquals(use(original, "features/merge").orElseThrow().useId().orElseThrow().toString(), id.getText());
                assertFalse(id.isEditable());
                var ordered = List.of("Input 1 · FLOAT32 Shape[4]", "← " + operands.get(0),
                        "Input 2 · FLOAT32 Shape[4]", "← " + operands.get(1), "Output 1 · FLOAT32 Shape[8]");
                assertEquals(ordered, labels(editor.connections));

                control(editor.view(), JToggleButton.class, "Arrange →").doClick(0);
                assertEquals(ordered, labels(editor.connections));
                var arranged = canvas(editor);
                var horizontal = displayedUse(arranged, opened, original, "features/merge");
                assertTrue(horizontal.geometry().getPorts().get(0).getY() < horizontal.geometry().getPorts().get(1).getY());
                button(arranged, "Output").doClick(0);
                String publication = authored(opened.artifact()).outputNames().getFirst();
                assertEquals(List.of(publication + " · FLOAT32 Shape[3]", "← classifier"), labels(editor.connections));

                arranged.setSize(arranged.getPreferredSize());
                arranged.doLayout();
                var child = button(arranged, regularized);
                position.setLocation(child.getX() + 41, child.getY() + 29);
                mouse(child, MouseEvent.MOUSE_PRESSED, new Point(10, 10));
                mouse(child, MouseEvent.MOUSE_DRAGGED, new Point(51, 39));
                mouse(child, MouseEvent.MOUSE_RELEASED, new Point(10, 10));
                assertEquals(position, button(canvas(editor), regularized).getLocation());
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(copy));
            } finally { editor.close(); }
        });
        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(copy, false);
        var saved = reopened.artifact();
        var metadata = saved.program().metadata().orElseThrow();
        String childId = "use/" + use(original, regularized).orElseThrow().useId().orElseThrow();
        assertNull(opened.artifact().program().metadata()
                .map(before -> ModelLayout.position(before.applicationProperties(), childId)).orElse(null));
        assertEquals(position, ModelLayout.position(metadata.applicationProperties(), childId));
        assertEquals(Direction.RIGHT, ModelLayout.direction(metadata.applicationProperties()));
        assertEquals(opened.artifact().program().withMetadata(metadata), saved.program());
        assertSnapshot(snapshot, saved.state());
        assertAuthoredConcat(authored(saved), original, branches, operands);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(copy, reopened, () -> {});
            try {
                var canvas = canvas(editor);
                assertEquals(position, button(canvas, regularized).getLocation());
                var concat = displayedUse(canvas, reopened, original, "features/merge");
                assertEquals(operands, List.of(canvas.sourceOf(concat, 0).node().name(), canvas.sourceOf(concat, 1).node().name()));
                var classifier = displayedUse(canvas, reopened, original, "classifier");
                assertSame(concat, canvas.sourceOf(classifier, 0).node());
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
    }

    private static void assertAuthoredConcat(Model.Source source, ModelStructure original,
                                             List<String> branches, List<String> operands) {
        var fork = namedUse(source, "features");
        assertEquals(branches, fork.children().stream().limit(branches.size()).map(child -> child.layer().name()).toList());
        for (String name : Stream.concat(branches.stream(), Stream.of("features/regularized/drop", "features/merge", "classifier")).toList()) {
            assertEquals(use(original, name).orElseThrow().useId().orElseThrow(),
                    namedUse(source, name).useId().orElseThrow(), name);
        }
        var ports = new AuthoredPorts(source.graph());
        var result = namedUse(source, "features/merge").anchor().orElseThrow().result();
        var concat = ports.producer(result);
        var primitive = (GraphOperation.Primitive) concat.operation();
        assertEquals(new IndexOperation.Concat(0), primitive.operation());
        assertEquals(operands.stream().map(name -> namedUse(source, name).anchor().orElseThrow().result()).toList(), concat.inputs());
        assertEquals(List.of(result), ports.inputs(namedUse(source, "classifier")));
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void authoredGatherRewiresFromDiskAndDisconnectUndoRestoresTheSavedPrediction(
            String backend, @TempDir Path temp) throws Exception {
        assumeTrue(Runtimes.catalog().stream().anyMatch(provider -> provider.id().equals(backend)), backend + " is not installed");
        var model = authoredClassifier(0, 10, 42);
        var a2 = temp.resolve("a2-axis-zero.synmodel");
        var movedFile = temp.resolve("a2-moved.synmodel");
        var a3 = temp.resolve("a3-bypass.synmodel");
        var restoredFile = temp.resolve("a3-restored.synmodel");
        var equivalentAxis = temp.resolve("a3-negative-axis.synmodel");
        var invalidFile = temp.resolve("disconnected.synmodel");
        var modelState = model.initialState(Map.of(
                "encoder/weight", diagonal(64, 128, .75f), "encoder/bias", uniformBias(64, .125f),
                "head/weight", diagonal(10, 64, .5f), "head/bias", uniformBias(10, -.0625f)));
        var a2Run = ModelPreparation.training(model, modelState,
                new ModelPreparation.Objective(0, model.outputDescriptor(), (prediction, target) -> {
                    var error = prediction.sub(target);
                    return error.mul(error).mean();
                }, Map.of()), Optional.empty(), new Sgd(.05, .5, 0), false, Optional.empty());
        var metadata = new ModelMetadata("Classifier", "", "", "", 0, "",
                Map.of("fixture", "a2"), "", Map.of());
        RunFiles.save(a2, new RunCheckpoint(new ModelArtifact(a2Run.program().withMetadata(metadata), a2Run.state()),
                RunOptions.epochs(1), new BatchSourceState("train", "data", 0, 0, new byte[0]),
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0)));
        var a2Version = Artifacts.versionToken(a2);
        var original = Artifacts.load(a2);

        var opened = ModelEditor.readSource(a2, false);
        var position = new Point();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(a2, opened, () -> {});
            try {
                assertTrue(editor.editable());
                var canvas = canvas(editor);
                var wide = new Dimension(1100, canvas.getPreferredSize().height);
                canvas.setSize(wide);
                canvas.doLayout();
                var inputPosition = button(canvas, "Input").getLocation();
                var outputPosition = button(canvas, "Output").getLocation();
                var encoder = button(canvas, "encoder");
                position.setLocation(encoder.getX() + 41, encoder.getY() + 29);
                mouse(encoder, MouseEvent.MOUSE_PRESSED, new Point(10, 10));
                mouse(encoder, MouseEvent.MOUSE_DRAGGED, new Point(51, 39));
                mouse(encoder, MouseEvent.MOUSE_RELEASED, new Point(10, 10));
                var movedCanvas = canvas(editor);
                movedCanvas.setSize(wide);
                movedCanvas.doLayout();
                assertEquals(position, button(movedCanvas, "encoder").getLocation());
                assertEquals(inputPosition, button(movedCanvas, "Input").getLocation());
                assertEquals(outputPosition, button(movedCanvas, "Output").getLocation());
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(movedFile));
            } finally { editor.close(); }
        });
        var moved = Artifacts.load(movedFile);
        var movedMetadata = moved.program().metadata().orElseThrow();
        var originalSource = authored(original);
        var encoderId = namedUse(originalSource, "encoder").useId().orElseThrow();
        assertTrue(movedMetadata.applicationProperties().containsKey("workbench.position/use/" + encoderId));
        assertEquals("a2", movedMetadata.properties().get("fixture"));
        var anchoredPositionKeys = originalSource.structure().children().stream()
                .flatMap(layer -> layer.useId().stream()).map(id -> "workbench.position/use/" + id).toList();
        assertTrue(movedMetadata.applicationProperties().keySet().stream().filter(key -> key.startsWith("workbench.position/"))
                .allMatch(anchoredPositionKeys::contains));
        assertEquals(original.program().withMetadata(movedMetadata), moved.program());
        assertSnapshot(original.state(), moved.state());
        assertArrayEquals(original.runSection().orElseThrow().bytes(), moved.runSection().orElseThrow().bytes());
        assertTrue(RunFiles.decode(moved).isPresent());

        var movedSource = ModelEditor.readSource(movedFile, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(movedFile, movedSource, () -> {});
            try {
                assertEquals(position, button(canvas(editor), "encoder").getLocation());
                dragWire(canvas(editor), "encoder · Output 1", "selected · Input 2", 0);
                assertTrue(editor.status.getText().contains("selected.indices"), editor.status::getText);
                assertFalse(editor.needsSave(), "the rejected FLOAT32 drop is not a revision");
                dragWire(canvas(editor), "encoder · Output 1", "selected · Input 1", 0);
                assertDoesNotThrow(() -> editor.save(a3));
                var bypassVersion = assertDoesNotThrow(() -> Artifacts.versionToken(a3));
                var indices = button(canvas(editor), "selected · Input 2");
                var disconnect = (JMenuItem) indices.getComponentPopupMenu().getComponent(0);
                assertEquals("Disconnect input", disconnect.getText());
                disconnect.doClick(0);
                assertInvalidGatherSave(editor, invalidFile);
                assertInvalidGatherSave(editor, a3);
                assertEquals(bypassVersion, assertDoesNotThrow(() -> Artifacts.versionToken(a3)));
                button(editor.view(), "Undo").doClick(0);
                button(canvas(editor), "selected").doClick(0);
                assertTrue(labels(editor.connections).containsAll(List.of("← encoder", "← ids")));
                button(editor.view(), "Redo").doClick(0);
                assertInvalidGatherSave(editor, invalidFile);
                button(editor.view(), "Undo").doClick(0);
                assertDoesNotThrow(() -> editor.save(restoredFile));

                button(canvas(editor), "encoder").doClick(0);
                control(editor.parameters, JTextField.class, "Use name").setText("Input");
                button(editor.parameters, "Rename use").doClick(0);
                button(canvas(editor), "selected").doClick(0);
                assertTrue(labels(editor.connections).containsAll(List.of("← Input", "← ids")));
                assertFalse(labels(editor.connections).contains("← input"));
                button(editor.view(), "Undo").doClick(0);
                button(canvas(editor), "selected").doClick(0);
                editor.inspector.setSelectedIndex(0);
                var axis = control(editor.parameters, JTextField.class, "Axis");
                assertEquals("0", axis.getText());
                axis.setText("-3");
                button(editor.parameters, "Apply axis").doClick(0);
                assertDoesNotThrow(() -> editor.save(equivalentAxis));
            } finally { editor.close(); }
        });
        assertFalse(Files.exists(invalidFile));
        assertEquals(a2Version, Artifacts.versionToken(a2));

        var data = new float[2 * 8 * 128];
        for (int i = 0; i < data.length; i++) data[i] = ((i * 43 % 251) - 125) / 128f;
        var ids = new long[]{1, 0, 1};
        var input = List.of(HostValue.floats(Shape.of(2, 8, 128), data), HostValue.longs(Shape.of(3), ids));
        var afterBypass = Artifacts.load(a3);
        var afterUndo = Artifacts.load(restoredFile);
        var afterAxis = Artifacts.load(equivalentAxis);
        assertGather(originalSource, "activation", "0");
        for (var artifact : List.of(afterBypass, afterUndo, afterAxis)) {
            var source = authored(artifact);
            assertGather(source, "encoder", artifact == afterAxis ? "-3" : "0");
            var activation = namedUse(source, "activation");
            assertEquals(namedUse(originalSource, "activation").useId(), activation.useId());
            assertEquals(namedUse(originalSource, "activation").anchor(), activation.anchor());
            assertFalse(source.graph().nodes().stream().anyMatch(node -> node.inputs().contains(activation.anchor().orElseThrow().result())));
            assertEquals(originalSource.stateSlots(), source.stateSlots());
            assertSnapshot(modelState, artifact.state());
            assertTrue(artifact.program().training().isEmpty());
            assertTrue(artifact.runSection().isEmpty());
        }
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            var expectedA2 = axisZeroReference(data, ids, true);
            var expectedA3 = axisZeroReference(data, ids, false);
            var before = predict(execution, original, input, Shape.of(3, 8, 10));
            assertArrayEquals(expectedA2, before, 3e-6f);
            assertArrayEquals(before, predict(execution, moved, input, Shape.of(3, 8, 10)));
            var bypass = predict(execution, afterBypass, input, Shape.of(3, 8, 10));
            assertArrayEquals(expectedA3, bypass, 3e-6f);
            assertArrayEquals(bypass, predict(execution, afterUndo, input, Shape.of(3, 8, 10)));
            assertArrayEquals(expectedA3, predict(execution, afterAxis, input, Shape.of(3, 8, 10)), 3e-6f);
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void authoredSavedRunCopiesB1AndReplacesTheRenamedB2Head(String backend, @TempDir Path temp) throws Exception {
        assumeTrue(Runtimes.catalog().stream().anyMatch(provider -> provider.id().equals(backend)), backend + " is not installed");
        var shape = Shape.of(2, 8, 128);
        var ids = Shape.of(3);
        var model = authoredClassifier(1, 10, 42);
        var data = new float[Math.toIntExact(shape.elementCount())];
        for (int i = 0; i < data.length; i++) data[i] = ((i % 19) - 8) / 19f;
        var target = model.outputDescriptor();
        var expected = new float[Math.toIntExact(target.shape().elementCount())];
        Arrays.fill(expected, .75f);
        var batches = temp.resolve("b1.synbatches");
        var input = List.of(HostValue.floats(shape, data), HostValue.longs(ids, 0, 1, 0));
        BatchFiles.save(batches, List.of(new TrainingBatch(
                List.of(input.getFirst(), input.getLast(), HostValue.floats(target.shape(), expected)), 2)));

        var initial = ModelPreparation.training(model, model.initialState(),
                new ModelPreparation.Objective(0, target, (prediction, desired) -> {
                    var error = prediction.sub(desired);
                    return error.mul(error).mean();
                }, Map.of()),
                Optional.of(new ModelPreparation.Evaluation(0, target, Map.of("loss", (prediction, desired) -> {
                    var error = prediction.sub(desired);
                    return MetricValue.mean(error.mul(error));
                }))), new Sgd(.05, .5, 0), false, Optional.empty());
        var path = temp.resolve("b1-trained.synmodel");
        var modelOnly = temp.resolve("b1-model.synmodel");
        RunCheckpoint trained;
        float[] prediction;
        var options = RunOptions.epochs(1).monitor(ValidationMonitor.minimize("loss"));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var train = BatchFiles.open(batches); var valid = BatchFiles.open(batches);
             var runner = TrainingRunner.create(runtime, initial, train, valid, options, new RunTrace())) {
            runner.run();
            trained = runner.checkpoint();
            assertEquals(1, trained.progress().completedBatches());
            assertEquals(1, trained.metrics().lastEpoch().orElseThrow().validation().orElseThrow().observedBatches());
            var learned = trained.model().state();
            for (var name : List.of("encoder/weight", "encoder/bias", "head/weight", "head/bias")) {
                assertTrue(initial.state().data(name).mismatch(learned.data(name)) >= 0, name);
                String momentum = "optimizer/sgd/momentum/" + name;
                assertTrue(initial.state().data(momentum).mismatch(learned.data(momentum)) >= 0, momentum);
            }
            assertEquals(-1L, learned.data("optimizer/sgd/step").mismatch(HostValue.longs(Shape.scalar(), 1).data()));
            try (var session = Execution.on(runtime).load(trained.model()).compileInference()) {
                prediction = session.run(input).getFirst().toFloatArray();
            }
            RunFiles.save(path, trained);
            Artifacts.save(modelOnly, runner.modelArtifact());
        }
        var frozen = Artifacts.load(modelOnly);
        assertTrue(frozen.runSection().isEmpty());
        assertSnapshot(trained.model().state(), frozen.state());
        assertEquals(model.source(), frozen.program().source());

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        assertSnapshot(trained.model().state(), opened.artifact().state());
        assertEquals(model.source(), opened.artifact().program().source());
        var copied = temp.resolve("b1-copy.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                assertTrue(editor.editable());
                var canvas = canvas(editor);
                var original = model.source().orElseThrow().structure();
                var encoder = displayedUse(canvas, opened, original, "encoder");
                var activation = displayedUse(canvas, opened, original, "activation");
                var selected = displayedUse(canvas, opened, original, "selected");
                var head = displayedUse(canvas, opened, original, "head");
                assertEquals(1, encoder.inputs().size());
                assertEquals("Input", canvas.sourceOf(encoder, 0).node().name());
                assertSame(encoder, canvas.sourceOf(activation, 0).node());
                assertSame(activation, canvas.sourceOf(selected, 0).node());
                assertEquals(1, head.inputs().size());
                assertSame(selected, canvas.sourceOf(head, 0).node());
                button(canvas, "selected").doClick(0);
                assertTrue(labels(editor.connections).containsAll(List.of("← activation", "← ids")));
                assertFalse(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(copied));
            } finally { editor.close(); }
        });
        var copy = RunFiles.load(copied);
        assertEquals(trained.progress(), copy.progress());
        assertEquals(trained.validationSource(), copy.validationSource());
        assertEquals(trained.metrics(), copy.metrics());
        assertEquals(trained.model().program(), copy.model().program());
        assertSnapshot(trained.model().state(), copy.model().state());
        assertEquals(-1L, Files.mismatch(path, copied));
        var b1 = Artifacts.load(copied);
        var b1Source = authored(b1);
        var encoder = namedUse(b1Source, "encoder");
        var b2Path = temp.resolve("b2-backbone.synmodel");
        // Seed the disk input that Studio would hand off: the same trained run with a renamed use.
        Artifacts.save(b2Path, ModelRevision.open(b1).withUseName(encoder.useId().orElseThrow(), "backbone")
                .build(true).artifact());
        var b2Version = Artifacts.versionToken(b2Path);
        var b2 = Artifacts.load(b2Path);
        var b2Source = authored(b2);
        assertRunPreserved(b1, b2);
        assertEquals(encoder.useId(), namedUse(b2Source, "backbone").useId());
        var b2Opened = ModelEditor.readSource(b2Path, false);
        var renamedPath = temp.resolve("b2-workbench-label.synmodel");
        var narrowPath = temp.resolve("b3-three.synmodel");
        var sameWidthPath = temp.resolve("b3-ten.synmodel");
        long headSeed = 713;
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(b2Path, b2Opened, () -> {});
            try {
                button(canvas(editor), "backbone").doClick(0);
                var name = control(editor.parameters, JTextField.class, "Use name");
                assertEquals("backbone", name.getText());
                name.setText("features");
                button(editor.parameters, "Rename use").doClick(0);
                button(canvas(editor), "features");
                assertDoesNotThrow(() -> editor.save(renamedPath));
            } finally { editor.close(); }
            replaceHeadThroughEditor(b2Path, b2Opened, narrowPath, 3, headSeed);
            replaceHeadThroughEditor(b2Path, b2Opened, sameWidthPath, 10, headSeed);
        });
        var renamed = Artifacts.load(renamedPath);
        assertRunPreserved(b2, renamed);
        assertEquals(encoder.useId(), namedUse(authored(renamed), "features").useId());
        assertGather(authored(renamed), "activation", "1");

        var three = Artifacts.load(narrowPath);
        var ten = Artifacts.load(sameWidthPath);
        var reopenedHead = ModelEditor.readSource(narrowPath, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(narrowPath, reopenedHead, () -> {});
            try {
                button(canvas(editor), "head").doClick(0);
                var recorded = control(editor.parameters, JTextField.class, "Saved glorot uniform.v1 seed");
                var independentlyAuthored = authoredClassifier(1, 3, headSeed).source().orElseThrow();
                assertEquals(namedUse(independentlyAuthored, "head").attributes().get("synaptik.init.glorot_uniform.v1"), recorded.getText());
                assertFalse(recorded.isEditable());
                var replacement = control(editor.parameters, JTextField.class, "Replacement seed");
                assertEquals("0", replacement.getText());
                assertTrue(replacement.isEditable());
            } finally { editor.close(); }
        });
        var narrowHead = assertReplacedHead(b2, three, 3, headSeed);
        var sameWidthHead = assertReplacedHead(b2, ten, 10, headSeed);
        assertNotEquals(narrowHead, sameWidthHead);
        for (var output : List.of(narrowPath, sameWidthPath)) {
            var refusal = assertThrows(IOException.class, () -> RunFiles.load(output));
            assertTrue(refusal.getMessage().contains("no run continuation"), refusal::getMessage);
        }
        var freshSgd = new Sgd(.025, .25, 0);
        var replacementTarget = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 3));
        var fresh = ModelRevision.open(three).build(true).prepareTraining(0, replacementTarget, (predictionValue, desired) -> {
            var error = predictionValue.sub(desired);
            return error.mul(error);
        }, freshSgd);
        var step = fresh.program().training().orElseThrow();
        var trainingGraph = step.graph().graph().graph();
        assertEquals(replacementTarget, trainingGraph.value(trainingGraph.inputs().get(model.inputDescriptors().size())).descriptor());
        assertEquals(freshSgd, step.optimizer());
        assertEquals(-1L, fresh.state().data("optimizer/sgd/step").mismatch(HostValue.longs(Shape.scalar(), 0).data()));
        assertEquals(b2Version, Artifacts.versionToken(b2Path));
        assertEquals(-1L, Files.mismatch(path, copied));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            for (var artifact : List.of(b1, b2, renamed))
                assertArrayEquals(prediction, predict(execution, artifact, input, Shape.of(2, 3, 10)));
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void removesOnlyTheSelectedAuthoredLayerAndPersistsTheBypass(boolean shortcut, @TempDir Path temp) throws Exception {
        var data = HostValue.floats(Shape.of(2), -8, 3);
        var model = Model.builder().inputExact(data.descriptor())
                .named("keep").leakyRelu(.5).named("drop").leakyRelu(.25).build();
        var original = ModelPreparation.inference(model, model.initialState());
        var keepId = namedUse(authored(original), "keep").useId().orElseThrow();
        var dropId = namedUse(authored(original), "drop").useId().orElseThrow();
        var keepPosition = new Point(85, 110);
        var dropPosition = new Point(90, 240);
        var placement = new ModelLayout(Direction.DOWN, Map.of("use/" + keepId, keepPosition, "use/" + dropId, dropPosition));
        var input = temp.resolve("with-layer.synmodel");
        var edited = temp.resolve("without-layer.synmodel");
        Artifacts.save(input, ModelProperties.update(original, placement::write));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                var canvas = canvas(editor);
                button(canvas, "drop").doClick(0);
                assertEquals(dropId.toString(), control(editor.parameters, JTextField.class, "Use ID").getText());
                var delete = button(editor.parameters, "Delete layer");
                assertTrue(delete.isEnabled());
                if (shortcut) deleteSelection(canvas);
                else delete.doClick(0);

                assertTrue(editor.needsSave());
                assertTrue(editor.status.getText().startsWith("Model valid"), editor.status::getText);
                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave());
                assertEquals(dropId.toString(), control(editor.parameters, JTextField.class, "Use ID").getText());
                assertEquals(dropPosition, button(canvas(editor), "drop").getLocation());
                button(editor.view(), "Redo").doClick(0);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(edited, false);
        var result = reopened.artifact();
        assertEquals(List.of(keepId),
                authored(result).structure().children().stream().map(child -> child.useId().orElseThrow()).toList());
        assertEquals(Map.of("use/" + keepId, keepPosition),
                ModelLayout.read(result.program().metadata().orElseThrow().applicationProperties()).positions());
        try (var runtime = Runtimes.open()) {
            var execution = Execution.on(runtime);
            assertArrayEquals(new float[]{-1, 3}, predict(execution, original, List.of(data), Shape.of(2)));
            assertArrayEquals(new float[]{-4, 3}, predict(execution, result, List.of(data), Shape.of(2)));
        }
    }

    @Test void disconnectedUseCannotBeRemovedButDoesNotBlockRemovalOfAConnectedUse(@TempDir Path temp) throws Exception {
        var input = temp.resolve("with-disconnectable-layers.synmodel");
        var target = temp.resolve("still-disconnected.synmodel");
        var model = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2)))
                .named("blocked").identity().named("bypass").identity().named("resize").linear(3).build();
        Artifacts.save(input, ModelPreparation.inference(model, model.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        var original = authored(opened.artifact());
        var blockedId = namedUse(original, "blocked").useId().orElseThrow().toString();
        var bypassId = namedUse(original, "bypass").useId().orElseThrow().toString();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                var canvas = canvas(editor);
                button(canvas, "resize").doClick(0);
                assertNoLayerDelete(editor);

                var inlet = button(canvas, "blocked · Input 1");
                ((JMenuItem) inlet.getComponentPopupMenu().getComponent(0)).doClick(0);
                canvas = canvas(editor);
                button(canvas, "blocked").doClick(0);
                assertNoLayerDelete(editor);
                deleteSelection(canvas);
                assertEquals("Reconnect disconnected inputs before deleting blocked.", editor.status.getText());
                assertEquals(blockedId, control(editor.parameters, JTextField.class, "Use ID").getText());
                assertThrows(IOException.class, () -> editor.save(target));

                button(canvas(editor), "bypass").doClick(0);
                button(editor.parameters, "Delete layer").doClick(0);
                assertEquals("Disconnected input: blocked.input/0", editor.status.getText());
                assertThrows(IOException.class, () -> editor.save(target));
                button(editor.view(), "Undo").doClick(0);
                assertEquals(bypassId, control(editor.parameters, JTextField.class, "Use ID").getText());
                assertEquals("Disconnected input: blocked.input/0", editor.status.getText());
                button(editor.view(), "Redo").doClick(0);
                assertTrue(components(canvas(editor)).filter(JButton.class::isInstance)
                        .noneMatch(component -> "bypass".equals(component.getAccessibleContext().getAccessibleName())));
                assertEquals("Disconnected input: blocked.input/0", editor.status.getText());
            } finally { editor.close(); }
        });
    }

    @Test void removesAnEnclosingWiredBlockWithoutChangingItsWiringProjectionFirst(@TempDir Path temp) throws Exception {
        var data = HostValue.floats(Shape.of(1, 2), -8, 3);
        var signature = List.of(data.descriptor());
        var identity = Model.builder().inputExact(data.descriptor()).named("unchanged").identity().build();
        var activation = Model.builder().inputExact(data.descriptor()).named("activation").relu().build();
        var name = "<html>keep";
        var draft = ModelRevision.createNative(signature, PrecisionPolicy.FLOAT32);
        var keep = draft.withBlockAtPublication(0, "unchanged", identity, 0, List.of()).build(false).model().orElseThrow();
        var wrapped = draft.withBlockAtPublication(0, "activation", activation, 0, List.of()).build(false).model().orElseThrow();
        var original = draft.withBlockAtPublication(0, "keep", keep, 0, List.of())
                .withBlockAtPublication(0, name, wrapped, 0, List.of()).build(false).artifact();
        var originalBlock = namedUse(authored(original), name);
        var descendant = originalBlock.children().stream().filter(child -> child.layer().name().endsWith("activation"))
                .findFirst().orElseThrow();
        var descendantId = "use/" + descendant.useId().orElseThrow();
        var position = new Point(85, 110);
        var layout = new ModelLayout(Direction.DOWN, Map.of(descendantId, position));
        var input = temp.resolve("wrapped.synmodel");
        var target = temp.resolve("unwrapped.synmodel");
        Artifacts.save(input, ModelProperties.update(original, layout::write));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                var block = control(editor.view(), JComboBox.class, "Enclosing block");
                assertTrue(block.isVisible());
                assertPlainComboLabels(block, List.of("keep", name));
                assertEquals("keep", block.getSelectedItem().toString());
                block.setSelectedIndex(1);
                assertEquals(name, block.getSelectedItem().toString());
                var canvas = canvas(editor);
                assertTrue(components(canvas).filter(JButton.class::isInstance)
                        .noneMatch(component -> name.equals(component.getAccessibleContext().getAccessibleName())));
                var delete = button(editor.view(), "Delete " + name);
                assertTrue(delete.isVisible() && delete.isEnabled());
                delete.doClick(0);
                assertTrue(editor.needsSave());
                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave());
                assertEquals(name, block.getSelectedItem().toString());
                assertTrue(button(editor.view(), "Delete " + name).isVisible());
                button(editor.view(), "Redo").doClick(0);
                assertEquals("keep", block.getSelectedItem().toString());
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });
        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(target, false);
        var retained = authored(original).structure().children().stream().map(ModelStructure::useId)
                .filter(id -> !id.equals(originalBlock.useId())).toList();
        assertEquals(retained, authored(reopened.artifact()).structure().children().stream().map(ModelStructure::useId).toList());
        assertTrue(ModelLayout.read(reopened.artifact().program().metadata().orElseThrow().applicationProperties()).positions().isEmpty());
        assertEquals(original.program().outputNames(), reopened.artifact().program().outputNames());
        try (var runtime = Runtimes.open()) {
            var execution = Execution.on(runtime);
            assertArrayEquals(new float[]{0, 3}, predict(execution, original, List.of(data), Shape.of(1, 2)));
            assertArrayEquals(data.toFloatArray(), predict(execution, reopened.artifact(), List.of(data), Shape.of(1, 2)));
        }
    }

    private static void assertNoLayerDelete(ModelEditor editor) {
        assertTrue(components(editor.parameters).filter(JButton.class::isInstance)
                .map(JButton.class::cast).noneMatch(action -> action.getText().equals("Delete layer")));
    }

    private static void deleteSelection(NetworkCanvas canvas) {
        var binding = canvas.getInputMap().get(KeyStroke.getKeyStroke(KeyEvent.VK_DELETE, 0));
        canvas.getActionMap().get(binding).actionPerformed(new ActionEvent(canvas, 0, "Delete"));
    }

    @Test void authoredActivationOptionsEditInPlaceAndSurviveReopening(@TempDir Path temp) throws Exception {
        record Option(String use, String attribute, String field, String action, String before, String after) {}
        var options = List.of(
                new Option("leaky", "negativeSlope", "Negative slope", "Apply negative slope", "0.01", "-0.125"),
                new Option("exponential", "alpha", "Alpha", "Apply alpha", "1.0", "0.625"),
                new Option("probabilities", "axis", "Axis", "Apply axis", "1", "-2"),
                new Option("logProbabilities", "axis", "Axis", "Apply axis", "-1", "0"));
        var model = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)))
                .named("leaky").leakyRelu(.01).named("exponential").elu(1)
                .named("probabilities").softmax(1).named("logProbabilities").logSoftmax(-1)
                .named("gaussian").gelu().build();
        var input = temp.resolve("activations.synmodel");
        var edited = temp.resolve("activations-edited.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, model.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        var original = authored(opened.artifact());
        var geluId = namedUse(original, "gaussian").useId().orElseThrow().toString();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                for (var option : options) {
                    button(canvas(editor), option.use()).doClick(0);
                    var field = control(editor.parameters, JTextField.class, option.field());
                    assertEquals(option.before(), field.getText());
                    field.setText(option.after());
                    button(editor.parameters, option.action()).doClick(0);
                    assertEquals(option.after(), control(editor.parameters, JTextField.class, option.field()).getText());
                }
                button(canvas(editor), "gaussian").doClick(0);
                var approximation = control(editor.parameters, JComboBox.class, "GELU approximation");
                assertEquals("Exact", approximation.getSelectedItem());
                approximation.setSelectedItem("Tanh approximation");
                button(editor.parameters, "Apply approximation").doClick(0);
                assertEquals("gaussian", control(editor.parameters, JTextField.class, "Use name").getText());
                assertEquals(geluId, control(editor.parameters, JTextField.class, "Use ID").getText());
                assertEquals("Tanh approximation",
                        control(editor.parameters, JComboBox.class, "GELU approximation").getSelectedItem());
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(edited, false);
        var saved = authored(reopened.artifact());
        for (var option : options) {
            var use = namedUse(saved, option.use());
            assertEquals(namedUse(original, option.use()).useId(), use.useId());
            assertEquals(option.after(), use.attributes().get(option.attribute()));
        }
        var gelu = namedUse(saved, "gaussian");
        assertEquals(geluId, gelu.useId().orElseThrow().toString());
        assertEquals("geluTanhApproximation", gelu.layer().kind());
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(edited, reopened, () -> {});
            try {
                for (var option : options) {
                    button(canvas(editor), option.use()).doClick(0);
                    assertEquals(option.after(), control(editor.parameters, JTextField.class, option.field()).getText());
                }
                button(canvas(editor), "gaussian").doClick(0);
                assertEquals("Tanh approximation",
                        control(editor.parameters, JComboBox.class, "GELU approximation").getSelectedItem());
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
    }

    @Test void authoredBatchNormEditsRetainTheUseAndSavedState(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 2, 3).named("norm").batchNorm(1, .25, .03125).build();
        var channels = Shape.of(3);
        var snapshot = model.initialState(Map.of(
                "norm/scale", HostValue.floats(channels, 2, 3, 4).toByteArray(),
                "norm/bias", HostValue.floats(channels, 1, -2, 3).toByteArray(),
                "norm/runningMean", HostValue.floats(channels, 4, -5, 6).toByteArray(),
                "norm/runningVariance", HostValue.floats(channels, 7, 8, 9).toByteArray()));
        var input = temp.resolve("batch-norm.synmodel");
        var edited = temp.resolve("batch-norm-edited.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, snapshot));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        var before = namedUse(authored(opened.artifact()), "norm");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                button(canvas(editor), "norm").doClick(0);
                var epsilon = control(editor.parameters, JTextField.class, "Epsilon");
                assertEquals("0.03125", epsilon.getText());
                epsilon.setText("0");
                button(editor.parameters, "Apply epsilon").doClick(0);
                assertTrue(editor.status.getText().contains("epsilon"), editor.status::getText);
                assertFalse(editor.needsSave());

                epsilon.setText("0.125");
                button(editor.parameters, "Apply epsilon").doClick(0);
                var momentum = control(editor.parameters, JTextField.class, "Momentum");
                assertEquals("0.25", momentum.getText());
                momentum.setText("0.75");
                button(editor.parameters, "Apply momentum").doClick(0);
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(edited, false);
        var after = namedUse(authored(reopened.artifact()), "norm");
        assertEquals(before.useId(), after.useId());
        assertEquals(before.stateUses(), after.stateUses());
        assertSnapshot(snapshot, reopened.artifact().state());
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(edited, reopened, () -> {});
            try {
                button(canvas(editor), "norm").doClick(0);
                assertEquals(before.useId().orElseThrow().toString(), control(editor.parameters, JTextField.class, "Use ID").getText());
                assertEquals("0.125", control(editor.parameters, JTextField.class, "Epsilon").getText());
                assertEquals("0.75", control(editor.parameters, JTextField.class, "Momentum").getText());
            } finally { editor.close(); }
        });
    }

    @ParameterizedTest
    @ValueSource(strings = {"first", "second"})
    void authoredRotaryBaseEditKeepsBothUseIdsAndOnlyChangesTheSelectedRope(String selected, @TempDir Path temp)
            throws Exception {
        var sideShape = Shape.of(1, 3);
        var model = Model.builder().input(DataType.FLOAT32, 1, 2, 3, 4)
                .input("positions", new TensorDescriptor(DataType.INT64, sideShape))
                .input("valid", new TensorDescriptor(DataType.BOOL, sideShape))
                .named("first").rotaryPositions(100, "positions", "valid")
                .named("second").rotaryPositions(10_000, "positions", "valid").build();
        var input = temp.resolve("rotary.synmodel");
        var edited = temp.resolve("rotary-edited.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, model.initialState()));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        var original = authored(opened.artifact());
        var firstId = namedUse(original, "first").useId().orElseThrow();
        var secondId = namedUse(original, "second").useId().orElseThrow();
        assertNotEquals(firstId, secondId);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                button(canvas(editor), selected).doClick(0);
                assertEquals((selected.equals("first") ? firstId : secondId).toString(),
                        control(editor.parameters, JTextField.class, "Use ID").getText());
                var inlets = labels(editor.connections);
                assertTrue(inlets.contains("Data · FLOAT32 " + Shape.of(1, 2, 3, 4)), inlets::toString);
                assertTrue(inlets.contains("Positions · INT64 " + sideShape), inlets::toString);
                assertTrue(inlets.contains("Mask · BOOL " + sideShape), inlets::toString);

                var base = control(editor.parameters, JTextField.class, "Base");
                assertEquals(selected.equals("first") ? 100.0 : 10_000.0, Double.parseDouble(base.getText()));
                base.setText("256");
                button(editor.parameters, "Apply base").doClick(0);
                assertTrue(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(edited, false);
        var saved = authored(reopened.artifact());
        var first = namedUse(saved, "first");
        var second = namedUse(saved, "second");
        assertEquals(firstId, first.useId().orElseThrow());
        assertEquals(secondId, second.useId().orElseThrow());
        assertEquals(selected.equals("first") ? 256.0 : 100.0, Double.parseDouble(first.attributes().get("base")));
        assertEquals(selected.equals("second") ? 256.0 : 10_000.0, Double.parseDouble(second.attributes().get("base")));
    }

    @Test void authoredLearnedPositionCapacityReinitializesTheResizedWeightAndKeepsPorts(@TempDir Path temp)
            throws Exception {
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 4));
        var options = InitializationOptions.defaults(41);
        var model = Positions.learned("pos", data, 8, true, true, PrecisionPolicy.FLOAT32, options);
        var input = temp.resolve("positions.synmodel");
        var edited = temp.resolve("positions-edited.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, model.initialState()));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        var original = namedUse(authored(opened.artifact()), "pos");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                button(canvas(editor), "pos").doClick(0);
                var capacity = control(editor.parameters, JTextField.class, "Position capacity");
                assertEquals("8", capacity.getText());
                capacity.setText("10");
                button(editor.parameters, "Apply position capacity").doClick(0);
                assertTrue(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(edited, false);
        var saved = namedUse(authored(reopened.artifact()), "pos");
        assertEquals(original.useId().orElseThrow(), saved.useId().orElseThrow());
        assertEquals(original.layer().inputs(), saved.layer().inputs());
        assertEquals(original.layer().outputs(), saved.layer().outputs());
        assertEquals("10", saved.attributes().get("maxLength"));
        var actualState = reopened.artifact().state();
        assertEquals(Shape.of(10, 4), actualState.schema().entry("pos/weight").descriptor().shape());
        var expected = Positions.learned("pos", data, 10, true, true, PrecisionPolicy.FLOAT32, options);
        assertSlot(expected.initialState(), actualState, "pos/weight");
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void crossAttentionReconnectsTheNamedValuePortWithoutReplacingItsByteState(boolean weights, @TempDir Path temp) throws Exception {
        var query = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 2));
        var memory = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 2));
        var model = Attention.cross("cross", query, memory, memory,
                Attention.Options.defaults(1, PrecisionPolicy.FLOAT32, 12)
                        .bias(false).returnWeights(weights));
        var snapshot = model.initialState();
        var input = temp.resolve("cross-attention.synmodel");
        var edited = temp.resolve("reconnected-attention.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, snapshot));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                assertTrue(button(canvas(editor), "cross · output").isVisible());
                if (weights) assertTrue(button(canvas(editor), "cross/weights · weights").isVisible());
                dragWire(canvas(editor), "Input · Output 2", "cross · value", 0);
                assertTrue(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = Artifacts.load(edited);
        var source = authored(reopened);
        var block = namedUse(source, "cross");
        var use = weights ? block.children().getFirst() : block;
        var operands = new AuthoredPorts(source.graph()).inputs(use);
        int keyPort = source.inputs().get(1).graphInputIndex();
        assertEquals(source.graph().inputs().get(keyPort), operands.get(2));
        assertEquals(weights ? List.of("output", "weights") : List.of("output"), source.outputNames());
        assertSnapshot(snapshot, reopened.state());
    }

    @Test void bidirectionalLstmReconnectsOnlyTheReverseCellWithoutMergingDirectionWeights(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2, 1));
        var model = Recurrent.bidirectionalLstm("stack", input, 1, RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT,
                PrecisionPolicy.FLOAT32, InitializationOptions.defaults(23));
        var snapshot = model.initialState();
        var original = temp.resolve("recurrent.synmodel");
        var edited = temp.resolve("reconnected-recurrent.synmodel");
        Artifacts.save(original, ModelPreparation.inference(model, snapshot));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(original, false);
        var before = authored(Artifacts.load(original));

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(original, opened, () -> {});
            try {
                assertTrue(button(canvas(editor), "stack · sequence").isVisible());
                assertTrue(button(canvas(editor), "stack/finalCellReverse · finalCellReverse").isVisible());
                dragWire(canvas(editor), "Input · Output 4", "stack · initialCellReverse", 0);
                assertTrue(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = Artifacts.load(edited);
        var source = authored(reopened);
        var use = namedUse(source, "stack").children().getFirst();
        var operands = new AuthoredPorts(source.graph()).inputs(use);
        assertEquals(6, operands.size());
        for (int i = 0; i < operands.size(); i++)
            assertEquals(source.graph().inputs().get(source.inputs().get(i == 5 ? 3 : i).graphInputIndex()), operands.get(i));
        assertEquals(before.stateSlots(), source.stateSlots());
        assertSnapshot(snapshot, reopened.state());
    }

    @Test void decoderReconnectsOnlyItsNamedMemoryWithoutReplacingProjectionsOrRng(@TempDir Path temp) throws Exception {
        var query = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4));
        var memory = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 6));
        var model = Model.builder().inputExact(query).precision(PrecisionPolicy.FLOAT32)
                .input("key", memory).input("replacement", memory)
                .input("qMask", new TensorDescriptor(DataType.BOOL, Shape.of(1, 2)))
                .input("kMask", new TensorDescriptor(DataType.BOOL, Shape.of(1, 3)))
                .seed(12).named("decoder").transformerDecoder(2, 8, "key", options -> options.paddingMask(true).dropout(.2),
                        "qMask", "kMask").build();
        var rng = model.schema().entries().stream().filter(entry -> entry.name().endsWith("/selfAttentionResidualRng"))
                .findFirst().orElseThrow();
        var cursor = HostValue.longs(rng.descriptor().shape(), model.initializations().get(rng.name()).seed(), 7);
        var snapshot = model.initialState(Map.of(rng.name(), cursor.toByteArray()));
        var input = temp.resolve("decoder.synmodel");
        var edited = temp.resolve("reconnected-decoder.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, snapshot));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                dragWire(canvas(editor), "Input · Output 3", "decoder · memory", 0);
                assertTrue(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = Artifacts.load(edited);
        var source = authored(reopened);
        var operands = new AuthoredPorts(source.graph()).inputs(namedUse(source, "decoder"));
        var resolved = source.inputs().stream().map(port -> source.graph().inputs().get(port.graphInputIndex())).toList();
        assertEquals(List.of(resolved.get(0), resolved.get(2), resolved.get(3), resolved.get(4)), operands);
        assertSnapshot(snapshot, reopened.state());
    }

    @Test void learnedPositionCapacityIsReadOnlyInsideAScan(@TempDir Path temp) throws Exception {
        var slice = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 4));
        var step = Model.builder().inputExact(slice).named("pos").learnedPositions(8).build();
        var model = ControlFlow.scan("sweep", step, 0, List.of(slice.withShape(Shape.of(2, 1, 3, 4))), 0, false);
        var input = temp.resolve("positions-scan.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, model.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                control(editor.view(), JComboBox.class, "Authored region").setSelectedIndex(1);
                button(canvas(editor), "sweep/step/pos").doClick(0);
                var capacity = control(editor.parameters, JTextField.class, "Position capacity");
                assertEquals("8", capacity.getText());
                assertFalse(capacity.isEditable());
                assertFalse(components(editor.parameters).filter(JButton.class::isInstance).map(JButton.class::cast)
                        .anyMatch(button -> button.getText().equals("Apply position capacity")));
            } finally { editor.close(); }
        });
    }

    @Test void exportsUnsavedEditOverExternalSourceWithoutChangingHistoryOrPrivateSettings(@TempDir Path temp) throws Exception {
        var path = temp.resolve("external-linear.onnx");
        for (String file : List.of("external-linear.onnx", "linear.bin")) {
            try (var stream = getClass().getResourceAsStream("/onnx/" + file)) {
                Files.copy(stream, temp.resolve(file));
            }
        }
        var loaded = ModelFixtures.load(path);
        var local = ModelFile.withInputBinding(loaded.artifact(), "private");
        var original = new ModelEditor.Loaded(new ModelFile(local, null, null), ModelRevision.open(local));
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, original, () -> {});
            try {
                var output = button(canvas(editor), "Output · Input 1");
                ((JMenuItem) output.getComponentPopupMenu().getComponent(0)).doClick(0);
                assertThrows(IOException.class, editor::exportSnapshot);
                button(editor.view(), "Undo").doClick(0);
                dragCatalogLayer(layoutCatalog(editor, "tanh"), ModelLayerCatalog.TANH, canvas(editor), "Output · Input 1");
                var current = assertDoesNotThrow(editor::exportSnapshot);
                assertEquals("private", ModelFile.inputBinding(current));
                var existing = assertDoesNotThrow(() -> Files.readAllBytes(path));
                assertThrows(IOException.class, () -> ModelEditor.exportOnnx(path, current, Onnx.ExportOptions.DEFAULT, false));
                assertArrayEquals(existing, assertDoesNotThrow(() -> Files.readAllBytes(path)));
                assertDoesNotThrow(() -> ModelEditor.exportOnnx(path, current, Onnx.ExportOptions.DEFAULT, true));
                assertTrue(editor.needsSave());
                assertNull(editor.path());
                assertEquals(path, editor.source());
                button(editor.view(), "Undo").doClick(0);
                assertSame(local, assertDoesNotThrow(editor::exportSnapshot));
                button(editor.view(), "Redo").doClick(0);
                assertSame(current, assertDoesNotThrow(editor::exportSnapshot));
            } finally { editor.close(); }
        });
        var result = Onnx.read(path);
        assertEquals(local.program().portNames(), result.program().portNames());
        assertEquals("visible", result.program().metadata().orElseThrow().properties().get("user"));
        assertTrue(result.program().metadata().orElseThrow().applicationProperties().isEmpty());
        for (var entry : local.state().schema().entries()) assertSlot(local.state(), result.state(), entry.name());
        try (var runtime = Runtimes.open();
             var before = Execution.on(runtime).load(local).compileInference();
             var after = Execution.on(runtime).load(result).compileInference()) {
            var input = List.of(HostValue.floats(Shape.of(1, 3), 5, 3, 2), HostValue.floats(Shape.scalar(), 7));
            float raw = before.run(input).getFirst().toFloatArray()[0];
            float actual = after.run(input).getFirst().toFloatArray()[0];
            assertNotEquals(raw, actual);
            assertEquals(Math.tanh(raw), actual, 1e-6);
        }
    }

    @Test void exportProjectionRequiresConsentAndLeavesTrainingAndRngIntact(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("noise").dropout(.2).linear(1).build();
        var input = temp.resolve("training.synmodel");
        var target = temp.resolve("inference.onnx");
        var trained = monitoredTraining(model);
        Artifacts.save(input, trained);
        var loaded = ModelFixtures.load(input);
        Files.writeString(target, "previous");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, loaded, () -> {});
            try {
                var snapshot = assertDoesNotThrow(editor::exportSnapshot);
                for (boolean domain : List.of(false, true)) {
                    assertThrows(IOException.class, () -> Onnx.write(target, snapshot, Onnx.WeightStorage.AUTO,
                            new Onnx.ExportOptions(domain, false)));
                    assertEquals("previous", assertDoesNotThrow(() -> Files.readString(target)));
                }
                var report = assertDoesNotThrow(() -> Onnx.write(target, snapshot, Onnx.WeightStorage.AUTO,
                        new Onnx.ExportOptions(false, true)));
                assertEquals(List.of("frozen optimizer training", "evaluation"), report.omittedPhases());
                assertSame(snapshot, assertDoesNotThrow(editor::exportSnapshot));
                assertSnapshot(trained.state(), snapshot.state());
                assertFalse(editor.needsSave());
                assertEquals(input, editor.path());
            } finally { editor.close(); }
        });
        assertTrue(Onnx.read(target).program().training().isEmpty());
    }

    @Test void sharedAffineRolesScalarEditsAndSecondOperandInsertionUseOneHistory(@TempDir Path temp) throws Exception {
        var path = temp.resolve("shared.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/shared-affine.onnx")) {
            Files.copy(stream, path);
        }
        var original = ModelFixtures.load(path);
        var target = temp.resolve("changed.synmodel");
        var first = namedUse(authored(original.artifact()), "first");
        var weight = first.stateUses().getFirst().slot();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, original, () -> {});
            try {
                var slots = control(editor.view(), JComboBox.class, "State slot");
                assertEquals(1, java.util.stream.IntStream.range(0, slots.getItemCount())
                        .filter(i -> slots.getItemAt(i).equals(weight)).count());
                slots.setSelectedItem(weight);
                var convert = button(editor.view(), "Convert to parameter");
                assertTrue(convert.getParent().isVisible());
                convert.doClick(0);
                assertFalse(convert.getParent().isVisible(), editor.status::getText);
                button(editor.view(), "Undo").doClick(0);
                assertTrue(convert.getParent().isVisible());
                button(editor.view(), "Redo").doClick(0);
                button(canvas(editor), "shift").doClick(0);
                var scalar = control(editor.parameters, JTextField.class, "Scalar right");
                scalar.setText("NaN");
                button(editor.parameters, "Apply right").doClick(0);
                scalar.setText("3.5");
                button(editor.parameters, "Apply right").doClick(0);
                assertEquals("3.5", control(editor.parameters, JTextField.class, "Scalar right").getText(), editor.status::getText);
                for (String layer : List.of("shift2", "merge")) {
                    button(canvas(editor), layer).doClick(0);
                    control(editor.parameters, JCheckBox.class, "Select for group").doClick(0);
                }
                control(editor.parameters, JTextField.class, "Group name").setText("tail");
                button(editor.parameters, "Create group").doClick(0);
                var tree = layoutCatalog(editor, "tanh");
                var inlet = "Concat · Input 2";
                dragCatalogLayer(tree, ModelLayerCatalog.TANH, canvas(editor), inlet);
                button(editor.view(), "Undo").doClick(0);
                dragCatalogLayer(tree, ModelLayerCatalog.TANH, canvas(editor), inlet);
                dragWire(canvas(editor), "second · output", "tanh-1 · Input 1", 0);
                button(editor.view(), "Undo").doClick(0);
                button(editor.view(), "Redo").doClick(0);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });
        var result = Artifacts.load(target);
        var source = authored(result);
        assertEquals(List.of(weight), source.trainableParameters());
        assertEquals(weight, namedUse(source, "second").stateUses().getFirst().slot());
        assertSlot(original.artifact().state(), result.state(), weight);
        assertEquals(3, ModelLayout.read(result.program().metadata().orElseThrow().applicationProperties()).groups().get("tail").size());
        try (var runtime = Runtimes.open();
             var inference = Execution.on(runtime).load(result).compileInference()) {
            var data = HostValue.floats(Shape.of(1, 1), 1);
            assertArrayEquals(new float[]{6.5f, (float) Math.tanh(3)}, inference.run(List.of(data)).getFirst().toFloatArray(), 1e-6f);
        }
    }

    @ParameterizedTest
    @EnumSource(value = ModelLayerCatalog.class, names = {"IDENTITY", "RELU", "SIGMOID", "TANH", "SOFTPLUS", "EXP", "LOG"})
    void insertsUnaryCatalogBlocksIntoANativeDraft(ModelLayerCatalog block, @TempDir Path temp) throws Exception {
        var path = temp.resolve("unary.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(new TensorDescriptor(DataType.FLOAT32, Shape.of(1)), () -> {});
            try {
                var tree = layoutCatalog(editor, block.toString());
                dragCatalogLayer(tree, block, canvas(editor), "Output · Input 1");
                assertDoesNotThrow(() -> editor.save(path));
            } finally { editor.close(); }
        });
        assertTrue(ModelFixtures.load(path).definition().children().stream()
                .anyMatch(child -> child.layer().name().equals(block.name().toLowerCase(java.util.Locale.ROOT) + "-1")));
    }

    @ParameterizedTest
    @ValueSource(strings = {"relu", "softplus"})
    void dropoutReplacementKeepsSelectionPositionAndGroupWhenGraphResultsMove(String tail, @TempDir Path temp) throws Exception {
        var input = temp.resolve("inactive.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/inactive-dropout.onnx")) {
            Files.copy(stream, input);
        }
        var original = Onnx.read(input);
        var builder = Model.builder().inputExact(authored(original).structure().layer().outputs().getFirst()).named(tail);
        var next = (tail.equals("relu") ? builder.relu() : builder.softplus()).build();
        var model = ModelRevision.open(original).withBlockAtPublication(0, tail, next, 0, List.of()).build(true).artifact();
        var old = "use/" + namedUse(authored(model), "gate").useId().orElseThrow();
        var other = "use/" + namedUse(authored(model), tail).useId().orElseThrow();
        var position = new Point(85, 110);
        var placement = new ModelLayout(Direction.DOWN, Map.of(old, position), Map.of("stage", java.util.Set.of(old, other)));
        var path = temp.resolve("grouped.synmodel");
        Artifacts.save(path, ModelProperties.update(model, placement::write));
        var loaded = ModelFixtures.load(path);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, loaded, () -> {});
            try {
                button(canvas(editor), "gate").doClick(0);
                button(editor.parameters, "Replace with training Dropout").doClick(0);
                assertTrue(control(editor.parameters, JTextField.class, "Probability").isEditable(), editor.status::getText);
                button(editor.view(), "Undo").doClick(0);
                button(editor.view(), "Redo").doClick(0);
                assertEquals("gate", control(editor.parameters, JTextField.class, "Use name").getText());
                assertTrue(button(canvas(editor), "gate").getToolTipText().startsWith("Group stage ·"));
                assertDoesNotThrow(() -> editor.save(path));
            } finally { editor.close(); }
        });
        var edited = Artifacts.load(path);
        var current = "use/" + namedUse(authored(edited), "gate").useId().orElseThrow();
        assertNotEquals(old, current);
        var layout = ModelLayout.read(edited.program().metadata().orElseThrow().applicationProperties());
        assertEquals(Map.of(current, position), layout.positions());
        assertEquals(java.util.Set.of(current, other), layout.groups().get("stage"));
    }

    @Test void importedInactiveDropoutProbabilityIsReadOnly(@TempDir Path temp) throws Exception {
        var input = temp.resolve("inactive.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/inactive-dropout.onnx")) {
            Files.copy(stream, input);
        }
        var loaded = ModelFixtures.load(input);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, loaded, () -> {});
            try {
                boolean dirty = editor.needsSave();
                button(canvas(editor), "gate").doClick(0);
                var field = control(editor.parameters, JTextField.class, "Probability");
                assertEquals("0.5", field.getText());
                assertFalse(field.isEditable());
                assertEquals(dirty, editor.needsSave());
                control(editor.parameters, JTextField.class, "Training probability").setText("0.25");
                control(editor.parameters, JTextField.class, "Dropout seed").setText("42");
                button(editor.parameters, "Replace with training Dropout").doClick(0);
                assertTrue(control(editor.parameters, JTextField.class, "Probability").isEditable(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(temp.resolve("active.synmodel")));
                button(editor.view(), "Undo").doClick(0);
                assertFalse(control(editor.parameters, JTextField.class, "Probability").isEditable());
                assertDoesNotThrow(() -> editor.save(temp.resolve("inactive.synmodel")));
                button(editor.view(), "Redo").doClick(0);
                assertDoesNotThrow(() -> editor.save(temp.resolve("restored.synmodel")));
            } finally { editor.close(); }
        });
        var active = Artifacts.load(temp.resolve("active.synmodel"));
        var inactive = Artifacts.load(temp.resolve("inactive.synmodel"));
        var restored = Artifacts.load(temp.resolve("restored.synmodel"));
        assertTrue(authored(inactive).modeInputIndex().isEmpty());
        assertSnapshot(loaded.artifact().state(), inactive.state());
        assertTrue(authored(restored).modeInputIndex().isPresent());
        assertEquals("0.25", use(ModelRevision.open(restored).definition(), "gate").orElseThrow().attributes().get("probability"));
        assertTrue(restored.state().schema().entries().stream().anyMatch(entry -> entry.name().endsWith("/rng")));
        assertSnapshot(active.state(), restored.state());
    }

    @Test void authoredDropoutProbabilitySurvivesReopeningWithinAScan(@TempDir Path temp) throws Exception {
        var slice = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var step = Model.builder().inputExact(slice).named("drop").dropout(.25).build();
        var model = ControlFlow.scan("sweep", step, 0, List.of(slice.withShape(Shape.of(3, 2))), 0, false);
        var name = "sweep/step/drop";
        var snapshot = model.initialState(Map.of(name + "/rng", HostValue.longs(Shape.of(2), 42, 7).toByteArray()));
        var input = temp.resolve("dropout-scan.synmodel");
        var edited = temp.resolve("dropout-scan-edited.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, snapshot));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        var before = namedUse(authored(opened.artifact()), name);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                control(editor.view(), JComboBox.class, "Authored region").setSelectedIndex(1);
                button(canvas(editor), name).doClick(0);
                var probability = control(editor.parameters, JTextField.class, "Probability");
                assertEquals("0.25", probability.getText());
                probability.setText("0.625");
                button(editor.parameters, "Apply probability").doClick(0);
                assertTrue(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(edited, false);
        var after = namedUse(authored(reopened.artifact()), name);
        assertEquals(before.useId(), after.useId());
        assertFalse(after.attributes().containsKey("probability"));
        assertSnapshot(snapshot, reopened.artifact().state());
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(edited, reopened, () -> {});
            try {
                control(editor.view(), JComboBox.class, "Authored region").setSelectedIndex(1);
                button(canvas(editor), name).doClick(0);
                assertEquals("0.625", control(editor.parameters, JTextField.class, "Probability").getText());
            } finally { editor.close(); }
        });
    }

    @Test void authoredReductionOptionsEditInPlaceAndSurviveReopening(@TempDir Path temp) throws Exception {
        var model = Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 4)))
                .named("total").sum(new int[]{-1, 1}, false).build();
        var input = temp.resolve("reduction.synmodel");
        var edited = temp.resolve("reduction-edited.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, model.initialState()));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        var id = namedUse(authored(opened.artifact()), "total").useId().orElseThrow();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                button(canvas(editor), "total").doClick(0);
                var axes = control(editor.parameters, JTextField.class, "Axes");
                var keep = control(editor.parameters, JCheckBox.class, "Keep dimensions");
                assertEquals("[-1, 1]", axes.getText());
                assertFalse(keep.isSelected());
                axes.setText("[]");
                button(editor.parameters, "Apply reduction").doClick(0);
                axes = control(editor.parameters, JTextField.class, "Axes");
                assertEquals("[]", axes.getText());
                axes.setText("[2, -3]");
                control(editor.parameters, JCheckBox.class, "Keep dimensions").doClick(0);
                button(editor.parameters, "Apply reduction").doClick(0);
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(edited, false);
        var total = namedUse(authored(reopened.artifact()), "total");
        assertEquals(id, total.useId().orElseThrow());
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3, 1))), total.layer().outputs());
        assertEquals("[2, -3]", total.attributes().get("axes"));
        assertEquals("true", total.attributes().get("keepDimensions"));
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(edited, reopened, () -> {});
            try {
                button(canvas(editor), "total").doClick(0);
                assertEquals(id.toString(), control(editor.parameters, JTextField.class, "Use ID").getText());
                assertEquals("[2, -3]", control(editor.parameters, JTextField.class, "Axes").getText());
                assertTrue(control(editor.parameters, JCheckBox.class, "Keep dimensions").isSelected());
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
    }

    @Test void authoredPoolingStridesApplyTogetherAndSurviveReopening(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2, 11, 23, 38).named("pool")
                .maxPool3d(new MaxPool3dAttrs(2, 3, 4, 1, 2, 3, 0, 0, 0, 1, 1, 1, false)).build();
        var input = temp.resolve("pooling.synmodel");
        var edited = temp.resolve("pooling-edited.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, model.initialState()));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        var id = namedUse(authored(opened.artifact()), "pool").useId().orElseThrow();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                button(canvas(editor), "pool").doClick(0);
                var depth = control(editor.parameters, JTextField.class, "Stride depth");
                var height = control(editor.parameters, JTextField.class, "Stride height");
                var width = control(editor.parameters, JTextField.class, "Stride width");
                assertEquals("1", depth.getText());
                assertEquals("2", height.getText());
                assertEquals("3", width.getText());

                depth.setText("3");
                height.setText("4");
                width.setText("not a number");
                button(editor.parameters, "Apply strides").doClick(0);
                assertTrue(editor.status.getText().contains("pool.strideWidth"), editor.status::getText);
                assertFalse(editor.needsSave());

                width.setText("5");
                button(editor.parameters, "Apply strides").doClick(0);
                assertTrue(editor.needsSave());

                control(editor.parameters, JTextField.class, "Stride depth").setText("1");
                control(editor.parameters, JTextField.class, "Stride width").setText("0");
                button(editor.parameters, "Apply strides").doClick(0);
                assertTrue(editor.status.getText().contains("strideWidth must be positive"), editor.status::getText);
                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave(), "all valid stride changes belong to one revision");
                button(editor.view(), "Redo").doClick(0);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(edited, false);
        var pool = namedUse(authored(reopened.artifact()), "pool");
        assertEquals(id, pool.useId().orElseThrow());
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2, 4, 6, 7))), pool.layer().outputs());
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(edited, reopened, () -> {});
            try {
                button(canvas(editor), "pool").doClick(0);
                assertEquals(id.toString(), control(editor.parameters, JTextField.class, "Use ID").getText());
                assertEquals("3", control(editor.parameters, JTextField.class, "Stride depth").getText());
                assertEquals("4", control(editor.parameters, JTextField.class, "Stride height").getText());
                assertEquals("5", control(editor.parameters, JTextField.class, "Stride width").getText());
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void authoredConvolutionStridesReviseTheSavedGraphWithoutChangingParameters(boolean transposed, @TempDir Path temp)
            throws Exception {
        var builder = Model.builder().input(DataType.FLOAT32, transposed ? new long[]{1, 4, 3, 7, 5, 13}
                : new long[]{1, 4, 7, 13}).seed(11).named("conv");
        if (transposed) {
            var unit = new TransposedConvolution.Axis(1, 1, 0, 0, 0, -1, 1);
            builder.convTranspose(6, new TransposedConvolution(List.of(unit,
                    new TransposedConvolution.Axis(2, 1, 0, 0, 0, -1, 3), unit,
                    new TransposedConvolution.Axis(1, 1, 0, 0, 0, -1, 2)), PoolPadding.EXPLICIT, 2, true))
                    .biases("conv", Initializers.ones());
        } else {
            builder.conv2d(6, 3, 2, new Conv2dAttrs(1, 2, 0, 0, 1, 1, 2), false);
        }
        var model = builder.build();
        var input = temp.resolve("convolution.synmodel");
        var edited = temp.resolve("convolution-edited.synmodel");
        Artifacts.save(input, ModelPreparation.inference(model, model.initialState()));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(input, false);
        var original = namedUse(authored(opened.artifact()), "conv");
        var heightLabel = transposed ? "Stride axis 0" : "Stride height";
        var widthLabel = transposed ? "Stride axis 1" : "Stride width";
        var expected = new TensorDescriptor(DataType.FLOAT32,
                transposed ? Shape.of(1, 6, 3, 21, 5, 14) : Shape.of(1, 6, 3, 4));
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, opened, () -> {});
            try {
                button(canvas(editor), "conv").doClick(0);
                var height = control(editor.parameters, JTextField.class, heightLabel);
                var width = control(editor.parameters, JTextField.class, widthLabel);
                assertEquals("1", height.getText());
                assertEquals("2", width.getText());

                if (!transposed) height.setText("2");
                width.setText("3");
                button(editor.parameters, "Apply strides").doClick(0);
                assertTrue(editor.needsSave(), editor.status::getText);
                assertTrue(labels(editor.connections).contains("Output 1 · FLOAT32 " + expected.shape()));
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = (ModelEditor.Loaded) ModelEditor.readSource(edited, false);
        var saved = authored(reopened.artifact());
        var conv = namedUse(saved, "conv");
        assertEquals(original.useId(), conv.useId());
        assertEquals(original.stateUses(), conv.stateUses());
        if (transposed) {
            var strides = java.util.stream.IntStream.range(0, 4)
                    .mapToObj(axis -> conv.attributes().get("axis." + axis + ".stride")).toList();
            assertEquals(List.of("1", "3", "1", "1"), strides);
        }
        assertEquals(expected, saved.graph().value(conv.anchor().orElseThrow().result()).descriptor());
        assertSnapshot(opened.artifact().state(), reopened.artifact().state());
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(edited, reopened, () -> {});
            try {
                button(canvas(editor), "conv").doClick(0);
                assertEquals(transposed ? "1" : "2", control(editor.parameters, JTextField.class, heightLabel).getText());
                assertEquals("3", control(editor.parameters, JTextField.class, widthLabel).getText());
                assertTrue(labels(editor.connections).contains("Output 1 · FLOAT32 " + expected.shape()));
            } finally { editor.close(); }
        });
    }

    @Test void shippedGustyShowsAndRetainsItsRealPublicationSourceAfterRename(@TempDir Path temp) throws Exception {
        var path = Path.of("examples/gusty/forecast.synmodel");
        var opened = ModelFixtures.load(path);
        var source = opened.revision().authoredSource().orElseThrow();
        var edited = temp.resolve("renamed-forecast.synmodel");
        String renamed = "forecast-expm1";

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                var canvas = canvas(editor);
                var tail = displayedUse(canvas, opened, source.structure(), "transform/28");
                button(canvas, "Output").doClick(0);
                assertTrue(labels(editor.connections).contains("← " + tail.name()), labels(editor.connections)::toString);
                button(canvas, tail.name()).doClick(0);
                control(editor.parameters, JTextField.class, "Use name").setText(renamed);
                button(editor.parameters, "Rename use").doClick(0);
                assertTrue(editor.needsSave(), editor.status::getText);
                button(canvas(editor), "Output").doClick(0);
                assertTrue(labels(editor.connections).contains("← " + renamed), labels(editor.connections)::toString);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var reopened = ModelFixtures.load(edited);
        assertEquals(source.computation(), reopened.revision().authoredSource().orElseThrow().computation());
        assertEquals(use(source.structure(), "transform/28").orElseThrow().useId(),
                use(reopened.definition(), renamed).orElseThrow().useId());
        assertSnapshot(opened.artifact().state(), reopened.artifact().state());
    }

    @Test void reconnectsAPromotedPrimitiveInletFromTheCanvas(@TempDir Path temp) throws Exception {
        var source = temp.resolve("promoted-concat.synmodel");
        var target = temp.resolve("rewired-concat.synmodel");
        Artifacts.save(source, promotedConcat(false));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(source, false);

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, opened, () -> {});
            try {
                dragWire(canvas(editor), "Input · Output 1", "concat · Input 2", 0);
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });
        try (var runtime = Runtimes.open();
             var inference = Execution.on(runtime).load(Artifacts.load(target)).compileInference()) {
            var left = HostValue.floats(Shape.of(1, 2), 1, 2);
            var right = HostValue.floats(Shape.of(1, 2), 3, 4);
            var prediction = inference.run(List.of(left, right)).getFirst();
            assertArrayEquals(new float[]{1, 2, 1, 2}, prediction.toFloatArray(), 0);
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void reconnectsWiredOutputFromTheCanvasWithoutRenamingTheSlot(boolean multiple, @TempDir Path temp) throws Exception {
        var source = temp.resolve("promoted-concat.synmodel");
        var target = temp.resolve("rewired-output.synmodel");
        var original = promotedConcat(multiple);
        Artifacts.save(source, original);
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(source, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, opened, () -> {});
            try {
                if (multiple) {
                    dragWire(canvas(editor), "Input · Output 2", "Output · Input 2", 0);
                    assertFalse(editor.needsSave(), "the displayed passthrough is already connected");
                }
                var output = button(canvas(editor), "Output · Input 1");
                ((JMenuItem) output.getComponentPopupMenu().getComponent(0)).doClick(0);
                assertEquals("Disconnected", button(canvas(editor), "Output · Input 1").getAccessibleContext().getAccessibleDescription());
                assertThrows(IOException.class, () -> editor.save(target));
                assertFalse(Files.exists(target));
                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave());
                button(editor.view(), "Redo").doClick(0);
                assertThrows(IOException.class, () -> editor.save(target));
                dragWire(canvas(editor), "concat · Output 1", "Output · Input 1", 0);
                assertFalse(editor.needsSave(), editor.status::getText);
                String producer = multiple ? "Input · Output 1" : "Input · Output 2";
                dragWire(canvas(editor), producer, "Output · Input 1", 0);
                assertTrue(editor.needsSave(), editor.status::getText);
                dragWire(canvas(editor), producer, "Output · Input 1", 0);
                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave(), "dropping the current producer again must not create another history entry");
                button(editor.view(), "Redo").doClick(0);
                dragWire(canvas(editor), "concat · Output 1", "Output · Input 1", 0);
                button(editor.view(), "Undo").doClick(0);
                if (multiple) dragWire(canvas(editor), "concat · Output 1", "Output · Input 2", 0);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var saved = Artifacts.load(target);
        assertEquals(original.program().outputNames(), saved.program().outputNames());
        assertEquals(Shape.of(1, 2), authored(saved).structure().layer().outputs().getFirst().shape());
        try (var runtime = Runtimes.open();
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var left = HostValue.floats(Shape.of(1, 2), 1, 2);
            var right = HostValue.floats(Shape.of(1, 2), 3, 4);
            var predictions = inference.run(List.of(left, right));
            assertArrayEquals((multiple ? left : right).toFloatArray(), predictions.getFirst().toFloatArray());
            if (multiple) assertArrayEquals(new float[]{1, 2, 1, 2}, predictions.getLast().toFloatArray());
        }
    }

    @Test void freshDraftPublishesLinearThenReluAndReopensWithTheSamePrediction(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
        var linearFile = temp.resolve("linear.synmodel");
        var activatedFile = temp.resolve("activated.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(input, () -> {});
            try {
                assertTrue(editor.needsSave());
                assertNull(editor.path());
                var tree = layoutCatalog(editor, "linear");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.LINEAR));
                button(editor.view(), "Add block").doClick(0);
                assertTrue(button(editor.view(), "Undo").isEnabled(), editor.status::getText);
                button(editor.view(), "Undo").doClick(0);
                assertTrue(editor.needsSave(), "undoing to the fresh passthrough must not mark it saved");
                button(editor.view(), "Redo").doClick(0);
                assertDoesNotThrow(() -> editor.save(linearFile));
                assertFalse(editor.needsSave());
                var version = assertDoesNotThrow(() -> Artifacts.versionToken(linearFile));
                button(editor.view(), "Undo").doClick(0);
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(linearFile));
                assertNotEquals(version, assertDoesNotThrow(() -> Artifacts.versionToken(linearFile)));
                button(editor.view(), "Redo").doClick(0);
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(linearFile));
                assertFalse(editor.needsSave());

                tree = layoutCatalog(editor, "relu");
                dragCatalogLayer(tree, ModelLayerCatalog.RELU, canvas(editor), "Output · Input 1");
                assertTrue(editor.needsSave(), editor.status::getText);
                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave());
                button(editor.view(), "Redo").doClick(0);
                assertDoesNotThrow(() -> editor.save(activatedFile));
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });

        var linear = Artifacts.load(linearFile);
        var reopened = ModelFixtures.load(activatedFile);
        assertEquals(List.of("input_0"), reopened.artifact().program().inputNames());
        assertEquals(List.of(new ValueType.Tensor(input)), reopened.artifact().program().inputTypes());
        assertFalse(linear.state().schema().entries().isEmpty());
        assertSnapshot(linear.state(), reopened.artifact().state());
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(activatedFile, reopened, () -> {});
            try {
                button(canvas(editor), "Output").doClick(0);
                assertTrue(labels(editor.connections).contains("← relu-1"));
            } finally { editor.close(); }
        });

        var data = HostValue.floats(input.shape(), 2, -3, -2, 3);
        try (var runtime = Runtimes.open();
             var before = Execution.on(runtime).load(linear).compileInference();
             var after = Execution.on(runtime).load(reopened.artifact()).compileInference()) {
            var raw = before.run(List.of(data)).getFirst().toFloatArray();
            assertTrue(raw[0] < 0 || raw[1] < 0 || raw[2] < 0 || raw[3] < 0, "test input must exercise the activation");
            for (int i = 0; i < raw.length; i++) raw[i] = Math.max(0, raw[i]);
            assertArrayEquals(raw, after.run(List.of(data)).getFirst().toFloatArray(), 1e-6f);
        }
    }

    @Test void freshReplacementCanOverwriteTheRunOrAnotherExistingDocument(@TempDir Path temp)
            throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var model = Model.builder().inputExact(input).input("context", input).named("original").linear(1).build();
        var trained = ModelPreparation.training(model, model.initialState(), new ModelPreparation.Objective(0,
                model.outputDescriptor(), (prediction, expected) -> prediction.sub(expected).abs().mean(), Map.of()),
                Optional.empty(), new Sgd(.05), false, Optional.empty());
        var original = temp.resolve("run.synmodel");
        RunFiles.save(original, new RunCheckpoint(trained, RunOptions.epochs(1),
                new BatchSourceState("train", "data", 0, 0, new byte[0]),
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0)));
        var alias = Files.createLink(temp.resolve("alias.synmodel"), original);
        var conflict = temp.resolve("existing.synmodel");
        var replacementFile = temp.resolve("replacement.synmodel");
        var opened = ModelFixtures.load(original);
        var version = Artifacts.versionToken(original);
        Artifacts.save(conflict, trained);
        var conflictVersion = Artifacts.versionToken(conflict);

        SwingUtilities.invokeAndWait(() -> {
            var originalEditor = new ModelEditor(original, opened, () -> {});
            try {
                var across = control(originalEditor.view(), JToggleButton.class, "Arrange →");
                var down = control(originalEditor.view(), JToggleButton.class, "Arrange ↓");
                (across.isSelected() ? down : across).doClick(0);
                assertTrue(originalEditor.needsSave());
                var replacement = replacementEditor(originalEditor);
                try {
                    assertTrue(replacement.needsSave());
                    assertNull(replacement.path());
                    assertDoesNotThrow(() -> replacement.save(original));
                    assertDoesNotThrow(() -> replacement.save(alias));
                    assertDoesNotThrow(() -> replacement.save(conflict));
                    assertDoesNotThrow(() -> replacement.save(replacementFile));
                    assertFalse(replacement.needsSave());
                    assertTrue(originalEditor.needsSave(), "the original editor keeps its unsaved layout");
                } finally { replacement.close(); }
            } finally { originalEditor.close(); }
        });

        var replacement = Artifacts.load(replacementFile);
        assertEquals(opened.artifact().program().inputNames(), replacement.program().inputNames());
        assertEquals(opened.artifact().program().inputTypes(), replacement.program().inputTypes());
        assertTrue(replacement.state().schema().entries().isEmpty());
        assertTrue(replacement.program().training().isEmpty());
        assertTrue(replacement.runSection().isEmpty());
        assertNotEquals(version, Artifacts.versionToken(original));
        assertNotEquals(conflictVersion, Artifacts.versionToken(conflict));
        for (var file : List.of(original, alias, conflict))
            assertEquals(replacement.program(), Artifacts.load(file).program());
        try (var runtime = Runtimes.open(); var predictor = Execution.on(runtime).load(replacement).compileInference()) {
            var result = predictor.run(List.of(HostValue.floats(input.shape(), 1, 2), HostValue.floats(input.shape(), 3, 4)));
            assertArrayEquals(new float[]{1, 2}, result.getFirst().toFloatArray());
            assertArrayEquals(new float[]{3, 4}, result.getLast().toFloatArray());
        }
    }

    @Test void nativePortControlsBranchAndDragOnOnlyTheChosenInlet(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var target = temp.resolve("branched.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(input, () -> {});
            try {
                button(canvas(editor), "Input").doClick(0);
                control(editor.parameters, JTextField.class, "New input name").setText("residual");
                control(editor.parameters, JTextField.class, "New input shape").setText("2");
                button(editor.parameters, "Add model input").doClick(0);

                button(canvas(editor), "Input").doClick(0);
                var publishFrom = control(editor.parameters, JComboBox.class, "Publish from");
                publishFrom.setSelectedIndex(1);
                control(editor.parameters, JTextField.class, "New output name").setText("residual_copy");
                button(editor.parameters, "Publish as output").doClick(0);

                var catalog = layoutCatalog(editor, "linear");
                dragCatalogLayer(catalog, ModelLayerCatalog.LINEAR, canvas(editor), "Output · Input 1");
                assertTrue(button(editor.view(), "Undo").isEnabled(), editor.status::getText);
                catalog = layoutCatalog(editor, "relu");
                dragCatalogLayer(catalog, ModelLayerCatalog.RELU, canvas(editor), "linear-1 · Input 1");
                button(canvas(editor), "linear-1").doClick(0);
                assertTrue(labels(editor.connections).contains("← relu-1"), editor.status::getText);
                button(canvas(editor), "Output").doClick(0);
                assertTrue(labels(editor.connections).containsAll(List.of("← linear-1", "← residual")));
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var program = Artifacts.load(target).program();
        assertEquals(List.of("input_0", "residual"), program.inputNames());
        assertEquals(List.of("output_0", "residual_copy"), program.outputNames());
    }

    @Test void nativeArithmeticAndClipUseIndependentTypedOperands(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var target = temp.resolve("add-and-clip.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(input, () -> {});
            try {
                var tree = layoutCatalog(editor, "add");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.ADD));
                button(editor.view(), "Add block").doClick(0);
                assertTrue(button(editor.view(), "Undo").isEnabled(), editor.status::getText);

                tree = layoutCatalog(editor, "clip");
                dragCatalogLayer(tree, ModelLayerCatalog.CLIP, canvas(editor), "Output · Input 1");
                button(canvas(editor), "Output").doClick(0);
                assertTrue(labels(editor.connections).contains("← clip-1"), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var artifact = Artifacts.load(target);
        assertEquals(List.of(new ValueType.Tensor(input), new ValueType.Tensor(input)), artifact.program().inputTypes());
        try (var runtime = Runtimes.open(); var predictor = Execution.on(runtime).load(artifact).compileInference()) {
            var values = HostValue.floats(input.shape(), -2, 5);
            var side = HostValue.floats(input.shape(), 1, -4.5f);
            assertArrayEquals(new float[]{0, .5f}, predictor.run(List.of(values, side)).getFirst().toFloatArray());
        }
    }

    @Test void nativeIfUsesAnIndependentBooleanAndAlternativeBranch(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var flag = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        var target = temp.resolve("conditional.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(input, () -> {});
            try {
                var tree = layoutCatalog(editor, "if");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.IF));
                button(editor.view(), "Add block").doClick(0);
                assertTrue(button(editor.view(), "Undo").isEnabled(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var artifact = Artifacts.load(target);
        assertEquals(List.of(new ValueType.Tensor(input), new ValueType.Tensor(flag), new ValueType.Tensor(input)),
                artifact.program().inputTypes());
        try (var runtime = Runtimes.open(); var predictor = Execution.on(runtime).load(artifact).compileInference()) {
            var yes = HostValue.floats(input.shape(), -2, 5);
            var no = HostValue.floats(input.shape(), 1, -4.5f);
            assertArrayEquals(yes.toFloatArray(), predictor.run(List.of(yes, HostValue.copyOf(flag, new byte[]{1}), no))
                    .getFirst().toFloatArray());
            assertArrayEquals(no.toFloatArray(), predictor.run(List.of(yes, HostValue.copyOf(flag, new byte[]{0}), no))
                    .getFirst().toFloatArray());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void nativeGatherExposesItsTypedAuxiliaryInputInTheSignature(boolean reopenAliased, @TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(3));
        var source = temp.resolve("aliased-gather-input.synmodel");
        var target = temp.resolve("gather.synmodel");
        String inputName = reopenAliased ? "samples" : "input_0";
        if (reopenAliased) {
            var original = nativePassthrough(List.of(input), List.of("gather-1-indices"));
            Artifacts.save(source, new ModelArtifact(original.program().withPortNames(List.of(inputName),
                    original.program().outputNames()), original.state()));
        }
        var loaded = reopenAliased ? ModelFixtures.load(source) : null;
        SwingUtilities.invokeAndWait(() -> {
            var editor = reopenAliased ? new ModelEditor(source, loaded, () -> {}) : ModelEditor.newDraft(input, () -> {});
            try {
                var tree = layoutCatalog(editor, "gather");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.GATHER));
                button(editor.view(), "Add block").doClick(0);
                assertTrue(button(editor.view(), "Undo").isEnabled(), editor.status::getText);
                button(canvas(editor), "gather-1").doClick(0);
                assertTrue(labels(editor.connections).containsAll(List.of("← " + inputName, "← gather-1-indices")));
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var artifact = Artifacts.load(target);
        var indices = HostValue.longs(Shape.of(1), 2);
        assertEquals(List.of(inputName, "gather-1-indices"), artifact.program().inputNames());
        assertEquals(List.of(new ValueType.Tensor(input), new ValueType.Tensor(indices.descriptor())),
                artifact.program().inputTypes());
        try (var runtime = Runtimes.open(); var predictor = Execution.on(runtime).load(artifact).compileInference()) {
            var result = predictor.run(List.of(HostValue.floats(input.shape(), -3, 5, 2), indices));
            assertArrayEquals(new float[]{2}, result.getFirst().toFloatArray());
        }
    }

    @Test void nativeTopKPublishesEitherTypedResultAsAnIndependentOutput(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(3));
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var target = temp.resolve("top-k.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(scalar, () -> {});
            try {
                button(canvas(editor), "Input").doClick(0);
                control(editor.parameters, JTextField.class, "New input name").setText("scores");
                control(editor.parameters, JTextField.class, "New input shape").setText("3");
                button(editor.parameters, "Add model input").doClick(0);
                button(canvas(editor), "Input").doClick(0);
                control(editor.parameters, JComboBox.class, "Publish from").setSelectedIndex(1);
                control(editor.parameters, JTextField.class, "New output name").setText("top");
                button(editor.parameters, "Publish as output").doClick(0);
                var tree = layoutCatalog(editor, "top k");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.TOP_K));
                var results = control(editor.view(), JComboBox.class, "Catalog layer result");
                choose(results, "indices");
                button(editor.view(), "Add block").doClick(0);
                assertTrue(button(editor.view(), "Undo").isEnabled(), editor.status::getText);

                button(canvas(editor), "top-k-1/output/0").doClick(0);
                control(editor.parameters, JTextField.class, "New output name").setText("values");
                button(editor.parameters, "Publish as output").doClick(0);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var artifact = Artifacts.load(target);
        assertEquals(List.of("output_0", "top", "values"), artifact.program().outputNames());
        try (var runtime = Runtimes.open(); var predictor = Execution.on(runtime).load(artifact).compileInference()) {
            var result = predictor.run(List.of(HostValue.floats(scalar.shape(), -7), HostValue.floats(input.shape(), -3, 5, 2)));
            assertArrayEquals(new float[]{-7}, result.getFirst().toFloatArray());
            assertArrayEquals(new long[]{1}, result.get(1).toLongArray());
            assertArrayEquals(new float[]{5}, result.getLast().toFloatArray());
        }
    }

    @Test void nativeTopKChoosesIndicesAtAnInletWhenNoPublicationAcceptsTopK(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.INT64, Shape.of(1));
        var target = temp.resolve("sum-of-top-k-index.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(input, () -> {});
            try {
                var tree = layoutCatalog(editor, "sum");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.SUM));
                button(editor.view(), "Add block").doClick(0);

                tree = layoutCatalog(editor, "top k");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.TOP_K));
                assertFalse(button(editor.view(), "Add block").isEnabled(), "the Sum publication is scalar");
                dragCatalogLayer(tree, ModelLayerCatalog.TOP_K, canvas(editor), "sum-1 · Input 1");
                assertTrue(editor.status.getText().contains("choose a layer result"), editor.status::getText);
                button(canvas(editor), "sum-1").doClick(0);
                assertTrue(labels(editor.connections).contains("← input_0"));

                var results = control(editor.view(), JComboBox.class, "Catalog layer result");
                choose(results, "indices");
                dragCatalogLayer(tree, ModelLayerCatalog.TOP_K, canvas(editor), "sum-1 · Input 1");
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var artifact = Artifacts.load(target);
        try (var runtime = Runtimes.open(); var predictor = Execution.on(runtime).load(artifact).compileInference()) {
            var output = predictor.run(List.of(HostValue.longs(input.shape(), 7))).getFirst();
            assertEquals(Shape.scalar(), output.descriptor().shape());
            assertArrayEquals(new long[]{0}, output.toLongArray());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void nestedLayerIsNotADropTargetForItsEnclosingSharedInlet(boolean missingMarker, @TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var precision = PrecisionPolicy.FLOAT32;
        var empty = ModelRevision.createNative(List.of(input), precision);
        var origin = new ModelStructure.Anchor(List.of(), empty.authoredSource().orElseThrow().graph().inputs().getFirst());
        var left = Model.builder().inputExact(input).named("left").linear(2).build();
        var right = Model.builder().inputExact(input).named("right").linear(2).build();
        var fork = empty.withOutput("right_output", origin).withBlockAtPublication(0, "left", left, 0, List.of())
                .withBlockAtPublication(1, "right", right, 0, List.of()).build(true).model().orElseThrow();
        var exposed = Model.builder().inputExact(input).named("exposed").identity().build();
        var assembled = empty.withOutput("exposed_output", origin).withBlockAtPublication(0, "fork", fork, 0, List.of())
                .withBlockAtPublication(1, "exposed", exposed, 0, List.of()).build(true).artifact();
        var source = authored(assembled);
        var state = assembled.state();
        if (missingMarker) {
            var root = source.structure();
            var children = root.children().stream().map(block -> {
                if (!block.layer().name().equals("fork")) return block;
                var uses = block.children().stream().map(marker -> !marker.layer().kind().equals("ScopeInput") ? marker
                        : new ModelStructure(marker.layer(), marker.children(), marker.attributes(), marker.useId(),
                                marker.stateUses(), Optional.empty())).toList();
                return new ModelStructure(block.layer(), uses, block.attributes(), block.useId(), block.stateUses(), block.anchor());
            }).toList();
            var hierarchy = new ModelStructure(root.layer(), children, root.attributes(), root.useId(), root.stateUses(), root.anchor());
            source = new Model.Source(source.computation(), hierarchy, source.precision(), source.inputs(), source.outputNames(),
                    source.modeInputIndex(), source.stateSlots());
            assembled = ModelPreparation.inference(Model.fromSource(source, state), state);
        }
        var original = temp.resolve("fork.synmodel");
        var target = temp.resolve("only-exposed.synmodel");
        Artifacts.save(original, assembled);
        var loaded = ModelFixtures.load(original);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(original, loaded, () -> {});
            try {
                var tree = layoutCatalog(editor, "relu");
                dragCatalogLayer(tree, ModelLayerCatalog.RELU, canvas(editor), "left · Input 1");
                assertFalse(editor.needsSave(), "a nested Linear is not a projection of the whole block inlet");
                dragCatalogLayer(tree, ModelLayerCatalog.RELU, canvas(editor), "exposed · Input 1");
                assertTrue(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });
        var edited = ModelFixtures.load(target).artifact();
        try (var runtime = Runtimes.open();
             var before = Execution.on(runtime).load(assembled).compileInference();
             var after = Execution.on(runtime).load(edited).compileInference()) {
            var sample = List.of(HostValue.floats(input.shape(), -3, 2));
            var values = after.run(sample);
            assertArrayEquals(before.run(sample).getFirst().toFloatArray(), values.getFirst().toFloatArray());
            assertArrayEquals(new float[]{0, 2}, values.getLast().toFloatArray());
        }
    }

    @Test void catalogDragAtTopKProjectionEditsTheSharedBlockInlet(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(3));
        var target = temp.resolve("relu-before-selection.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(input, () -> {});
            try {
                var tree = layoutCatalog(editor, "top k");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.TOP_K));
                choose(control(editor.view(), JComboBox.class, "Catalog layer result"), "values");
                button(editor.view(), "Add block").doClick(0);

                tree = layoutCatalog(editor, "relu");
                dragCatalogLayer(tree, ModelLayerCatalog.RELU, canvas(editor), "top-k-1/values · Input 1");
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var artifact = ModelFixtures.load(target).artifact();
        try (var runtime = Runtimes.open(); var predictor = Execution.on(runtime).load(artifact).compileInference()) {
            var output = predictor.run(List.of(HostValue.floats(input.shape(), -5, -2, -7))).getFirst();
            assertArrayEquals(new float[]{0}, output.toFloatArray());
        }
    }

    @Test void inputResizeCanReplaceAnExistingModelAndKeepTheOwner(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var model = Model.builder().inputExact(input).named("encoder").linear(2).build();
        var learned = StateSnapshot.copyOf(model.schema(), Map.of(
                "encoder/weight", java.lang.foreign.MemorySegment.ofArray(new float[]{2, 4, 8, 16}),
                "encoder/bias", java.lang.foreign.MemorySegment.ofArray(new float[]{3, 5})));
        var source = temp.resolve("learned.synmodel");
        var copy = temp.resolve("resized.synmodel");
        var version = Artifacts.save(source, ModelPreparation.inference(model, learned));
        var loaded = ModelFixtures.load(source);

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, loaded, () -> {});
            try {
                button(canvas(editor), "Input").doClick(0);
                control(editor.parameters, JTextField.class, "Input 1 shape").setText("3");
                button(editor.parameters, "Apply input shapes").doClick(0);
                assertTrue(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(source));
                assertDoesNotThrow(() -> editor.save(copy));
            } finally { editor.close(); }
        });

        assertNotEquals(version, Artifacts.versionToken(source));
        var resized = Artifacts.load(copy);
        assertSnapshot(resized.state(), Artifacts.load(source).state());
        var name = "encoder/weight";
        assertEquals(authored(loaded.artifact()).stateSlots().get(name).ownerId(),
                authored(resized).stateSlots().get(name).ownerId());
        assertEquals(Shape.of(2, 3), resized.state().schema().entry(name).descriptor().shape());
    }

    @Test void saveAfterUndoCanRemoveStateAtTheOriginalPath(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var original = temp.resolve("original.synmodel");
        var copy = temp.resolve("copy.synmodel");
        Artifacts.save(original, ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT32).build(false).artifact());
        var loaded = ModelFixtures.load(original);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(original, loaded, () -> {});
            try {
                var tree = layoutCatalog(editor, "linear");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.LINEAR));
                button(editor.view(), "Add block").doClick(0);
                assertDoesNotThrow(() -> editor.save(original));
                var version = assertDoesNotThrow(() -> Artifacts.versionToken(original));
                assertDoesNotThrow(() -> editor.save(copy));

                button(editor.view(), "Undo").doClick(0);
                assertDoesNotThrow(() -> editor.save(original));
                assertNotEquals(version, assertDoesNotThrow(() -> Artifacts.versionToken(original)));
            } finally { editor.close(); }
        });
        assertTrue(Artifacts.load(original).state().schema().entries().isEmpty());
        assertFalse(Artifacts.load(copy).state().schema().entries().isEmpty());
    }

    @Test void firstSaveOfAnImportAndReplacementOfATrainedHeadUseTheChosenPath(@TempDir Path temp) throws Exception {
        var input = temp.resolve("linear.onnx");
        try (var stream = getClass().getResourceAsStream("/onnx/named-linear-relu.onnx")) {
            Files.copy(stream, input);
        }
        var imported = ModelFixtures.load(input);
        var target = temp.resolve("existing.synmodel");
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("encoder").linear(4).named("head").linear(2).build();
        var trained = monitoredTraining(model);
        Artifacts.save(target, trained);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(input, imported, () -> {});
            try {
                assertDoesNotThrow(() -> editor.save(target));
                assertEquals(target, editor.path());
            } finally { editor.close(); }
        });
        assertSnapshot(imported.artifact().state(), Artifacts.load(target).state());
        RunFiles.save(target, new RunCheckpoint(trained, RunOptions.epochs(1),
                new BatchSourceState("train", "data", 0, 0, new byte[0]),
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0)));
        var loaded = ModelFixtures.load(target);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(target, loaded, () -> {});
            try {
                assertEquals(target, editor.path());
                button(canvas(editor), "head").doClick(0);
                control(editor.parameters, JTextField.class, "New output features").setText("3");
                button(editor.parameters, "Replace Linear head").doClick(0);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });
        var result = Artifacts.load(target);
        assertTrue(result.runSection().isEmpty());
        assertTrue(result.program().training().isEmpty());
        assertEquals(Shape.of(1, 3), authored(result).structure().layer().outputs().getFirst().shape());
        for (var key : List.of("encoder/weight", "encoder/bias")) assertSlot(trained.state(), result.state(), key);
    }

    @Test void firstSaveAndSaveAsCanBothReplaceExistingArtifacts(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var first = temp.resolve("first.synmodel");
        var existing = temp.resolve("existing.synmodel");
        var other = Model.builder().inputExact(input).tanh().build();
        var originalVersion = Artifacts.save(existing, ModelPreparation.inference(other, other.initialState()));
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(input, () -> {});
            try {
                assertDoesNotThrow(() -> editor.save(existing));
                assertNotEquals(originalVersion, assertDoesNotThrow(() -> Artifacts.versionToken(existing)));
                assertEquals(existing, editor.path());
                assertDoesNotThrow(() -> editor.save(first));
                assertDoesNotThrow(() -> editor.save(existing));
                assertEquals(existing, editor.path());
            } finally { editor.close(); }
        });
        assertNotEquals(originalVersion, Artifacts.versionToken(existing));
        assertEquals(authored(Artifacts.load(first)), authored(Artifacts.load(existing)));
    }

    @Test void publishFromUsesPublicAliasesButWiresTheChosenInputValue(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var model = ModelRevision.createNative(List.of(input, input), List.of("actual_a", "actual_b"), PrecisionPolicy.FLOAT32)
                .build(false).artifact();
        var source = temp.resolve("aliased.synmodel");
        var target = temp.resolve("published.synmodel");
        Artifacts.save(source, new ModelArtifact(model.program().withPortNames(List.of("ABI left", "ABI right"),
                List.of("ABI first", "ABI second")), model.state()));
        var loaded = ModelFixtures.load(source);

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, loaded, () -> {});
            try {
                button(canvas(editor), "Input").doClick(0);
                var choices = control(editor.parameters, JComboBox.class, "Publish from");
                assertPlainComboLabels(choices, List.of("ABI left", "ABI right"));
                choose(choices, "ABI right");
                control(editor.parameters, JTextField.class, "New output name").setText("output_1");
                button(editor.parameters, "Publish as output").doClick(0);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var artifact = Artifacts.load(target);
        assertEquals(List.of("ABI left", "ABI right"), artifact.program().inputNames());
        assertEquals(List.of("ABI first", "ABI second", "output_1"), artifact.program().outputNames());
        try (var runtime = Runtimes.open(); var predictor = Execution.on(runtime).load(artifact).compileInference()) {
            var output = predictor.run(List.of(HostValue.floats(input.shape(), 1, 2), HostValue.floats(input.shape(), 3, 4))).getLast();
            assertArrayEquals(new float[]{3, 4}, output.toFloatArray());
        }
    }

    @Test void addingLinearAfterRenamePreservesTheExistingCanonicalState(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var first = temp.resolve("first.synmodel");
        var target = temp.resolve("two-linears.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(input, () -> {});
            try {
                var tree = layoutCatalog(editor, "linear");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.LINEAR));
                button(editor.view(), "Add block").doClick(0);
                assertDoesNotThrow(() -> editor.save(first));
                button(canvas(editor), "linear-1").doClick(0);
                control(editor.parameters, JTextField.class, "Use name").setText("encoder");
                button(editor.parameters, "Rename use").doClick(0);
                button(editor.view(), "Add block").doClick(0);
                button(canvas(editor), "Output").doClick(0);
                assertTrue(labels(editor.connections).contains("← linear-2"), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });
        var before = Artifacts.load(first);
        var after = Artifacts.load(target);
        var program = authored(after);
        assertEquals(namedUse(authored(before), "linear-1").useId(), namedUse(program, "encoder").useId());
        for (var entry : before.state().schema().entries()) assertSlot(before.state(), after.state(), entry.name());
        assertEquals(List.of("linear-2/bias", "linear-2/weight"),
                namedUse(program, "linear-2").layer().stateNames().stream().sorted().toList());
    }

    @Test void freshDraftKeepsItsHistoryWhenACompetingSaveWins(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var target = temp.resolve("draft.synmodel");
        var other = Model.builder().inputExact(input).named("outside").tanh().build();
        var competing = ModelPreparation.inference(other, other.initialState());
        SwingUtilities.invokeAndWait(() -> {
            var editor = ModelEditor.newDraft(input, () -> {});
            try {
                assertDoesNotThrow(() -> editor.save(target));
                var tree = layoutCatalog(editor, "linear");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.LINEAR));
                button(editor.view(), "Add block").doClick(0);
                assertTrue(editor.needsSave(), editor.status::getText);
                var latest = assertDoesNotThrow(() -> Artifacts.replace(target, Artifacts.versionToken(target), competing));
                assertThrows(IOException.class, () -> editor.save(target));
                assertEquals(latest, assertDoesNotThrow(() -> Artifacts.versionToken(target)));
                assertTrue(editor.needsSave());
                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave());
                button(editor.view(), "Redo").doClick(0);
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(temp.resolve("recovery.synmodel")));
            } finally { editor.close(); }
        });
        assertEquals(authored(competing), authored(Artifacts.load(target)));
        assertFalse(Artifacts.load(temp.resolve("recovery.synmodel")).state().schema().entries().isEmpty());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void replacesOnnxOrCapturedSourceWithoutChangingTheImportedFile(boolean captured, @TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("source").linear(1).build();
        var onnx = temp.resolve("source.onnx");
        Onnx.write(onnx, ModelPreparation.inference(model, model.initialState()));
        var original = onnx;
        if (captured) {
            original = temp.resolve("captured.synmodel");
            var raw = Model.define(PrecisionPolicy.MIXED_BFLOAT16, model.inputDescriptors(), new StateSchema(List.of()),
                    Map.of(), (data, state, mode) -> ForwardResult.of(data.getFirst().relu()));
            var artifact = ModelPreparation.inference(raw, raw.initialState());
            var program = artifact.program().withPortNames(List.of("captured input"), artifact.program().outputNames());
            Artifacts.save(original, new ModelArtifact(program, artifact.state()));
        }
        var originalPath = original;
        var source = ModelEditor.readSource(originalPath, false);
        var bytes = Files.readAllBytes(originalPath);
        var target = temp.resolve("replacement.synmodel");
        var copy = temp.resolve("captured-copy.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(originalPath, source, () -> {});
            try {
                assertFalse(editor.editable());
                assertTrue(editor.status.getText().contains("read only"));
                assertTrue(editor.status.getText().contains("without an editable layer definition"));
                if (captured) {
                    assertTrue(components(editor.view()).noneMatch(JTree.class::isInstance));
                    button(canvas(editor), "Input").doClick(0);
                    control(editor.view(), JToggleButton.class, "Arrange →").doClick(0);
                    assertTrue(components(editor.parameters).filter(JLabel.class::isInstance).map(JLabel.class::cast)
                            .anyMatch(label -> label.getText().startsWith("captured input · FLOAT32")));
                    assertFalse(editor.needsSave());
                    assertDoesNotThrow(() -> editor.save(copy));
                }
                var replacement = replacementEditor(editor);
                try {
                    if (!captured) assertThrows(IOException.class, () -> replacement.save(originalPath));
                    assertDoesNotThrow(() -> replacement.save(target));
                } finally { replacement.close(); }
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
        assertArrayEquals(bytes, Files.readAllBytes(originalPath));
        if (captured) {
            var saved = ModelFixtures.load(copy);
            assertEquals("Captured", saved.definition().layer().kind());
            assertEquals(source.artifact().program(), saved.artifact().program());
            assertSnapshot(source.artifact().state(), saved.artifact().state());
        }
        var replacement = ModelFixtures.load(target).artifact();
        assertEquals(source.artifact().program().inputNames(), replacement.program().inputNames());
        assertEquals(source.artifact().program().inputTypes(), replacement.program().inputTypes());
        assertEquals(source.artifact().program().inputTypes(), replacement.program().outputTypes());
        assertEquals(captured ? PrecisionPolicy.MIXED_BFLOAT16 : PrecisionPolicy.FLOAT32, authored(replacement).precision());
        assertTrue(replacement.state().schema().entries().isEmpty());
    }

    @Test void explainsMissingDataInputOnImportAndAfterSavingACopy(@TempDir Path temp) throws Exception {
        var schema = new StateSchema(List.of());
        var output = Tensor.full(Shape.of(1), ScalarValue.float32(2));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(output)).withInputs(List.of()),
                schema, Map.of(), Map.of());
        var source = temp.resolve("constant.onnx");
        var copy = temp.resolve("constant.synmodel");
        Onnx.write(source, new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of()), StateSnapshot.of(schema, Map.of())));
        for (var file : List.of(source, copy)) {
            var opened = ModelEditor.readSource(file, false);
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(file, opened, () -> {});
                try {
                    assertFalse(editor.editable());
                    assertTrue(editor.status.getText().contains("requires at least one data input"), editor.status::getText);
                    if (file.equals(source)) assertDoesNotThrow(() -> editor.save(copy));
                } finally { editor.close(); }
            });
        }
    }

    @Test void oversizedCapturedGraphKeepsItsPortInspectorAndCanBeCopied(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var raw = Model.define(PrecisionPolicy.FLOAT32, List.of(input), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(java.util.Collections.nCopies(1024, data.getFirst())));
        var artifact = ModelPreparation.inference(raw, raw.initialState());
        var source = temp.resolve("many-ports.synmodel");
        var target = temp.resolve("many-ports-copy.synmodel");
        Artifacts.save(source, artifact);
        var opened = ModelEditor.readSource(source, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, opened, () -> {});
            try {
                assertTrue(editor.status.getText().contains("exceeds 1024 connections"), editor.status::getText);
                var inputs = control(editor.parameters, javax.swing.JTextArea.class, "Model inputs");
                var outputs = control(editor.connections, javax.swing.JTextArea.class, "Model outputs");
                assertTrue(inputs.getText().contains("input_0 · FLOAT32"));
                assertTrue(outputs.getText().contains("output_1023 · FLOAT32"));
                assertFalse(inputs.isEditable());
                assertFalse(outputs.isEditable());
                assertFalse(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });
        assertEquals(artifact.program(), Artifacts.load(target).program());
    }

    private static ModelEditor replacementEditor(ModelEditor original) {
        var replacement = new java.util.concurrent.atomic.AtomicReference<ModelEditor>();
        original.replaceNetworkWith(() -> replacement.set(original.replacementDraft(() -> {})));
        button(original.view(), "Replace network…").doClick(0);
        return replacement.get();
    }

    @ParameterizedTest
    @ValueSource(ints = {0, 1})
    void catalogDragInsertsAtTheChosenNativeInletOrPublication(int operand, @TempDir Path temp) throws Exception {
        var source = temp.resolve("markerless-concat.synmodel");
        var target = temp.resolve("catalog-inserted.synmodel");
        Artifacts.save(source, markerlessConcat(promotedConcat(true)));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(source, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, opened, () -> {});
            try {
                var tree = layoutCatalog(editor, "leaky");
                dragCatalogLayer(tree, ModelLayerCatalog.LEAKY_RELU, canvas(editor), "concat · Input " + (operand + 1));
                assertTrue(editor.needsSave(), editor.status::getText);
                button(canvas(editor), "concat").doClick(0);
                var expected = operand == 0 ? List.of("← leaky-relu-1", "← left") : List.of("← left", "← leaky-relu-1");
                assertEquals(expected,
                        labels(editor.connections).stream().filter(label -> label.startsWith("← ")).toList());
                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave());

                tree = layoutCatalog(editor, "leaky");
                dragCatalogLayer(tree, ModelLayerCatalog.LEAKY_RELU, canvas(editor), "Output · Input 2");
                assertTrue(editor.needsSave(), editor.status::getText);
                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave());
                button(editor.view(), "Redo").doClick(0);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var saved = Artifacts.load(target);
        assertEquals(List.of("features", "passthrough"), saved.program().outputNames());
        try (var runtime = Runtimes.open();
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var result = inference.run(List.of(HostValue.floats(Shape.of(1, 2), -1, 2),
                    HostValue.floats(Shape.of(1, 2), -4, 3)));
            assertArrayEquals(new float[]{-1, 2, -1, 2}, result.getFirst().toFloatArray());
            assertArrayEquals(new float[]{-.04f, 3}, result.getLast().toFloatArray());
        }
    }

    private static ModelArtifact markerlessConcat(ModelArtifact artifact) {
        var source = authored(artifact);
        var root = source.structure();
        var concat = namedUse(source, "concat");
        var ports = new AuthoredPorts(source.graph());
        var result = concat.anchor().orElseThrow().result();
        while (ports.producer(result).operation() instanceof GraphOperation.Alias)
            result = ports.producer(result).inputs().getFirst();
        var children = new java.util.ArrayList<>(root.children());
        children.set(children.indexOf(concat), new ModelStructure(concat.layer(), List.of(), Map.of("axis", "1"),
                concat.useId(), concat.stateUses(), Optional.of(new ModelStructure.Anchor(List.of(), result))));
        children.addAll(concat.children());
        var definition = new ModelStructure(root.layer(), children, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var rewritten = new Model.Source(source.computation(), definition, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());
        return ModelPreparation.inference(Model.fromSource(rewritten, artifact.state()), artifact.state());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void catalogSoftmaxUsesTheOnlyCompatibleOutput(boolean runtimeRank, @TempDir Path temp) throws Exception {
        var source = temp.resolve("mixed-outputs.synmodel");
        var target = temp.resolve("with-softmax.synmodel");
        var scalar = HostValue.floats(Shape.scalar(), -2);
        var indices = HostValue.longs(Shape.of(2), 3, 5);
        var vector = HostValue.floats(Shape.of(2), 0, 0);
        var floating = runtimeRank ? vector.descriptor().withShape(Shape.unranked()) : vector.descriptor();
        var inputs = List.of(scalar.descriptor(), indices.descriptor(), floating);
        Artifacts.save(source, nativePassthrough(inputs, List.of("constant", "indices", "scores")));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(source, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, opened, () -> {});
            try {
                var tree = layoutCatalog(editor, "softmax");
                dragCatalogLayer(tree, ModelLayerCatalog.SOFTMAX, canvas(editor), "Output · Input 1");
                assertFalse(editor.needsSave(), "a scalar output has no Softmax axis");
                dragCatalogLayer(tree, ModelLayerCatalog.SOFTMAX, canvas(editor), "Output · Input 2");
                assertFalse(editor.needsSave(), "Softmax requires floating data");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.SOFTMAX));
                button(editor.view(), "Add block").doClick(0);
                assertTrue(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        try (var runtime = Runtimes.open();
             var inference = Execution.on(runtime).load(Artifacts.load(target)).compileInference()) {
            var result = inference.run(List.of(scalar, indices, vector));
            assertArrayEquals(new float[]{-2}, result.getFirst().toFloatArray());
            assertArrayEquals(new long[]{3, 5}, result.get(1).toLongArray());
            assertArrayEquals(new float[]{.5f, .5f}, result.getLast().toFloatArray());
        }
    }

    @Test void catalogAddChoosesTheNamedOutputAfterFilteringEarlierSlots(@TempDir Path temp) throws Exception {
        var indices = HostValue.longs(Shape.of(2), 3, 5);
        var left = HostValue.floats(Shape.of(2), -1, 2);
        var right = HostValue.floats(Shape.of(2), 0, 0);
        var source = temp.resolve("named-outputs.synmodel");
        var target = temp.resolve("with-softmax.synmodel");
        var names = List.of("indices", "right", "<html>right</html>");
        Artifacts.save(source, nativePassthrough(List.of(indices.descriptor(), left.descriptor(), right.descriptor()), names));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(source, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, opened, () -> {});
            try {
                var tree = layoutCatalog(editor, "softmax");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.SOFTMAX));
                JComboBox<?> outputs = control(editor.view(), JComboBox.class, "Catalog output");
                assertPlainComboLabels(outputs, names.subList(1, names.size()));
                choose(outputs, names.getLast());
                button(editor.view(), "Add block").doClick(0);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var saved = Artifacts.load(target);
        assertEquals(names, saved.program().outputNames());
        try (var runtime = Runtimes.open();
             var inference = Execution.on(runtime).load(saved).compileInference()) {
            var result = inference.run(List.of(indices, left, right));
            assertArrayEquals(new long[]{3, 5}, result.getFirst().toLongArray());
            assertArrayEquals(new float[]{-1, 2}, result.get(1).toFloatArray());
            assertArrayEquals(new float[]{.5f, .5f}, result.getLast().toFloatArray());
        }
    }

    private static <T> void assertPlainComboLabels(JComboBox<T> outputs, List<String> expected) {
        assertEquals(expected.size(), outputs.getItemCount());
        var list = new JList<T>(outputs.getModel());
        for (int i = 0; i < expected.size(); i++) {
            for (int row : new int[]{-1, i}) {
                var cell = (JLabel) outputs.getRenderer()
                        .getListCellRendererComponent(list, outputs.getItemAt(i), row, false, false);
                assertEquals(expected.get(i), cell.getText());
                assertNull(cell.getClientProperty(javax.swing.plaf.basic.BasicHTML.propertyKey), "model names display as plain text");
            }
        }
    }

    @Test void catalogDoesNotOfferSharedPublicationAliases(@TempDir Path temp) throws Exception {
        var signature = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var original = nativePassthrough(List.of(signature, signature), List.of("first", "second"));
        var prior = authored(original);
        var publication = prior.computation().graph().forwardOutputs().getFirst();
        var graph = prior.graph();
        var shared = new Graph(graph.values(), graph.nodes(), graph.inputs(), List.of(publication));
        var computation = new StatefulGraph(new CapturedGraph(shared, List.of(publication, publication), List.of()),
                original.state().schema(), List.of(), 2);
        var model = Model.fromSource(new Model.Source(computation, prior.structure(), prior.precision(), prior.inputs(),
                prior.outputNames(), prior.modeInputIndex(), prior.stateSlots()), original.state());
        var source = temp.resolve("shared-publication.synmodel");
        Artifacts.save(source, ModelPreparation.inference(model, original.state()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(source, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, opened, () -> {});
            try {
                var tree = layoutCatalog(editor, "leaky");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.LEAKY_RELU));
                assertFalse(button(editor.view(), "Add block").isEnabled());
                var status = editor.status.getText();
                var canvas = canvas(editor);
                dragCatalogLayer(tree, ModelLayerCatalog.LEAKY_RELU, canvas, "Output · Input 1");
                dragCatalogLayer(tree, ModelLayerCatalog.LEAKY_RELU, canvas, "Output · Input 2");
                assertEquals(status, editor.status.getText(), "an unavailable edit must not reach validation");
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
    }

    @Test void catalogStaysReadOnlyWhenADescriptorMarkerIsMissing(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var model = Model.builder().inputExact(input).named("zeros").zerosLike().build();
        var original = ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "zeros", model, 0, List.of()).build(false).artifact();
        var prior = authored(original);
        var root = prior.structure();
        var children = new java.util.ArrayList<>(root.children());
        var fill = children.getFirst();
        assertTrue(fill.children().stream().anyMatch(use -> use.layer().kind().equals("ScopeInput")));
        children.set(0, new ModelStructure(fill.layer(), List.of(), fill.attributes(), fill.useId(), fill.stateUses(), fill.anchor()));
        var tree = new ModelStructure(root.layer(), children, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var altered = Model.fromSource(new Model.Source(prior.computation(), tree, prior.precision(), prior.inputs(),
                prior.outputNames(), prior.modeInputIndex(), prior.stateSlots()), original.state());
        var source = temp.resolve("missing-marker.synmodel");
        Artifacts.save(source, ModelPreparation.inference(altered, original.state()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(source, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, opened, () -> {});
            try {
                var catalog = layoutCatalog(editor, "leaky");
                catalog.setSelectionPath(catalogPath(catalog, ModelLayerCatalog.LEAKY_RELU));
                assertFalse(button(editor.view(), "Add block").isEnabled());
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void disconnectedPublicationsReserveTheirEdgesAtTheFocusLimit(boolean pending, @TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1));
        var revision = ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT32);
        var origin = new ModelStructure.Anchor(List.of(), revision.authoredSource().orElseThrow().graph().inputs().getFirst());
        for (int i = 1; i < 1024; i++) revision = revision.withOutput("port-" + i, origin);
        var path = temp.resolve("many-outputs.synmodel");
        Artifacts.save(path, revision.build(true).artifact());
        var loaded = ModelFixtures.load(path);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, loaded, () -> {});
            try {
                if (pending) {
                    dragCatalogToBlankCanvas(layoutCatalog(editor, "add"), ModelLayerCatalog.ADD, canvas(editor));
                    assertTrue(editor.status.getText().startsWith("Disconnected input: add-1."), editor.status::getText);
                    var out = button(canvas(editor), "Output · Input 1");
                    ((JMenuItem) out.getComponentPopupMenu().getComponent(0)).doClick(0);
                    assertTrue(editor.status.getText().contains("Focus"), editor.status::getText);
                    button(editor.view(), "Undo").doClick(0);
                    assertFalse(editor.needsSave());
                    return;
                }
                for (int i : List.of(1, 2)) {
                    var out = button(canvas(editor), "Output · Input " + i);
                    ((JMenuItem) out.getComponentPopupMenu().getComponent(0)).doClick(0);
                }
                var tree = layoutCatalog(editor, "relu");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.RELU));
                control(editor.view(), JComboBox.class, "Catalog output").setSelectedIndex(2);
                button(editor.view(), "Add block").doClick(0);
                assertTrue(editor.status.getText().contains("Focus"), editor.status::getText);
                for (int i : List.of(1, 2)) {
                    button(canvas(editor), "Input · Output 1").doClick(0);
                    button(canvas(editor), "Output · Input " + i).doClick(0);
                }
                assertFalse(editor.needsSave(), editor.status::getText);
            } finally { editor.close(); }
        });
    }

    @Test void disconnectedPublicationRemainsRepairableAtTheFocusLimit(@TempDir Path temp) throws Exception {
        var builder = Model.builder().input(DataType.FLOAT32, 2);
        for (int i = 0; i < 254; i++) builder.named("step-" + i).identity();
        var model = builder.build();
        var path = temp.resolve("limit.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var loaded = ModelFixtures.load(path);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, loaded, () -> {});
            try {
                var out = button(canvas(editor), "Output · Input 1");
                ((JMenuItem) out.getComponentPopupMenu().getComponent(0)).doClick(0);
                dragCatalogLayer(layoutCatalog(editor, "relu"), ModelLayerCatalog.RELU, canvas(editor), "step-2 · Input 1");
                assertTrue(editor.status.getText().contains("Focus"), editor.status::getText);
                dragWire(canvas(editor), "step-253 · Output 1", "Output · Input 1", 0);
                assertFalse(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(path));
            } finally { editor.close(); }
        });
    }

    @Test void catalogAddWorksInTheFocusedViewOfALargeWiredRoot(@TempDir Path temp) throws Exception {
        var data = HostValue.floats(Shape.of(2), -1, 2);
        var builder = Model.builder().inputExact(data.descriptor());
        for (int i = 0; i < 259; i++) builder.named("step-" + i).identity();
        var model = builder.build();
        var finalStep = Model.builder().inputExact(data.descriptor()).named("step-259").identity().build();
        var wired = ModelRevision.open(ModelPreparation.inference(model, model.initialState()))
                .withBlockAtPublication(0, "step-259", finalStep, 0, List.of()).build(false).artifact();
        var source = temp.resolve("large-wired.synmodel");
        var target = temp.resolve("large-with-activation.synmodel");
        Artifacts.save(source, wired);
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(source, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, opened, () -> {});
            try {
                var focus = control(editor.view(), JComboBox.class, "Authored use");
                assertEquals(260, focus.getItemCount(), "the full scope is presented through Focus");
                var tree = layoutCatalog(editor, "leaky");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.LEAKY_RELU));
                button(editor.view(), "Add block").doClick(0);
                assertTrue(editor.needsSave(), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        try (var runtime = Runtimes.open();
             var inference = Execution.on(runtime).load(Artifacts.load(target)).compileInference()) {
            assertArrayEquals(new float[]{-.01f, 2}, inference.run(List.of(data)).getFirst().toFloatArray());
        }
    }

    private static ModelArtifact nativePassthrough(List<TensorDescriptor> inputs, List<String> names) {
        var nativeModel = ModelRevision.createNative(inputs, PrecisionPolicy.FLOAT32).build(false).artifact();
        var program = nativeModel.program();
        return new ModelArtifact(program.withPortNames(program.inputNames(), names), nativeModel.state());
    }

    @Test void catalogAvailabilityFollowsTheAuthoredRegion(@TempDir Path temp) throws Exception {
        var slice = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var input = slice.withShape(Shape.of(3, 2));
        var step = Model.builder().inputExact(slice).named("activation").relu().build();
        var scan = ControlFlow.scan("sweep", step, 0, List.of(input), 0, false);
        var draft = ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT32);
        var source = temp.resolve("authored-wired-scan.synmodel");
        Artifacts.save(source, draft.withBlockAtPublication(0, "sweep", scan, 0, List.of()).build(false).artifact());
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(source, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, opened, () -> {});
            try {
                control(editor.view(), JTextField.class, "Find a model block").setText("leaky");
                var tree = control(editor.view(), JTree.class, "Model catalog");
                tree.setSelectionPath(catalogPath(tree, ModelLayerCatalog.LEAKY_RELU));
                var add = button(editor.view(), "Add block");
                var regions = control(editor.view(), JComboBox.class, "Authored region");
                assertTrue(add.isEnabled());
                regions.setSelectedIndex(1);
                assertFalse(add.isEnabled());
                regions.setSelectedIndex(0);
                assertTrue(add.isEnabled());
            } finally { editor.close(); }
        });
    }

    private static JTree layoutCatalog(ModelEditor editor, String query) {
        var pane = new javax.swing.JRootPane();
        pane.setContentPane(editor.view());
        pane.setSize(1440, 900);
        control(editor.view(), JTextField.class, "Find a model block").setText(query);
        layoutComponents(pane);
        return control(editor.view(), JTree.class, "Model catalog");
    }

    private static TreePath catalogPath(JTree tree, ModelLayerCatalog layer) {
        var root = (DefaultMutableTreeNode) tree.getModel().getRoot();
        var node = java.util.Collections.list(root.depthFirstEnumeration()).stream().map(DefaultMutableTreeNode.class::cast)
                .filter(row -> row.getUserObject() == layer).findFirst().orElseThrow();
        return new TreePath(node.getPath());
    }

    private static void dragCatalogLayer(JTree tree, ModelLayerCatalog layer, NetworkCanvas canvas, String target) {
        var path = catalogPath(tree, layer);
        tree.scrollPathToVisible(path);
        var bounds = tree.getPathBounds(path);
        // The catalogue accepts the entire row, without asking Swing to select the label on press.
        mouse(tree, MouseEvent.MOUSE_PRESSED, new Point(bounds.x + bounds.width + 2, bounds.y + bounds.height / 2));
        var destination = center(button(canvas, target));
        mouse(canvas, MouseEvent.MOUSE_DRAGGED, destination);
        mouse(canvas, MouseEvent.MOUSE_RELEASED, destination);
    }

    private static void layoutComponents(Container root) {
        root.doLayout();
        for (var child : root.getComponents()) if (child instanceof Container container) layoutComponents(container);
    }

    private static ModelArtifact promotedConcat(boolean multiple) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var output = input.withShape(Shape.of(1, 4));
        var model = Model.define(PrecisionPolicy.FLOAT32, List.of(input, input), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> {
                    var joined = Tensor.concat(1, data.getFirst(), multiple ? data.getFirst() : data.getLast());
                    return multiple ? new ForwardResult(List.of(joined, data.getLast()), Map.of()) : ForwardResult.of(joined);
                });
        var raw = ModelPreparation.inference(model, model.initialState());
        var concat = new ModelStructure(new LayerInfo("concat", "Concat", List.of(input, input), List.of(output), List.of()),
                List.of(), Map.of("axis", "1", "input/0", "in:0", "input/1", multiple ? "in:0" : "in:1"));
        var wired = new ModelStructure(new LayerInfo("model", "Wired", List.of(input, input), model.outputDescriptors(), List.of()),
                List.of(concat), multiple ? Map.of("output/0", "out:0:concat", "output/1", "in:1") : Map.of("output/0", "out:0:concat"));
        var aliases = new ModelProgram.PortNames(List.of("left", "right"), multiple ? List.of("features", "passthrough") : List.of("features"));
        var program = new ModelProgram(raw.program().inference(), Optional.empty(), Map.of(), Optional.empty(),
                Optional.of(aliases));
        var archive = new ArtifactMigration.Archive(new ModelArtifact(program, raw.state()), Optional.of(wired));
        return ArtifactMigration.promoteDefinition(archive);
    }

    @Test void authoredMixedPrecisionLinearShowsOnlyItsRealDataInlet(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 2, 4).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .named("encoder").linear(4, false).named("head").linear(2).build();
        var original = model.source().orElseThrow().structure();
        var path = temp.resolve("mixed.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                var canvas = canvas(editor);
                var encoder = displayedUse(canvas, opened, original, "encoder");
                var head = displayedUse(canvas, opened, original, "head");
                assertEquals(1, encoder.inputs().size());
                assertEquals(1, head.inputs().size());
                assertEquals(DataType.FLOAT32, encoder.inputs().getFirst().dataType());
                assertEquals("Input", canvas.sourceOf(encoder, 0).node().name());
                assertSame(encoder, canvas.sourceOf(head, 0).node());
            } finally { editor.close(); }
        });
    }

    @ParameterizedTest
    @EnumSource(SequenceLengths.class)
    void reopenedAuthoredLstmShowsNamedPortsAndConnectsFinalHiddenToTheHead(
            SequenceLengths lengths, @TempDir Path temp) throws Exception {
        var options = new RecurrentOptions(5, RecurrentDirection.FORWARD, RecurrentInitialState.INPUT, lengths);
        var model = Model.builder().input(DataType.FLOAT32, 3, 2, 4)
                .named("memory").lstm(options).finalHidden().named("head").linear(3).build();
        var original = model.source().orElseThrow().structure();
        var path = temp.resolve("recurrent.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                var canvas = canvas(editor);
                boolean shared = lengths == SequenceLengths.SHARED_INPUT;
                var recurrent = displayedUse(canvas, opened, original, "memory");
                button(canvas, "memory").doClick(0);
                assertEquals(shared ? 4 : 3, recurrent.inputs().size());
                String second = shared ? "lengths" : "initialHidden";
                String secondLabel = shared ? "lengths · INT64 Shape[2]" : "initialHidden · FLOAT32 Shape[2, 5]";
                assertEquals(secondLabel, labels(editor.connections).get(2));
                assertEquals(shared ? "← lengths" : "← memory/initialHidden", labels(editor.connections).get(3));
                button(canvas, "memory · " + second);
                assertEquals(1, canvas.sourceOf(recurrent, 1).index());

                var hidden = displayedUse(canvas, opened, original, "memory/finalHidden");
                var head = displayedUse(canvas, opened, original, "head");
                button(canvas, "memory/finalHidden").doClick(0);
                assertEquals(List.of("finalHidden · FLOAT32 Shape[2, 5]"), labels(editor.connections));
                button(canvas, "memory/finalHidden · finalHidden");
                assertTrue(hidden.inputs().isEmpty());
                var selection = canvas.sourceOf(head, 0).node();
                assertEquals("FinalHidden", selection.kind());
                assertSame(hidden, canvas.sourceOf(selection, 0).node());
            } finally { editor.close(); }
        });
    }

    @Test void selectingAnotherRepeatOutputUpdatesTheSavedGraph(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var repeat = Model.builder().inputExact(input).input("side", input)
                .repeat("skip", 0, true, (descriptors, index) -> { throw new AssertionError("zero repeat"); }, 0, "side").build();
        var model = Model.builder().inputExact(input).input("side", input).then("nested", repeat, "side").build();
        var original = model.source().orElseThrow().structure().children().getFirst().children().getFirst();
        var file = temp.resolve("repeat.synmodel");
        var edited = temp.resolve("repeat-edited.synmodel");
        var ports = original.children().getFirst().children();
        var initial = ModelRevision.open(ModelPreparation.inference(model, model.initialState()))
                .withUseName(ports.getFirst().useId().orElseThrow(), "same name")
                .withUseName(ports.getLast().useId().orElseThrow(), "same name");
        Artifacts.save(file, initial.build(true).artifact());

        var loaded = (ModelEditor.Loaded) ModelEditor.readSource(file, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(file, loaded, () -> {});
            try {
                button(canvas(editor), "nested/skip").doClick(0);
                var choice = control(editor.parameters, JComboBox.class, "Repeat output");
                assertEquals("1 · same name", choice.getItemAt(0).toString());
                assertEquals("2 · same name", choice.getItemAt(1).toString());
                assertEquals(0, choice.getSelectedIndex());
                choice.setSelectedIndex(1);
                button(editor.parameters, "Select output").doClick(0);
                button(canvas(editor), "Output").doClick(0);
                assertTrue(labels(editor.connections).contains("← nested/skip"));
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        var source = Artifacts.load(edited).program().source().orElseThrow();
        var selector = source.structure().children().getFirst().children().getFirst();
        assertEquals(original.useId(), selector.useId());
        var selected = selector.children().getFirst().children().get(1);
        assertEquals(ports.getLast().useId(), selected.useId());
        var result = selected.anchor().orElseThrow().result();
        assertEquals(List.of(result), new AuthoredPorts(source.graph()).inputs(selector));
    }

    @Test void showsTheActualLastIterationPortOfANonEmptyRepeat(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var swap = Model.define(PrecisionPolicy.FLOAT32, List.of(input, input), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(List.of(data.getLast(), data.getFirst())));
        var model = Model.builder().inputExact(input).input("side", input).repeat("steps", 2, swap, 1, "side").build();
        var file = temp.resolve("positive-repeat.synmodel");
        Artifacts.save(file, ModelPreparation.inference(model, model.initialState()));

        var loaded = (ModelEditor.Loaded) ModelEditor.readSource(file, false);
        var source = authored(loaded.artifact());
        var selector = namedUse(source, "steps");
        var iterations = selector.children().getFirst().children();
        var finalPort = iterations.getLast().children().getLast();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(file, loaded, () -> {});
            try {
                var canvas = canvas(editor);
                var projection = displayedUse(canvas, loaded, source.structure(), "steps");
                assertEquals(finalPort.layer().name(), canvas.sourceOf(projection, 0).node().name());
                button(canvas, "steps").doClick(0);
                assertFalse(components(editor.parameters).filter(JButton.class::isInstance)
                        .map(JButton.class::cast).anyMatch(button -> button.getText().equals("Select output")));
            } finally { editor.close(); }
        });
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void reconnectingAVisibleProjectionKeepsTheOriginalScopeOperandAndRun(boolean output, @TempDir Path temp) throws Exception {
        var child = projectedChild().build();
        var parent = withProjectedChild(child);
        if (!output) parent.named("tail").identity();
        var model = parent.build();
        var target = model.outputDescriptor();
        var trained = ModelPreparation.training(model, model.initialState(), new ModelPreparation.Objective(0, target,
                (prediction, expected) -> prediction.sub(expected).abs().mean(), Map.of()),
                Optional.empty(), new Sgd(.05), false, Optional.empty());
        var file = temp.resolve("projection-run.synmodel");
        var copy = temp.resolve("reconnected.synmodel");
        RunFiles.save(file, new RunCheckpoint(trained, RunOptions.epochs(1),
                new BatchSourceState("train", "data", 0, 0, new byte[0]),
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0)));
        var loaded = (ModelEditor.Loaded) ModelEditor.readSource(file, false);
        var source = authored(loaded.artifact());
        var originalOperand = output ? List.of(source.computation().graph().forwardOutputs().getFirst()) : new AuthoredPorts(source.graph()).inputs(namedUse(source, "tail"));
        var projection = namedUse(source, "nested/skip");
        assertNotEquals(List.of(projection.anchor().orElseThrow().result()), originalOperand);

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(file, loaded, () -> {});
            try {
                var canvas = canvas(editor);
                button(canvas, output ? "Output" : "tail").doClick(0);
                assertTrue(labels(editor.connections).contains("← nested/skip"));
                var sidePort = projection.children().getFirst().children().getLast();
                var side = canvas.sourceOf(displayedUse(canvas, loaded, source.structure(), sidePort.layer().name()), 0);
                assertEquals("Input", side.node().title());
                assertEquals(1, side.index());

                var consumer = output ? "Output · Input 1" : "tail · Input 1";
                var inlet = button(canvas, consumer);
                ((JMenuItem) inlet.getComponentPopupMenu().getComponent(0)).doClick(0);
                assertTrue(labels(editor.connections).contains("Disconnected"));
                var disconnected = canvas(editor);
                button(disconnected, "skip · Output 1").doClick(0);
                button(disconnected, consumer).doClick(0);
                assertTrue(labels(editor.connections).contains("← nested/skip"));
                assertFalse(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(copy));
            } finally { editor.close(); }
        });

        var saved = Artifacts.load(copy);
        var reconnected = authored(saved);
        assertEquals(originalOperand, output ? List.of(reconnected.computation().graph().forwardOutputs().getFirst()) : new AuthoredPorts(reconnected.graph()).inputs(namedUse(reconnected, "tail")));
        assertRunPreserved(loaded.artifact(), saved);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void nestedLinearHeadCanBeReplacedOnlyWhenItsScopePublicationHasNoRealConsumer(
            boolean consumed, @TempDir Path temp) throws Exception {
        var child = projectedChild().named("head").linear(3).build();
        var parent = withProjectedChild(child);
        if (consumed) parent.named("tail").identity();
        var model = parent.build();
        var file = temp.resolve("nested-head.synmodel");
        var edited = temp.resolve("nested-head-edited.synmodel");
        Artifacts.save(file, ModelPreparation.inference(model, model.initialState()));
        var loaded = (ModelEditor.Loaded) ModelEditor.readSource(file, false);
        var original = authored(loaded.artifact());

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(file, loaded, () -> {});
            try {
                button(canvas(editor), "nested/head").doClick(0);
                if (consumed) {
                    assertFalse(components(editor.parameters).filter(JButton.class::isInstance)
                            .anyMatch(component -> "Replace Linear head".equals(component.getAccessibleContext().getAccessibleName())));
                    return;
                }
                control(editor.parameters, JTextField.class, "New output features").setText("5");
                button(editor.parameters, "Replace Linear head").doClick(0);
                button(canvas(editor), "Output").doClick(0);
                assertTrue(labels(editor.connections).contains("← nested/head"));
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });

        if (!consumed) {
            var saved = authored(Artifacts.load(edited));
            var head = namedUse(saved, "nested/head");
            assertNotEquals(namedUse(original, "nested/head").useId(), head.useId());
            var publication = saved.computation().graph().forwardOutputs().getFirst();
            assertEquals(Shape.of(5), saved.graph().value(publication).descriptor().shape());
        }
    }

    private static ModelBuilder projectedChild() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        return Model.builder().inputExact(input).input("side", input).named("encoder").linear(2)
                .repeat("skip", 0, true, (descriptors, index) -> { throw new AssertionError("zero repeat"); }, 0, "side");
    }

    private static ModelBuilder withProjectedChild(Model child) {
        var input = child.inputDescriptors().getFirst();
        return Model.builder().inputExact(input).input("side", input).then("nested", child, "side");
    }

    private static void assertSnapshot(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) assertSlot(expected, actual, entry.name());
    }

    private static void assertSlot(StateSnapshot expected, StateSnapshot actual, String name) {
        assertEquals(-1L, expected.data(name).mismatch(actual.data(name)), name);
    }

    private static Model authoredClassifier(int axis, int outputs, long seed) {
        return Model.builder().input(DataType.FLOAT32, 2, 8, 128)
                .input("ids", new TensorDescriptor(DataType.INT64, Shape.of(3))).seed(seed)
                .named("encoder").linear(64).named("activation").gelu()
                .named("selected").gather("ids", axis).named("head").linear(outputs).build();
    }

    private static Model.Source authored(ModelArtifact artifact) {
        return artifact.program().source().orElseThrow();
    }

    private static ModelStructure namedUse(Model.Source source, String name) {
        return use(source.structure(), name).orElseThrow();
    }

    private static void assertGather(Model.Source source, String data, String axis) {
        var selected = namedUse(source, "selected");
        var ids = source.inputs().stream().filter(port -> port.name().equals("ids")).findFirst().orElseThrow();
        var ports = new AuthoredPorts(source.graph());
        var operator = (GraphOperation.Primitive) ports.producer(selected.anchor().orElseThrow().result()).operation();
        assertEquals(Integer.parseInt(axis), ((IndexOperation.Gather) operator.operation()).axis());
        assertEquals(List.of(namedUse(source, data).anchor().orElseThrow().result(),
                source.graph().inputs().get(ids.graphInputIndex())), ports.inputs(selected));
        assertEquals(List.of(selected.anchor().orElseThrow().result()), ports.inputs(namedUse(source, "head")));
    }

    private static void assertInvalidGatherSave(ModelEditor editor, Path output) {
        var failure = assertThrows(IOException.class, () -> editor.save(output));
        assertTrue(failure.getMessage().contains("selected.indices"), failure::getMessage);
        assertTrue(editor.needsSave());
    }

    private static void replaceHeadThroughEditor(Path input, ModelEditor.Source loaded, Path output, int width, long seed) {
        var editor = new ModelEditor(input, loaded, () -> {});
        try {
            button(canvas(editor), "head").doClick(0);
            control(editor.parameters, JTextField.class, "New output features").setText(Integer.toString(width));
            control(editor.parameters, JTextField.class, "Replacement seed").setText(Long.toString(seed));
            button(editor.parameters, "Replace Linear head").doClick(0);
            assertTrue(editor.needsSave());
            var transfer = editor.status.getText();
            control(editor.parameters, JTextField.class, "Use name").setText("classifier");
            button(editor.parameters, "Rename use").doClick(0);
            assertEquals(transfer, editor.status.getText(), "renaming must not classify freshly initialized weights as learned");
            assertTrue(labels(editor.parameters).containsAll(List.of("Initialized state", "head/weight", "head/bias")));
            button(editor.view(), "Undo").doClick(0);
            assertDoesNotThrow(() -> editor.save(output));
        } finally { editor.close(); }
    }

    private static void assertRunPreserved(ModelArtifact before, ModelArtifact after) throws IOException {
        assertArrayEquals(before.runSection().orElseThrow().bytes(), after.runSection().orElseThrow().bytes());
        assertTrue(RunFiles.decode(after).isPresent());
        assertSnapshot(before.state(), after.state());
        assertEquals(before.program().tensorInference(), after.program().tensorInference());
        assertEquals(before.program().training(), after.program().training());
        assertEquals(before.program().evaluation(), after.program().evaluation());
        assertEquals(authored(before).computation(), authored(after).computation());
        assertEquals(authored(before).stateSlots(), authored(after).stateSlots());
    }

    private static UUID assertReplacedHead(ModelArtifact before, ModelArtifact after, int width, long seed) {
        assertTrue(after.program().training().isEmpty());
        assertTrue(after.program().evaluation().isEmpty());
        assertTrue(after.runSection().isEmpty());
        var oldSource = authored(before);
        var newSource = authored(after);
        assertGather(newSource, "activation", "1");
        assertEquals(List.of(namedUse(newSource, "backbone").anchor().orElseThrow().result()),
                new AuthoredPorts(newSource.graph()).inputs(namedUse(newSource, "activation")));
        assertEquals(Shape.of(2, 3, width), namedUse(newSource, "head").layer().outputs().getFirst().shape());
        for (var name : List.of("backbone", "activation", "selected"))
            assertEquals(namedUse(oldSource, name).useId(), namedUse(newSource, name).useId());
        assertNotEquals(namedUse(oldSource, "head").useId(), namedUse(newSource, "head").useId());
        var independent = authoredClassifier(1, width, seed).initialState();
        assertEquals(independent.schema(), after.state().schema());
        UUID owner = newSource.stateSlots().get("head/weight").ownerId();
        assertNotEquals(oldSource.stateSlots().get("head/weight").ownerId(), owner);
        assertNotEquals(newSource.stateSlots().get("encoder/weight").ownerId(), owner);
        for (var name : List.of("weight", "bias")) {
            var encoderSlot = "encoder/" + name;
            assertEquals(oldSource.stateSlots().get(encoderSlot), newSource.stateSlots().get(encoderSlot));
            assertSlot(before.state(), after.state(), encoderSlot);
            var headSlot = "head/" + name;
            assertEquals(owner, newSource.stateSlots().get(headSlot).ownerId());
            assertSlot(independent, after.state(), headSlot);
            if (width == 10) assertTrue(before.state().data(headSlot).mismatch(after.state().data(headSlot)) >= 0, headSlot);
        }
        return owner;
    }

    private static float[] predict(Execution execution, ModelArtifact artifact, List<HostValue> input, Shape shape) {
        try (var session = execution.load(artifact).compileInference()) {
            var output = session.run(input).getFirst();
            assertEquals(shape, output.descriptor().shape());
            return output.toFloatArray();
        }
    }

    private static byte[] diagonal(int rows, int columns, float scale) {
        var matrix = new float[rows * columns];
        for (int row = 0; row < rows; row++) matrix[row * (columns + 1)] = scale;
        return HostValue.floats(Shape.of(rows, columns), matrix).toByteArray();
    }

    private static byte[] uniformBias(int width, float bias) {
        var values = new float[width];
        Arrays.fill(values, bias);
        return HostValue.floats(Shape.of(width), values).toByteArray();
    }

    private static float[] axisZeroReference(float[] data, long[] ids, boolean activate) {
        var result = new float[ids.length * 8 * 10];
        int i = 0;
        for (long batch : ids)
            for (int time = 0; time < 8; time++)
                for (int feature = 0; feature < 10; feature++) {
                    double encoded = .75 * data[((int) batch * 8 + time) * 128 + feature] + .125;
                    if (activate) {
                        // erf(z) from its convergent series, independent of the graph/backend lowering.
                        double z = encoded / Math.sqrt(2);
                        double term = z, sum = z;
                        for (int n = 1; n <= 14; n++) {
                            term *= -z * z / n;
                            sum += term / (2 * n + 1);
                        }
                        encoded *= .5 * (1 + 2 * sum / Math.sqrt(Math.PI));
                    }
                    result[i++] = (float) (.5 * encoded - .0625);
                }
        return result;
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void boundedAuthoredCanvasKeepsTheExactGatherInputs(boolean anchored, @TempDir Path temp) throws Exception {
        var builder = Model.builder().input(DataType.FLOAT32, 1, 1, 1);
        for (int i = 0; i < 300; i++) {
            if (anchored) builder.relu();
            else builder.maxPool1d(1);
        }
        var built = builder.named("selected").gather("ids", 0)
                .input("ids", new TensorDescriptor(DataType.INT64, Shape.of(1))).build();
        var model = anchored ? built : withHistoricalMaxPool1dUses(built);
        var source = model.source().orElseThrow();
        var ir = source.graph();
        var gather = use(source.structure(), "selected").orElseThrow();
        var result = gather.anchor().orElseThrow().result();
        var producer = ir.nodes().stream().filter(node -> node.outputs().contains(result)).findFirst().orElseThrow();
        String previousValue = "Graph value #" + producer.inputs().getFirst().value();
        var path = temp.resolve("large-scope.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                if (anchored) {
                    var focus = control(editor.view(), JComboBox.class, "Authored use");
                    for (int i = 0; i < focus.getItemCount(); i++)
                        if (focus.getItemAt(i).toString().equals("selected")) focus.setSelectedIndex(i);
                }
                var canvas = canvas(editor);
                var displayed = displayedUse(canvas, opened, source.structure(), "selected");
                assertEquals(previousValue, canvas.sourceOf(displayed, 0).node().name());
                button(canvas, "selected").doClick(0);
                assertEquals(List.of("Data · FLOAT32 Shape[1, 1, 1]", "← " + previousValue,
                        "Indices · INT64 Shape[1]", "← ids", "Output 1 · FLOAT32 Shape[1, 1, 1]"), labels(editor.connections));
            } finally { editor.close(); }
        });
    }

    @Test void editsAGatherNdBatchWithoutLosingItsNamedIndices(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var ids = new TensorDescriptor(DataType.INT64, Shape.of(2, 1));
        var model = Model.builder().inputExact(input).input("ids", ids).named("take").gatherNd("ids", 1).build();
        var original = temp.resolve("gather-nd.synmodel");
        var revised = temp.resolve("gather-nd-unbatched.synmodel");
        Artifacts.save(original, ModelPreparation.inference(model, model.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(original, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(original, opened, () -> {});
            try {
                button(canvas(editor), "take").doClick(0);
                assertTrue(labels(editor.connections).contains("← ids"));
                control(editor.parameters, JTextField.class, "Batch dimensions").setText("0");
                button(editor.parameters, "Apply batch dimensions").doClick(0);
                assertTrue(labels(editor.connections).contains("← ids"));
                assertDoesNotThrow(() -> editor.save(revised));
            } finally { editor.close(); }
        });
        var result = ModelRevision.open(Artifacts.load(revised)).authoredSource().orElseThrow();
        var take = namedUse(result, "take");
        assertEquals(List.of(input), take.layer().outputs());
        assertEquals("0", take.attributes().get("batchDimensions"));
        var index = result.inputs().stream().filter(port -> port.name().equals("ids")).findFirst().orElseThrow();
        assertEquals(result.graph().inputs().get(index.graphInputIndex()), new AuthoredPorts(result.graph()).inputs(take).getLast());
    }

    @Test void focusedRootInputEditsThePublicSignatureWithoutDrawingTheWholeGraph(@TempDir Path temp) throws Exception {
        var index = new TensorDescriptor(DataType.INT64, Shape.of(1));
        var builder = Model.builder().input(DataType.FLOAT32, 1, 3).input("indices", index)
                .named("entry").linear(2);
        for (int i = 0; i < 300; i++) builder.relu();
        var model = builder.gather("indices", -1).build();
        var path = temp.resolve("large-inputs.synmodel");
        var target = temp.resolve("large-inputs-edited.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                choose(control(editor.view(), JComboBox.class, "Authored use"), "entry");
                button(canvas(editor), "Input").doClick(0);
                control(editor.view(), JToggleButton.class, "Advanced shape").doClick(0);
                control(editor.view(), JTextField.class, "Input 1 shape").setText("1, 5");
                assertEquals("1", control(editor.view(), JTextField.class, "Input 2 shape").getText());
                button(editor.view(), "Apply input shapes").doClick(0);
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var program = Artifacts.load(target).program();
        assertEquals(List.of(new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 5))),
                new ValueType.Tensor(index)), program.inputTypes());
        assertEquals(opened.artifact().program().inputNames(), program.inputNames());
    }

    @Test void opensModelInputsBehindAnImplicitCastInLargeRootFocus(@TempDir Path temp) throws Exception {
        var builder = Model.builder().input(DataType.BFLOAT16, 1, 3).precision(PrecisionPolicy.FLOAT32);
        for (int i = 0; i < 300; i++) builder.relu();
        var model = builder.build();
        var path = temp.resolve("mixed-large-inputs.synmodel");
        var target = temp.resolve("mixed-large-inputs-edited.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                button(editor.view(), "Model inputs").doClick(0);
                control(editor.view(), JTextField.class, "Feature count").setText("5");
                button(editor.view(), "Apply input shapes").doClick(0);
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var program = Artifacts.load(target).program();
        assertEquals(List.of(new ValueType.Tensor(new TensorDescriptor(DataType.BFLOAT16, Shape.of(1, 5)))),
                program.inputTypes());
        assertEquals(List.of(new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 5)))),
                program.outputTypes());
    }

    @Test void reconnectsBetweenAuthoredUsesInDifferentLargeScopeViews(@TempDir Path temp) throws Exception {
        var builder = Model.builder().input(DataType.FLOAT32, 1, 1);
        for (int i = 0; i < 300; i++) builder.relu();
        var model = builder.named("a").identity().named("b").identity().named("c").identity().build();
        var source = model.source().orElseThrow();
        var upstream = namedUse(source, "a").anchor().orElseThrow().result();
        var originalInput = namedUse(source, "b").anchor().orElseThrow().result();
        var path = temp.resolve("reconnect-large-scope.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                choose(control(editor.view(), JComboBox.class, "Authored use"), "c");
                button(canvas(editor), "c").doClick(0);
                assertTrue(labels(editor.connections).contains("← Graph value #" + originalInput.value()));
                choose(control(editor.connections, JComboBox.class, "Source for Input 1"), "a");
                button(editor.connections, "Connect Input 1").doClick(0);
                assertTrue(labels(editor.connections).contains("← Graph value #" + upstream.value()));
                assertTrue(editor.needsSave());
            } finally { editor.close(); }
        });
    }

    @Test void focusedSourceChooserCannotConnectPendingCatalogResults(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var entry = Model.builder().inputExact(input).named("entry").identity().build();
        var pipeline = Model.builder().inputExact(input);
        for (int i = 0; i < 256; i++) pipeline.relu();
        var tail = Model.builder().inputExact(input).named("tail").identity().build();
        var artifact = ModelRevision.createNative(List.of(input), PrecisionPolicy.FLOAT32)
                .withBlockAtPublication(0, "entry", entry, 0, List.of())
                .withBlockAtPublication(0, "pipeline", pipeline.build(), 0, List.of())
                .withBlockAtPublication(0, "tail", tail, 0, List.of()).build(true).artifact();
        var path = temp.resolve("focused-wired.synmodel");
        var saved = temp.resolve("focused-wired-connected.synmodel");
        Artifacts.save(path, artifact);
        var opened = ModelFixtures.load(path);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                choose(control(editor.view(), JComboBox.class, "Authored use"), "tail");
                var original = control(editor.connections, JComboBox.class, "Source for Input 1");
                var retained = original.getSelectedItem().toString();

                choose(control(editor.view(), JComboBox.class, "Authored use"), "entry");
                var catalog = layoutCatalog(editor, "relu");
                dragCatalogToBlankCanvas(catalog, ModelLayerCatalog.RELU, canvas(editor));
                assertTrue(editor.status.getText().startsWith("Disconnected input: relu-1."), editor.status::getText);

                choose(control(editor.view(), JComboBox.class, "Authored use"), "tail");
                var choices = control(editor.connections, JComboBox.class, "Source for Input 1");
                assertEquals(retained, choices.getSelectedItem().toString());
                assertEquals(java.util.stream.IntStream.range(0, original.getItemCount()).mapToObj(original::getItemAt)
                                .map(Object::toString).toList(),
                        java.util.stream.IntStream.range(0, choices.getItemCount()).mapToObj(choices::getItemAt)
                                .map(Object::toString).toList());

                choose(control(editor.view(), JComboBox.class, "Authored use"), "relu-1");
                var inlet = control(editor.connections, JComboBox.class, "Source for Input 1");
                assertNull(inlet.getSelectedItem());
                choose(inlet, "entry");
                button(editor.connections, "Connect Input 1").doClick(0);

                choose(control(editor.view(), JComboBox.class, "Authored use"), "tail");
                choose(control(editor.connections, JComboBox.class, "Source for Input 1"), "relu-1");
                button(editor.connections, "Connect Input 1").doClick(0);
                assertDoesNotThrow(() -> editor.save(saved));
            } finally { editor.close(); }
        });

        var reopened = authored(Artifacts.load(saved));
        var ports = new AuthoredPorts(reopened.graph());
        var relu = namedUse(reopened, "relu-1");
        assertEquals(List.of(namedUse(reopened, "entry").anchor().orElseThrow().result()),
                AuthoredRegion.explicitOperands(relu, ports));
        assertEquals(List.of(relu.anchor().orElseThrow().result()),
                AuthoredRegion.explicitOperands(namedUse(reopened, "tail"), ports));
    }

    @Test void reconnectsToAnAnonymousSourceFromAnotherLargeScopeView(@TempDir Path temp) throws Exception {
        var builder = Model.builder().input(DataType.FLOAT32, 1, 1, 1);
        for (int i = 0; i < 300; i++) builder.relu();
        var model = withHistoricalMaxPool1dUses(builder.maxPool1d(1).named("a").gelu().named("b").identity().build());
        var source = model.source().orElseThrow();
        var selected = new AuthoredPorts(source.graph()).inputs(namedUse(source, "a")).getFirst();
        var label = "Graph value #" + selected.value();
        var path = temp.resolve("anonymous-source.synmodel");
        var saved = temp.resolve("anonymous-source-edited.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                choose(control(editor.view(), JComboBox.class, "Authored use"), "a");
                assertTrue(labels(editor.connections).contains("← " + label));
                choose(control(editor.view(), JComboBox.class, "Authored use"), "b");
                choose(control(editor.connections, JComboBox.class, "Source for Input 1"), label);
                button(editor.connections, "Connect Input 1").doClick(0);
                assertDoesNotThrow(() -> editor.save(saved));
            } finally { editor.close(); }
        });
        var reopened = ModelRevision.open(Artifacts.load(saved)).authoredSource().orElseThrow();
        assertEquals(List.of(selected), new AuthoredPorts(reopened.graph()).inputs(namedUse(reopened, "b")));
    }

    static Model withHistoricalMaxPool1dUses(Model model) {
        // Historical windows were inspectable but had no authored references into the graph.
        var source = model.source().orElseThrow();
        var root = source.structure();
        var children = root.children().stream().map(child -> child.layer().kind().equals("MaxPool1d")
                ? new ModelStructure(child.layer(), List.of(), child.attributes()) : child).toList();
        var historical = new ModelStructure(root.layer(), children, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        return Model.fromSource(new Model.Source(source.computation(), historical, source.precision(),
                source.inputs(), source.outputNames(), source.modeInputIndex(), source.stateSlots()), model.initialState());
    }

    @Test void reconnectsTheLastInletOfAWideConcatWithoutLosingItsInspector(@TempDir Path temp) throws Exception {
        var fork = Model.builder().input(DataType.FLOAT32, 1).fork("wide");
        for (int i = 0; i < 300; i++) {
            double coefficient = .002 * (i + 1);
            fork.branch("branch-" + i, branch -> branch.named("slope").leakyRelu(coefficient));
        }
        var model = fork.concat(0).build();
        var source = model.source().orElseThrow();
        var merge = namedUse(source, "wide/merge");
        var original = new AuthoredPorts(source.graph()).inputs(merge);
        var path = temp.resolve("wide-concat.synmodel");
        var edited = temp.resolve("wide-concat-edited.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                choose(control(editor.view(), JComboBox.class, "Authored use"), "wide/merge");
                choose(control(editor.view(), JComboBox.class, "Focused input"), "Input 300");
                assertEquals("Concat · Input 300 · FLOAT32 Shape[1]", control(canvas(editor), javax.swing.JComponent.class,
                        "Concat · Input 300").getToolTipText());
                assertTrue(labels(editor.connections).contains("← Graph value #" + original.getLast().value()));
                choose(control(editor.connections, JComboBox.class, "Source for Input 300"), source.inputs().getFirst().name());
                button(editor.connections, "Connect Input 300").doClick(0);
                assertDoesNotThrow(() -> editor.save(edited));
            } finally { editor.close(); }
        });
        var reopened = ModelRevision.open(Artifacts.load(edited)).authoredSource().orElseThrow();
        var expected = new java.util.ArrayList<>(original);
        expected.set(299, source.graph().inputs().getFirst());
        assertEquals(expected, new AuthoredPorts(reopened.graph()).inputs(namedUse(reopened, "wide/merge")));
    }

    @Test void selectsOnePublicationOfAThreeHundredPortRepeat(@TempDir Path temp) throws Exception {
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var step = Model.define(PrecisionPolicy.FLOAT32, java.util.Collections.nCopies(300, descriptor),
                new StateSchema(List.of()), Map.of(), (inputs, state, mode) -> ForwardResult.of(inputs));
        var model = ControlFlow.repeat("skip", 0, step);
        var source = model.source().orElseThrow();
        var path = temp.resolve("wide-repeat.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                choose(control(editor.view(), JComboBox.class, "Authored use"), "skip/output/299");
                var canvas = canvas(editor);
                button(canvas, "skip/output/299").doClick(0);
                assertTrue(labels(editor.connections).contains("← " + source.inputs().getLast().name()));
                button(canvas, "Output").doClick(0);
                assertEquals(List.of(source.outputNames().getLast() + " · FLOAT32 Shape[]", "← skip/output/299"),
                        labels(editor.connections));
            } finally { editor.close(); }
        });
    }

    private static void choose(JComboBox<?> list, String title) {
        for (int i = 0; i < list.getItemCount(); i++) {
            if (!list.getItemAt(i).toString().equals(title)) continue;
            list.setSelectedIndex(i);
            return;
        }
        throw new AssertionError("Missing choice: " + title);
    }

    @Test void showsTheOriginalSequenceInputAndTheStepSliceOfASavedNonleadingScan(@TempDir Path temp) throws Exception {
        var slice = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var sequence = slice.withShape(Shape.of(2, 3));
        var step = Model.builder().inputExact(slice).named("emit").identity().build();
        var scan = ControlFlow.scan("sweep", step, 0, List.of(sequence), 1, true);
        var path = temp.resolve("scoped-scan.synmodel");
        Artifacts.save(path, ModelPreparation.inference(scan, scan.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        var root = authored(opened.artifact()).structure();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                var canvas = canvas(editor);
                var sweep = displayedUse(canvas, opened, root, "sweep");
                assertEquals("Input", canvas.sourceOf(sweep, 0).node().name());
                button(canvas, "sweep").doClick(0);
                assertTrue(labels(editor.connections).contains("Input 1 · FLOAT32 Shape[2, 3]"));
                var scopes = control(editor.view(), JComboBox.class, "Authored region");
                for (int i = 0; i < scopes.getItemCount(); i++)
                    if (scopes.getItemAt(i).toString().endsWith("body")) scopes.setSelectedIndex(i);
                canvas = canvas(editor);
                var emit = displayedUse(canvas, opened, root, "sweep/step/emit");
                assertEquals(0, canvas.sourceOf(emit, 0).index());
                button(canvas, emit.name()).doClick(0);
                assertTrue(labels(editor.connections).containsAll(List.of("Input 1 · FLOAT32 Shape[2]", "← Formal 1")));
            } finally { editor.close(); }
        });
    }

    @Test void reconnectsALoopBodyWithoutChangingItsConditionRegion(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var body = Model.builder().inputExact(input).input("invariant", input).named("next").identity().build();
        var loop = ControlFlow.whileLoop("loop", 1, data -> Tensor.scalar(ScalarValue.bool(false)), body);
        var original = temp.resolve("scoped-loop.synmodel");
        var revised = temp.resolve("edited-loop.synmodel");
        Artifacts.save(original, ModelPreparation.inference(loop, loop.initialState()));
        var opened = (ModelEditor.Loaded) ModelEditor.readSource(original, false);
        var source = authored(opened.artifact());
        var root = source.structure();
        var step = namedUse(source, "loop/body/next");
        var anchor = step.anchor().orElseThrow();
        var before = assertInstanceOf(GraphOperation.While.class,
                source.graph().node(anchor.region().getFirst().enclosingNode()).operation());
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(original, opened, () -> {});
            try {
                var scopes = control(editor.view(), JComboBox.class, "Authored region");
                for (int i = 0; i < scopes.getItemCount(); i++)
                    if (scopes.getItemAt(i).toString().endsWith("body")) scopes.setSelectedIndex(i);
                var canvas = canvas(editor);
                var next = displayedUse(canvas, opened, root, step.layer().name());
                assertEquals(0, canvas.sourceOf(next, 0).index());
                button(canvas, "Input · Output 2").doClick(0);
                button(canvas, "next · Input 1").doClick(0);
                assertTrue(labels(editor.connections).contains("← Formal 2"));
                assertDoesNotThrow(() -> editor.save(revised));
            } finally { editor.close(); }
        });

        var reopened = authored(Artifacts.load(revised));
        var afterStep = namedUse(reopened, "loop/body/next");
        assertEquals(step.useId(), afterStep.useId());
        var after = assertInstanceOf(GraphOperation.While.class,
                reopened.graph().node(afterStep.anchor().orElseThrow().region().getFirst().enclosingNode()).operation());
        assertEquals(before.condition(), after.condition());
        assertEquals(List.of(after.body().graph().inputs().get(1)), new AuthoredPorts(after.body().graph()).inputs(afterStep));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void switchesToSavedIfRegionWithoutLeavingThePreviousCanvasInteractive(boolean oversizedRoot, @TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 4).named("drop").dropout(.5).build();
        var source = model.source().orElseThrow();
        var root = source.structure();
        var enclosing = root.children().getFirst().anchor().orElseThrow().result();
        var conditional = source.graph().nodes().stream().filter(node -> node.outputs().contains(enclosing)).findFirst().orElseThrow();
        var yes = ((GraphOperation.If) conditional.operation()).whenTrue();
        var draw = yes.graph().nodes().stream().filter(node -> node.outputs().contains(yes.results().getFirst()))
                .findFirst().orElseThrow();
        var inner = new ModelStructure(new LayerInfo("draw", "Dropout", draw.inputs().stream()
                .map(id -> yes.graph().value(id).descriptor()).toList(), List.of(model.outputDescriptor()), List.of()),
                List.of(), Map.of(), Optional.of(UUID.randomUUID()), List.of(), Optional.of(new ModelStructure.Anchor(
                        List.of(new ModelStructure.RegionStep(conditional.id(), "whenTrue")), draw.outputs().getFirst())));
        var outer = root.children().getFirst();
        var children = new java.util.ArrayList<>(List.of(outer, inner));
        if (oversizedRoot) {
            for (int i = 0; i < 256; i++) {
                var layer = outer.layer();
                children.add(new ModelStructure(new LayerInfo("use-" + i, layer.kind(), layer.inputs(), layer.outputs(),
                        layer.stateNames()), List.of(), outer.attributes(), Optional.of(UUID.randomUUID()),
                        outer.stateUses(), outer.anchor()));
            }
        }
        var withBranchUse = new ModelStructure(root.layer(), children, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var described = Model.fromSource(new Model.Source(source.computation(), withBranchUse, source.precision(),
                source.inputs(), source.outputNames(), source.modeInputIndex(), source.stateSlots()), model.initialState());
        var path = temp.resolve("authored-branch.synmodel");
        Artifacts.save(path, ModelPreparation.inference(described, described.initialState()));

        var opened = (ModelEditor.Loaded) ModelEditor.readSource(path, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, opened, () -> {});
            try {
                var selector = control(editor.view(), JComboBox.class, "Authored region");
                if (!oversizedRoot) {
                    button(canvas(editor), "drop").doClick(0);
                    assertTrue(labels(editor.connections).contains("← input"));
                }
                selector.setSelectedIndex(1);
                var canvas = canvas(editor);
                var displayed = displayedUse(canvas, opened, withBranchUse, "draw");
                assertEquals(0, canvas.sourceOf(displayed, 0).index());
                assertEquals(1, canvas.sourceOf(displayed, 1).index());
                button(canvas, "draw").doClick(0);
                assertTrue(labels(editor.connections).containsAll(List.of("← Formal 1", "← Formal 2")));
                assertFalse(editor.status.getText().contains("exceeds"), editor.status::getText);
                selector.setSelectedIndex(0);
                if (oversizedRoot) {
                    var focus = control(editor.view(), JComboBox.class, "Authored use");
                    focus.setSelectedIndex(focus.getItemCount() - 1);
                    button(canvas(editor), "use-255").doClick(0);
                    assertTrue(labels(editor.connections).contains("← input"));
                    assertFalse(labels(editor.connections).contains("← Formal 1"));
                    selector.setSelectedIndex(1);
                    button(canvas(editor), "draw").doClick(0);
                    assertTrue(labels(editor.connections).contains("← Formal 2"));
                    assertFalse(editor.status.getText().contains("exceeds"), editor.status::getText);
                } else {
                    button(canvas(editor), "drop").doClick(0);
                    assertFalse(labels(editor.connections).contains("← Formal 1"));
                }
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
    }

    private static NetworkLayout.Node displayedUse(NetworkCanvas canvas, ModelEditor.Loaded opened,
                                                    ModelStructure original, String name) {
        var displayed = canvas.nodeFor(use(opened.revision().definition(), name).orElseThrow());
        var id = use(original, name).orElseThrow().useId().orElseThrow();
        assertEquals("use/" + id, NetworkCanvas.id(displayed));
        return displayed;
    }

    private static Optional<ModelStructure> use(ModelStructure scope, String name) {
        if (scope.layer().name().equals(name)) return Optional.of(scope);
        return scope.children().stream().flatMap(child -> use(child, name).stream()).findFirst();
    }

    private static List<String> labels(Component root) {
        return components(root).filter(JLabel.class::isInstance).map(JLabel.class::cast).map(JLabel::getText).toList();
    }

    @Test void rejectsStaleNativeSaveAfterStateOnlyReplacement(@TempDir Path temp) throws Exception {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2));
        var precision = PrecisionPolicy.FLOAT32;
        var linear = ModelLayerCatalog.LINEAR.nativeLayer("linear-1", input, precision);
        var revision = ModelRevision.createNative(List.of(input), precision);
        var defined = revision.withBlockAtPublication(0, "linear-1", linear, 0, List.of()).build(false).artifact();
        var path = temp.resolve("editable.synmodel");
        Artifacts.save(path, defined);
        var loaded = ModelFixtures.load(path);

        var zero = new LinkedHashMap<String, byte[]>();
        for (var entry : defined.state().schema().entries())
            zero.put(entry.name(), new byte[Math.toIntExact(entry.byteSize())]);
        var updated = new ModelArtifact(defined.program(), StateSnapshot.of(defined.state().schema(), zero));
        var newVersion = Artifacts.save(path, updated);
        var copy = temp.resolve("copy.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, loaded, () -> {});
            try {
                control(editor.view(), JToggleButton.class, "Arrange →").doClick(0);
                assertThrows(IOException.class, () -> editor.save(path));
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(copy));
            } finally { editor.close(); }
        });
        assertEquals(newVersion, Artifacts.versionToken(path));
        var originalState = Artifacts.load(copy).state();
        for (var entry : defined.state().schema().entries())
            assertEquals(-1L, defined.state().data(entry.name()).mismatch(originalState.data(entry.name())), entry.name());
    }

    @Test void saveAsDoesNotForgetTheOriginalVersionWhenOnlyValidationAdvances(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("head").linear(1).build();
        var target = model.outputDescriptor();
        var trained = ModelPreparation.training(model, model.initialState(), new ModelPreparation.Objective(0, target,
                (prediction, expected) -> prediction.sub(expected).abs().mean(), Map.of()),
                Optional.of(new ModelPreparation.Evaluation(0, target, Map.of("error",
                        (prediction, expected) -> MetricValue.mean(prediction.sub(expected).abs())))),
                new Sgd(.05), false, Optional.empty());
        var original = temp.resolve("validation.synmodel");
        var renamed = temp.resolve("renamed.synmodel");
        RunFiles.save(original, validationAt(trained, 0));
        var copy = Files.createLink(temp.resolve("copy.synmodel"), original);
        var opened = ModelEditor.readSource(original, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(original, opened, () -> {});
            try {
                assertDoesNotThrow(() -> editor.save(copy));
                assertDoesNotThrow(() -> RunFiles.save(original, validationAt(trained, 1)));
                button(canvas(editor), "head").doClick(0);
                control(editor.parameters, JTextField.class, "Use name").setText("output");
                button(editor.parameters, "Rename use").doClick(0);
                var newer = assertDoesNotThrow(() -> Artifacts.versionToken(original));
                var conflict = assertThrows(IOException.class, () -> editor.save(original));
                assertTrue(conflict.getMessage().contains("save as a different file"), conflict::getMessage);
                assertEquals(newer, assertDoesNotThrow(() -> Artifacts.versionToken(original)));
                assertDoesNotThrow(() -> editor.save(renamed));
            } finally { editor.close(); }
        });
        var latest = RunFiles.load(original);
        var derived = RunFiles.load(renamed);
        assertEquals(1, latest.validationSource().orElseThrow().position());
        assertEquals(0, derived.validationSource().orElseThrow().position());
        assertSnapshot(latest.model().state(), derived.model().state());
        assertNotEquals(authored(latest.model()).structure(), authored(derived.model()).structure());
    }

    private static RunCheckpoint validationAt(ModelArtifact model, long position) {
        var observed = new MetricProgress(position, List.of(new MetricTotal("error", position, position)));
        var metrics = new RunMetrics(RunStage.VALIDATION, new MetricProgress(1, List.of()),
                Optional.of(new ValidationProgress(position, 2, 2, position, 0, observed)), Optional.empty(),
                Optional.empty(), Optional.empty(), Optional.empty(), Optional.empty(), List.of());
        return new RunCheckpoint(model, RunOptions.epochs(2), new BatchSourceState("train", "data", 0, 1, new byte[0]),
                new RunProgress(1, 1, 0, OptionalDouble.of(1), 1, 1), metrics,
                Optional.of(new BatchSourceState("validation", "data", 0, position, new byte[0])));
    }

    @Test void renamingAnOrdinaryRunOpenedAtItsBestPathDoesNotLoseItsVersionOnResume(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("head").linear(1).build();
        var prepared = monitoredTraining(model);
        var best = temp.resolve("best.synmodel");
        var copy = temp.resolve("renamed.synmodel");
        var batches = temp.resolve("batches.synbatches");
        writeMonitoredBatch(model, batches);
        var options = RunOptions.epochs(1).monitor(ValidationMonitor.minimize("loss").saveBest(best));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            try (var train = BatchFiles.open(batches); var valid = BatchFiles.open(batches);
                 var runner = TrainingRunner.create(runtime, prepared, train, valid, options, new RunTrace())) {
                runner.configuration(Map.of("training.data", "@/batches.synbatches"), best);
                RunFiles.save(best, runner.checkpoint());
            }
            var opening = ModelEditor.readSource(best, false);
            var unmarked = RunFiles.load(best);
            assertFalse(unmarked.publishedBest());
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(best, opening, () -> {});
                try {
                    button(canvas(editor), "head").doClick(0);
                    control(editor.parameters, JTextField.class, "Use name").setText("projection");
                    button(editor.parameters, "Rename use").doClick(0);
                    assertDoesNotThrow(() -> editor.save(copy));
                } finally { editor.close(); }
            });
            var contender = RunFiles.load(copy);
            var expectedBest = Artifacts.versionToken(best);
            assertEquals(expectedBest, contender.bestDestinationVersion().orElseThrow());
            assertEquals("projection", authored(contender.model()).structure().children().getFirst().layer().name());

            var physicalCopy = Files.copy(best, temp.resolve("physical-copy.synmodel"));
            var openedCopy = ModelFile.read(physicalCopy, false);
            for (int i = 0; i < 2; i++) {
                var unchanged = ModelFile.forSaveAs(openedCopy.model(), openedCopy.checkpoint(), openedCopy.origin(), physicalCopy);
                assertEquals(expectedBest, ModelFile.publish(physicalCopy, openedCopy.origin().version(), physicalCopy, unchanged));
            }
            var copySource = ModelEditor.readSource(physicalCopy, false);
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(physicalCopy, copySource, () -> {});
                try {
                    for (int i = 0; i < 2; i++) {
                        assertDoesNotThrow(() -> editor.save(physicalCopy));
                        assertEquals(expectedBest, assertDoesNotThrow(() -> Artifacts.versionToken(physicalCopy)));
                    }
                } finally { editor.close(); }
            });
            var edited = ModelProperties.update(openedCopy.model(), props -> props.put("label", "edited"));
            var editedCopy = ModelFile.forSaveAs(edited, openedCopy.checkpoint(), openedCopy.origin(), physicalCopy);
            var viaOrigin = ModelFile.forSaveAs(edited, openedCopy.origin(), physicalCopy);
            assertArrayEquals(editedCopy.runSection().orElseThrow().bytes(), viaOrigin.runSection().orElseThrow().bytes());
            Artifacts.replace(physicalCopy, openedCopy.origin().version(), editedCopy);
            assertNotEquals(expectedBest, Artifacts.versionToken(physicalCopy));
            assertEquals(expectedBest, RunFiles.load(physicalCopy).bestDestinationVersion().orElseThrow());

            var alias = Files.createLink(temp.resolve("alias.synmodel"), best);
            var aliasOpening = ModelEditor.readSource(alias, false);
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(alias, aliasOpening, () -> {});
                try {
                    String selected = "head";
                    for (String name : List.of("first", "second")) {
                        button(canvas(editor), selected).doClick(0);
                        control(editor.parameters, JTextField.class, "Use name").setText(name);
                        button(editor.parameters, "Rename use").doClick(0);
                        assertDoesNotThrow(() -> editor.save(alias));
                        var saved = assertDoesNotThrow(() -> RunFiles.load(alias));
                        assertEquals(expectedBest, saved.bestDestinationVersion().orElseThrow());
                        assertEquals(name, authored(saved.model()).structure().children().getFirst().layer().name());
                        selected = name;
                    }
                } finally { editor.close(); }
            });
            assertFalse(Files.isSameFile(best, alias));
            try (var train = BatchFiles.open(batches); var valid = BatchFiles.open(batches);
                 var runner = TrainingRunner.resume(runtime, unmarked, train, valid, new RunTrace())) {
                runner.run();
            }
            var winner = Artifacts.versionToken(best);
            assertTrue(RunFiles.load(best).publishedBest());
            for (var copyToResume : List.of(contender, RunFiles.load(alias), RunFiles.load(physicalCopy))) {
                try (var train = BatchFiles.open(batches); var valid = BatchFiles.open(batches);
                     var runner = TrainingRunner.resume(runtime, copyToResume, train, valid, new RunTrace())) {
                    var conflict = assertThrows(IOException.class, runner::run);
                    assertTrue(conflict.getMessage().contains("changed on disk"), conflict::getMessage);
                }
                assertEquals(winner, Artifacts.versionToken(best));
            }
        }
    }

    private static ModelArtifact monitoredTraining(Model model) {
        var target = model.outputDescriptor();
        return ModelPreparation.training(model, model.initialState(), new ModelPreparation.Objective(0, target,
                (prediction, expected) -> {
                    var error = prediction.sub(expected);
                    return error.mul(error).mean();
                }, Map.of()),
                Optional.of(new ModelPreparation.Evaluation(0, target, Map.of("loss", (prediction, expected) -> {
                    var error = prediction.sub(expected);
                    return MetricValue.mean(error.mul(error));
                }))),
                new Sgd(.05), false, Optional.empty());
    }

    private static void writeMonitoredBatch(Model model, Path batches) throws IOException {
        BatchFiles.save(batches, List.of(new TrainingBatch(List.of(HostValue.floats(Shape.of(1, 2), 1, 2),
                HostValue.floats(model.outputDescriptor().shape(), 4)), 1)));
    }

    @Test void editedBestCopiesKeepTheMonitoredVersionAndDeletedRunsCanStillBeCopied(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).named("head").linear(1).build();
        var prepared = monitoredTraining(model);
        var best = temp.resolve("best.synmodel");
        var original = temp.resolve("run.synmodel");
        var batches = temp.resolve("batches.synbatches");
        writeMonitoredBatch(model, batches);
        var monitor = ValidationMonitor.minimize("loss").saveBest(best);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var train = BatchFiles.open(batches); var valid = BatchFiles.open(batches);
             var runner = TrainingRunner.create(runtime, prepared, train, valid,
                     RunOptions.epochs(1).monitor(monitor), new RunTrace())) {
            runner.configuration(Map.of("training.data", "@/batches.synbatches"), best).run();
            RunFiles.save(original, runner.checkpoint());
        }
        var bestVersion = Artifacts.versionToken(best);
        var bestSource = ModelEditor.readSource(best, false);
        var cleanCopy = temp.resolve("clean-best.synmodel");
        var refreshedCopy = temp.resolve("refreshed-best.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(best, bestSource, () -> {});
            try { assertDoesNotThrow(() -> editor.save(cleanCopy)); }
            finally { editor.close(); }
        });
        assertEquals(-1L, Files.mismatch(best, cleanCopy));
        var copySource = ModelEditor.readSource(cleanCopy, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(cleanCopy, copySource, () -> {});
            try {
                var forbidden = assertThrows(IOException.class, () -> editor.save(best));
                assertTrue(forbidden.getMessage().contains("cannot replace the monitored file"), forbidden::getMessage);
                control(editor.view(), JToggleButton.class, "Arrange →").doClick(0);
                assertDoesNotThrow(() -> editor.save(cleanCopy));
                assertEquals(bestVersion, assertDoesNotThrow(() -> RunFiles.load(cleanCopy)).bestDestinationVersion().orElseThrow());
                button(canvas(editor), "head").doClick(0);
                control(editor.parameters, JTextField.class, "Use name").setText("projection");
                button(editor.parameters, "Rename use").doClick(0);
                assertDoesNotThrow(() -> editor.save(cleanCopy));
                assertEquals(bestVersion, assertDoesNotThrow(() -> RunFiles.load(cleanCopy)).bestDestinationVersion().orElseThrow());
            } finally { editor.close(); }
            var bestEditor = new ModelEditor(best, bestSource, () -> {});
            try {
                control(bestEditor.view(), JToggleButton.class, "Arrange →").doClick(0);
                assertDoesNotThrow(() -> bestEditor.save(best));
                assertDoesNotThrow(() -> bestEditor.save(refreshedCopy));
            } finally { bestEditor.close(); }
        });
        var newBestVersion = Artifacts.versionToken(best);
        assertNotEquals(bestVersion, newBestVersion);
        var resumed = RunFiles.load(refreshedCopy);
        assertEquals(newBestVersion, resumed.bestDestinationVersion().orElseThrow());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var train = BatchFiles.open(batches); var valid = BatchFiles.open(batches);
             var runner = TrainingRunner.resume(runtime, resumed.withOptions(RunOptions.epochs(2).monitor(monitor)), train, valid, new RunTrace())) {
            runner.run();
        }
        assertEquals(1, RunFiles.load(best).metrics().monitor().orElseThrow().bestEpoch().orElseThrow());
        var latestBestVersion = Artifacts.versionToken(best);
        var editedCopy = ModelEditor.readSource(cleanCopy, false);
        var derivedFile = temp.resolve("derived.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(cleanCopy, editedCopy, () -> {});
            try {
                var forbidden = assertThrows(IOException.class, () -> editor.save(best));
                assertTrue(forbidden.getMessage().contains("cannot replace the monitored file"), forbidden::getMessage);
                button(canvas(editor), "projection").doClick(0);
                control(editor.parameters, JTextField.class, "New output features").setText("3");
                button(editor.parameters, "Replace Linear head").doClick(0);
                assertTrue(editor.status.getText().contains("2 initialized"), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(derivedFile));
            } finally { editor.close(); }
        });
        assertEquals(latestBestVersion, Artifacts.versionToken(best));
        assertTrue(Artifacts.load(derivedFile).runSection().isEmpty());

        var intermediate = Files.createSymbolicLink(temp.resolve("intermediate.synmodel"), best);
        var monitoredLink = Files.createSymbolicLink(temp.resolve("monitored-link.synmodel"), intermediate);
        var separateEntry = Files.createLink(temp.resolve("hard-link.synmodel"), best);
        var linkedRun = temp.resolve("linked-run.synmodel");
        RunFiles.save(linkedRun, RunFiles.load(original).withOptions(RunOptions.epochs(1).monitor(monitor.saveBest(monitoredLink))));
        var linkedOpening = ModelEditor.readSource(linkedRun, false);
        var resolved = monitoredLink.toRealPath();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(linkedRun, linkedOpening, () -> {});
            try {
                var middle = assertThrows(IOException.class, () -> editor.save(intermediate));
                assertTrue(middle.getMessage().contains("cannot replace the monitored file"), middle::getMessage);
                var refused = assertThrows(IOException.class, () -> editor.save(resolved));
                assertTrue(refused.getMessage().contains("cannot replace the monitored file"), refused::getMessage);
                button(canvas(editor), "head").doClick(0);
                control(editor.parameters, JTextField.class, "New output features").setText("3");
                button(editor.parameters, "Replace Linear head").doClick(0);
                assertDoesNotThrow(() -> editor.save(separateEntry));
                assertDoesNotThrow(() -> editor.save(best));
            } finally { editor.close(); }
        });
        assertNotEquals(latestBestVersion, Artifacts.versionToken(monitoredLink));
        for (var file : List.of(separateEntry, best)) {
            var replaced = Artifacts.load(file);
            assertTrue(replaced.runSection().isEmpty());
            assertEquals(3L, authored(replaced).structure().layer().outputs().getFirst().shape().toLongArray()[1]);
        }

        var opening = ModelEditor.readSource(original, false);
        var elsewhere = Files.createDirectory(temp.resolve("elsewhere")).resolve("recovered.synmodel");
        Files.delete(original);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(original, opening, () -> {});
            try {
                control(editor.view(), JToggleButton.class, "Arrange →").doClick(0);
                assertDoesNotThrow(() -> editor.save(elsewhere));
            } finally { editor.close(); }
        });
        var recovered = RunFiles.load(elsewhere);
        assertEquals(batches.toRealPath(), RunFiles.resolvePath(recovered.configuration(), "training.data", elsewhere));
        assertSnapshot(opening.artifact().state(), recovered.model().state());
    }

    @Test void preservesOpaqueRunBytesAndRebasesSaveAsWithoutOverwritingANewerRun(@TempDir Path temp) throws Exception {
        var definition = Model.builder().input(DataType.FLOAT32, 1, 2).linear(1).build();
        var objective = new ModelPreparation.Objective(0, definition.outputDescriptor(), (prediction, target) -> {
            var error = prediction.sub(target);
            return error.mul(error).mean();
        }, Map.of());
        var artifact = ModelPreparation.training(definition, definition.initialState(), objective, Optional.empty(),
                new Sgd(.125), false, Optional.empty());
        var run = new RunCheckpoint(artifact, RunOptions.epochs(2), new BatchSourceState("train", "data", 0, 0, new byte[0]),
                new RunProgress(0, 0, 0, OptionalDouble.empty(), 0, 0), RunMetrics.trainingOnly(), Optional.empty(),
                Map.of("training.data", "@/batches.synbatches"));
        var original = temp.resolve("source.synmodel");
        RunFiles.save(original, run);
        var loaded = ModelFixtures.load(original);
        var sameBase = temp.resolve("copy.synmodel");
        var differentBase = Files.createDirectory(temp.resolve("other")).resolve("copy.synmodel");
        try (var input = Files.newInputStream(original)) {
            var streamed = Artifacts.readFrom(input, Files.size(original), ArtifactLimits.defaults());
            var attemptedCopy = ModelFile.forSaveAs(streamed, null, differentBase);
            assertTrue(attemptedCopy.runSection().orElseThrow().directory().isEmpty());
            assertThrows(IOException.class, () -> Artifacts.save(differentBase, attemptedCopy));
            assertFalse(Files.exists(differentBase));
        }
        var detachedCopy = differentBase.resolveSibling("detached.synmodel");
        Artifacts.save(detachedCopy, ModelFile.forSaveAs(loaded.artifact(), null, detachedCopy));
        assertEquals(temp.toRealPath().resolve("batches.synbatches"),
                RunFiles.resolvePath(RunFiles.load(detachedCopy).configuration(), "training.data", detachedCopy));
        var latest = run.withConfiguration(Map.of("training.data", "@/later.synbatches"));
        RunFiles.save(original, latest);

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(original, loaded, () -> {});
            try {
                control(editor.view(), JToggleButton.class, "Arrange →").doClick(0);
                assertThrows(IOException.class, () -> editor.save(original));
                assertDoesNotThrow(() -> editor.save(sameBase));
                assertDoesNotThrow(() -> editor.save(differentBase));
            } finally { editor.close(); }
        });
        var copy = Artifacts.load(sameBase);
        assertArrayEquals(loaded.artifact().runSection().orElseThrow().bytes(), copy.runSection().orElseThrow().bytes());
        var reloaded = RunFiles.load(differentBase);
        assertEquals(temp.toRealPath().resolve("batches.synbatches"),
                RunFiles.resolvePath(reloaded.configuration(), "training.data", differentBase));
        assertEquals(run.source(), reloaded.source());
        assertEquals(run.progress(), reloaded.progress());
        assertEquals(run.metrics(), reloaded.metrics());
        assertEquals(latest.configuration(), RunFiles.load(original).configuration());
    }

    @Test void layerDetailsToggleKeepsTheCanvasAndSurvivesRelayout() throws Exception {
        var source = Path.of("examples/audio-classification/tone-classifier.synmodel");
        var loaded = ModelFixtures.load(source);
        var firstLayer = loaded.definition().children().getFirst().layer().name();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, loaded, () -> {});
            var canvas = canvas(editor);
            var layer = button(canvas, firstLayer);
            var toggle = control(editor.view(), JToggleButton.class, "Layer details");
            var positions = canvas.placements();
            assertTrue(toggle.isSelected());
            assertEquals("Linear · 12 → 8", layer.getAccessibleContext().getAccessibleDescription());

            toggle.doClick(0);
            assertEquals("Linear", layer.getAccessibleContext().getAccessibleDescription());
            assertTrue(layer.getToolTipText().contains("12 → 8"));
            assertSame(canvas, canvas(editor));
            assertEquals(positions, canvas.placements());
            assertFalse(editor.needsSave());

            control(editor.view(), JToggleButton.class, "Arrange →").doClick(0);
            var moved = button(canvas(editor), firstLayer);
            assertEquals("Linear", moved.getAccessibleContext().getAccessibleDescription());
            toggle.doClick(0);
            assertEquals("Linear · 12 → 8", moved.getAccessibleContext().getAccessibleDescription());
        });
    }

    @Test void inputInspectorCanResizeFeaturesAndSaveWithoutChangingTheBatchAxis(@TempDir Path temp) throws Exception {
        var source = Path.of("examples/audio-classification/tone-classifier.synmodel");
        var loaded = ModelFixtures.load(source);
        var bindingOnly = temp.resolve("tone-classifier-symbolic.synmodel");
        var target = temp.resolve("tone-classifier-16.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, loaded, () -> {});
            try {
                button(canvas(editor), "Input").doClick(0);
                var features = control(editor.view(), javax.swing.JComboBox.class, "Features");
                assertEquals(InputShapes.FeatureKind.FIXED, features.getSelectedItem());
                assertEquals("Dynamic", control(editor.view(), javax.swing.JComboBox.class, "Batch size").getSelectedItem());
                features.setSelectedItem(InputShapes.FeatureKind.SYMBOLIC);
                control(editor.view(), JTextField.class, "Symbol").setText("input_width");
                button(editor.view(), "Apply input shapes").doClick(0);
                assertTrue(editor.needsSave());

                button(editor.view(), "Undo").doClick(0);
                assertFalse(editor.needsSave());
                assertEquals(InputShapes.FeatureKind.FIXED,
                        control(editor.view(), javax.swing.JComboBox.class, "Features").getSelectedItem());
                button(editor.view(), "Redo").doClick(0);
                assertEquals(InputShapes.FeatureKind.SYMBOLIC,
                        control(editor.view(), javax.swing.JComboBox.class, "Features").getSelectedItem());
                assertEquals("input_width", control(editor.view(), JTextField.class, "Symbol").getText());
                assertDoesNotThrow(() -> editor.save(bindingOnly));

                control(editor.view(), JTextField.class, "Feature count").setText("16");
                button(editor.view(), "Apply input shapes").doClick(0);
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });
        var originalState = loaded.artifact().state();
        var bindingState = Artifacts.load(bindingOnly).state();
        assertEquals(originalState.schema().entries(), bindingState.schema().entries());
        for (var entry : originalState.schema().entries())
            assertEquals(-1L, originalState.data(entry.name()).mismatch(bindingState.data(entry.name())), entry.name());

        var resized = ModelFixtures.load(target);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(target, resized, () -> {});
            try {
                button(canvas(editor), "Input").doClick(0);
                assertEquals(InputShapes.FeatureKind.SYMBOLIC,
                        control(editor.view(), javax.swing.JComboBox.class, "Features").getSelectedItem());
                assertEquals("input_width", control(editor.view(), JTextField.class, "Symbol").getText());
                assertEquals("16", control(editor.view(), JTextField.class, "Feature count").getText());
                assertEquals("Dynamic", control(editor.view(), javax.swing.JComboBox.class, "Batch size").getSelectedItem());
            } finally { editor.close(); }
        });
        var input = resized.definition().layer().inputs().getFirst().shape();
        assertEquals("batch", input.dimension(0).dynamicSymbol().orElseThrow());
        assertEquals(16, input.dimension(1).staticSize().orElseThrow());
        assertTrue(resized.revision().authoredSource().isPresent());
        var previous = loaded.artifact().state().schema().entries();
        var updated = resized.artifact().state().schema().entries();
        assertEquals(previous.size(), updated.size());
        var resizedWeights = previous.stream().filter(entry -> entry.name().endsWith("/weight"))
                .filter(entry -> entry.descriptor().shape().elementCount() == 12 * 8).findFirst().orElseThrow();
        assertEquals(16 * 8, resized.artifact().state().schema().entries().stream()
                .filter(entry -> entry.name().equals(resizedWeights.name())).findFirst().orElseThrow().descriptor().shape().elementCount());
    }

    @Test void appliesWorkflowFeaturesToShippedToneAndKeepsTheDynamicBatch(@TempDir Path temp) throws Exception {
        var path = Path.of("examples/audio-classification/tone-classifier.synmodel");
        var loaded = ModelFixtures.load(path);
        var model = loaded.artifact();
        var target = temp.resolve("tone-16.synmodel");

        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, loaded, () -> {}, Map.of(
                    0, new ModelEditor.InputFeatures("Mel spectrogram", Shape.of(7, 16))));
            try {
                button(canvas(editor), "Input").doClick(0);
                assertEquals("Dynamic", control(editor.view(), javax.swing.JComboBox.class, "Batch size").getSelectedItem());
                var features = control(editor.view(), javax.swing.JComboBox.class, "Features");
                assertEquals(InputShapes.FeatureKind.FIXED, features.getSelectedItem(), "a wider input must be chosen explicitly");
                features.setSelectedItem(InputShapes.FeatureKind.WORKFLOW);
                button(editor.view(), "Apply input shapes").doClick(0);
                assertTrue(editor.needsSave());
                assertDoesNotThrow(() -> editor.save(target));
            } finally { editor.close(); }
        });

        var reopened = Artifacts.load(target);
        var before = model.program().source().orElseThrow();
        var after = reopened.program().source().orElseThrow();
        var shape = after.structure().layer().inputs().getFirst().shape();
        assertEquals(before.structure().layer().inputs().getFirst().shape().dimension(0), shape.dimension(0));
        assertEquals(16, shape.dimension(1).staticSize().orElseThrow());
        assertEquals(before.outputNames(), after.outputNames());
        assertEquals(before.structure().children().getFirst().useId(), after.structure().children().getFirst().useId());
        var resized = model.state().schema().entries().stream().filter(entry -> entry.name().endsWith("/weight"))
                .filter(entry -> entry.descriptor().shape().elementCount() == 12 * 8).findFirst().orElseThrow();
        assertEquals(16 * 8, reopened.state().schema().entry(resized.name()).descriptor().shape().elementCount());
        for (var entry : model.state().schema().entries())
            if (!entry.name().equals(resized.name()))
                assertEquals(-1L, model.state().data(entry.name()).mismatch(reopened.state().data(entry.name())), entry.name());
        try (var runtime = Runtimes.open();
             var original = Execution.on(runtime).load(model).compileInference();
             var updated = Execution.on(runtime).load(reopened).compileInference()) {
            var expected = original.run(List.of(HostValue.floats(Shape.of(2, 12), new float[24]))).getFirst();
            var actual = updated.run(List.of(HostValue.floats(Shape.of(2, 16), new float[32]))).getFirst();
            assertEquals(expected.descriptor(), actual.descriptor());
            assertArrayEquals(expected.toFloatArray(), actual.toFloatArray(), 1e-6f);
        }
    }

    @Test void catalogLayersCanBeInsertedAndRebuiltForTheirInputShapes() {
        var precision = PrecisionPolicy.FLOAT32;
        assertAll(Arrays.stream(ModelLayerCatalog.values()).map(layer -> (Executable) () -> {
            var name = "catalog-block";
            var block = layer.nativeLayer(name, catalogInput(layer), precision);
            var inputs = block.inputDescriptors();
            var draft = ModelRevision.createNative(inputs, precision);
            var source = draft.authoredSource().orElseThrow();
            var auxiliary = java.util.stream.IntStream.range(1, inputs.size()).mapToObj(index -> rootInput(source, index)).toList();
            var built = draft.withBlockAtPublication(0, name, block, 0, auxiliary).build(false).artifact();
            assertEquals(new ValueType.Tensor(block.outputDescriptors().getFirst()), built.program().outputTypes().getFirst(), layer.toString());
            var authored = authored(built);
            var ports = new AuthoredPorts(authored.graph());
            var use = namedUse(authored, name);
            var result = block.outputDescriptors().size() == 1 ? use : use.children().stream()
                    .filter(child -> child.layer().kind().equals("ScopeOutput") || child.layer().kind().equals("BlockOutput"))
                    .findFirst().orElseThrow();
            assertEquals(unalias(ports, result.anchor().orElseThrow().result()),
                    unalias(ports, authored.computation().graph().forwardOutputs().getFirst()), layer.toString());
        }));
    }

    private static TensorDescriptor catalogInput(ModelLayerCatalog layer) {
        return switch (layer) {
            case EMBEDDING, ONE_HOT -> new TensorDescriptor(DataType.INT64, Shape.of(2, 8));
            case SQUEEZE -> new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 8, 1));
            case CONV_2D, MAX_POOL_2D, AVG_POOL_2D, GLOBAL_AVG_POOL, GLOBAL_MAX_POOL ->
                    new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8, 8));
            case CONV_3D, MAX_POOL_3D, AVG_POOL_3D -> new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8, 8, 8));
            case ROTARY_POSITIONS -> new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4, 8, 16));
            default -> new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 8, 16));
        };
    }

    @Test void catalogOffersIdentityPermuteOnlyWhenTheInputRankIsKnown(@TempDir Path temp) throws Exception {
        var symbolic = Shape.ofDimensions(new DynamicDimension("batch"), new DynamicDimension("features"));
        var model = temp.resolve("permutation.synmodel");
        for (var shape : List.of(Shape.unranked(), symbolic)) {
            var input = new TensorDescriptor(DataType.FLOAT32, shape);
            SwingUtilities.invokeAndWait(() -> {
                var editor = ModelEditor.newDraft(input, () -> {});
                try {
                    var palette = layoutCatalog(editor, "permute");
                    palette.setSelectionPath(catalogPath(palette, ModelLayerCatalog.PERMUTE));
                    var add = button(editor.view(), "Add block");
                    assertEquals(shape.isRanked(), add.isEnabled(), editor.status::getText);
                    if (add.isEnabled()) {
                        add.doClick(0);
                        assertDoesNotThrow(() -> editor.save(model));
                    }
                } finally { editor.close(); }
            });
        }
        var saved = Artifacts.load(model);
        assertEquals(List.of(new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, symbolic))),
                saved.program().outputTypes());
        assertEquals("permute", authored(saved).structure().children().getFirst().layer().kind());
    }

    @Test void catalogKeepsLayersTensorOpsAndControlFlowSeparateAndSearchesAcrossThem() throws Exception {
        var source = Path.of("examples/audio-classification/tone-classifier.synmodel");
        var loaded = ModelFixtures.load(source);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, loaded, () -> {});
            var tree = control(editor.view(), JTree.class, "Model catalog");
            var root = (DefaultMutableTreeNode) tree.getModel().getRoot();
            assertEquals(List.of("Layers", "Tensor Ops", "Control Flow"),
                    java.util.Collections.list(root.children()).stream().map(Object::toString).toList());
            control(editor.view(), JTextField.class, "Find a model block").setText("scan");
            root = (DefaultMutableTreeNode) tree.getModel().getRoot();
            assertEquals(1, root.getChildCount());
            assertEquals("Control Flow", root.getFirstChild().toString());
            assertEquals("Scan", root.getFirstLeaf().toString());
        });
    }

    @Test void catalogDragsAnUnselectedRowAndIgnoresUnsupportedRows() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            var catalog = new ModelCatalogPanel(layer -> {});
            var tree = catalog.tree();
            tree.setSize(230, 400);
            var target = new javax.swing.JPanel();
            var pane = new javax.swing.JRootPane();
            pane.setSize(620, 420);
            pane.getLayeredPane().setSize(620, 420);
            pane.getContentPane().setLayout(null);
            pane.getContentPane().add(tree);
            pane.getContentPane().add(target);
            target.setBounds(260, 0, 360, 400);
            var added = new java.util.ArrayList<ModelLayerCatalog>();
            var drag = new CatalogDrag<>(pane, tree, point -> catalog.blockAt(point) == ModelLayerCatalog.IDENTITY
                    ? ModelLayerCatalog.IDENTITY : null, ModelLayerCatalog::toString,
                    layer -> ModelLayerCatalog.styleFor(layer.section()), (layer, event) ->
                    new CatalogDrag.Target(false, () -> {}, () -> {}, () -> added.add(layer)));
            try {
                var model = (DefaultMutableTreeNode) tree.getModel().getRoot();
                var leaves = java.util.Collections.list(model.depthFirstEnumeration()).stream()
                        .map(DefaultMutableTreeNode.class::cast).toList();
                for (var layer : List.of(ModelLayerCatalog.LINEAR, ModelLayerCatalog.IDENTITY)) {
                    var row = leaves.stream().filter(node -> node.getUserObject() == layer).findFirst().orElseThrow();
                    var path = new TreePath(row.getPath());
                    tree.scrollPathToVisible(path);
                    var bounds = tree.getPathBounds(path);
                    var press = new MouseEvent(tree, MouseEvent.MOUSE_PRESSED, 0, InputEvent.BUTTON1_DOWN_MASK,
                            bounds.x + 5, bounds.y + bounds.height / 2, 1, false, MouseEvent.BUTTON1);
                    assertNull(tree.getSelectionPath());
                    tree.getMouseListeners()[tree.getMouseListeners().length - 1].mousePressed(press);
                    mouse(target, MouseEvent.MOUSE_DRAGGED, new Point(20, 45));
                    assertEquals(layer == ModelLayerCatalog.IDENTITY ? 1 : 0,
                            pane.getLayeredPane().getComponentsInLayer(javax.swing.JLayeredPane.DRAG_LAYER).length);
                    mouse(target, MouseEvent.MOUSE_RELEASED, new Point(20, 45));
                    assertEquals(0, pane.getLayeredPane().getComponentsInLayer(javax.swing.JLayeredPane.DRAG_LAYER).length);
                }
                assertEquals(List.of(ModelLayerCatalog.IDENTITY), added);
            } finally { drag.cancel(); }
        });
    }

    @Test void inputInspectorShowsEachSequenceAxisAndWorkflowSource(@TempDir Path temp) throws Exception {
        var inputs = List.of(Shape.of(1, 6, 3), Shape.of(1, 6, 2), Shape.of(1, 1, 2)).stream()
                .map(shape -> new TensorDescriptor(DataType.FLOAT32, shape)).toList();
        var source = temp.resolve("sequence-inputs.synmodel");
        Artifacts.save(source, ModelRevision.createNative(inputs, PrecisionPolicy.FLOAT32).build(false).artifact());
        var loaded = ModelFixtures.load(source);
        var target = temp.resolve("edited-sequence-inputs.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, loaded, () -> {}, Map.of(
                    0, new ModelEditor.InputFeatures("Station batch", Shape.of(4, 6, 3)),
                    1, new ModelEditor.InputFeatures("Weather history", Shape.of(4, 6, 2)),
                    2, new ModelEditor.InputFeatures("Weather outlook", Shape.of(4, 1, 2))));
            button(canvas(editor), "Input").doClick(0);
            assertEquals(3, components(editor.view()).filter(javax.swing.JComboBox.class::isInstance)
                    .filter(component -> "Batch size".equals(component.getAccessibleContext().getAccessibleName())).count());
            var labels = components(editor.view()).filter(javax.swing.JLabel.class::isInstance).map(javax.swing.JLabel.class::cast)
                    .map(javax.swing.JLabel::getText).toList();
            assertTrue(labels.containsAll(List.of("Source · Weather outlook", "Current input shape  [1, 6, 3]",
                    "Workflow shape  [4, 6, 3]", "Symbolic shape  [1, 6, features1]")), labels::toString);
            var timeAxes = components(editor.view()).filter(JTextField.class::isInstance).map(JTextField.class::cast)
                    .filter(field -> "Axis 2".equals(field.getAccessibleContext().getAccessibleName())).toList();
            assertEquals(List.of("6", "6", "1"), timeAxes.stream().map(JTextField::getText).toList());
            timeAxes.getFirst().setText("8");
            button(editor.view(), "Apply input shapes").doClick(0);
            assertDoesNotThrow(() -> editor.save(target));
        });
        var edited = ModelFixtures.load(target).definition();
        assertEquals(List.of(Shape.of(1, 8, 3), Shape.of(1, 6, 2), Shape.of(1, 1, 2)),
                edited.layer().inputs().stream().map(TensorDescriptor::shape).toList());
    }

    @Test void toneReplacementKeepsPendingInputsAndCanDiscardAnUnwiredLayer(@TempDir Path temp) throws Exception {
        var path = Path.of("examples/audio-classification/tone-classifier.synmodel");
        var loaded = ModelFixtures.load(path);
        var replacementPath = temp.resolve("replacement.synmodel");
        var saved = temp.resolve("discarded-preview.synmodel");
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(path, loaded, () -> {});
            try {
                var catalog = layoutCatalog(editor, "add");
                dragCatalogToBlankCanvas(catalog, ModelLayerCatalog.ADD, canvas(editor));
                assertTrue(editor.status.getText().startsWith("Disconnected input: add-1."), editor.status::getText);
                button(canvas(editor), "Input").doClick(0);
                control(editor.parameters, JComboBox.class, "Features").setSelectedItem(InputShapes.FeatureKind.SYMBOLIC);
                control(editor.parameters, JTextField.class, "Symbol").setText("keep_width");
                button(editor.parameters, "Apply input shapes").doClick(0);
                control(editor.parameters, JTextField.class, "New input name").setText("context");
                control(editor.parameters, JTextField.class, "New input shape").setText("1 3");
                button(editor.parameters, "Add model input").doClick(0);
                assertThrows(IOException.class, () -> editor.save(saved));
                var replacement = replacementEditor(editor);
                try { assertDoesNotThrow(() -> replacement.save(replacementPath)); }
                finally { replacement.close(); }
                var canvas = canvas(editor);
                button(canvas, "add-1").doClick(0);
                var binding = canvas.getInputMap().get(KeyStroke.getKeyStroke(KeyEvent.VK_DELETE, 0));
                canvas.getActionMap().get(binding).actionPerformed(new ActionEvent(canvas, 0, "Delete"));
                assertDoesNotThrow(() -> editor.save(saved));
            } finally { editor.close(); }
        });

        var replacement = Artifacts.load(replacementPath);
        var edited = Artifacts.load(saved);
        var expectedTypes = List.of(loaded.artifact().program().inputTypes().getFirst(),
                new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 3))));
        assertEquals(List.of("features", "context"), replacement.program().inputNames());
        assertEquals(List.of("features", "context"), edited.program().inputNames());
        assertEquals(expectedTypes, replacement.program().inputTypes());
        assertEquals(expectedTypes, edited.program().inputTypes());
        assertEquals(expectedTypes, replacement.program().outputTypes());
        assertTrue(replacement.state().schema().entries().isEmpty());
        assertTrue(use(authored(edited).structure(), "add-1").isEmpty());
        assertEquals(new InputShapes.FeatureBinding(InputShapes.FeatureKind.SYMBOLIC, "keep_width"),
                InputShapes.featureBinding(edited.program().metadata().orElseThrow().applicationProperties(), 0));
        assertSnapshot(loaded.artifact().state(), edited.state());
    }

    @Test void shippedToneCanvasInsertsMovesReconnectsAndRemovesLayers(@TempDir Path temp) throws Exception {
        var source = Path.of("examples/audio-classification/tone-classifier.synmodel");
        var loaded = ModelFixtures.load(source);
        var graph = loaded.revision().authoredSource().orElseThrow().structure();
        var saved = temp.resolve("edited.synmodel");
        var reconnected = temp.resolve("reconnected.synmodel");
        var moved = new java.util.concurrent.atomic.AtomicReference<Point>();
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(source, loaded, () -> {});
            try {
                var canvas = canvas(editor);
                var first = displayedUse(canvas, loaded, graph, "layers/0");
                var activation = displayedUse(canvas, loaded, graph, "layers/1");
                var inlet = activation.title() + " · " + activation.portName(false, 0);
                var catalog = layoutCatalog(editor, "identity");
                dragCatalogLayer(catalog, ModelLayerCatalog.IDENTITY, canvas(editor), inlet);
                button(canvas(editor), "identity-1").doClick(0);
                catalog = layoutCatalog(editor, "relu");
                var origin = dragCatalogToBlankCanvas(catalog, ModelLayerCatalog.RELU, canvas(editor));
                canvas = canvas(editor);
                assertEquals(origin, button(canvas, "relu-1").getLocation(), editor.status::getText);
                var reluInlet = "relu-1 · Input 1";
                assertEquals("Disconnected", button(canvas, reluInlet).getAccessibleContext().getAccessibleDescription());
                var descriptor = activation.inputs().getFirst();
                assertTrue(labels(editor.connections).contains("Input 1 · " + descriptor.dataType() + " " + descriptor.shape()));
                button(canvas, activation.name()).doClick(0);
                assertTrue(labels(editor.connections).contains("← identity-1"), editor.status::getText);
                button(editor.view(), "Undo").doClick(0);
                assertTrue(components(canvas(editor)).filter(JButton.class::isInstance)
                        .noneMatch(component -> "relu-1".equals(component.getAccessibleContext().getAccessibleName())));
                button(editor.view(), "Redo").doClick(0);
                canvas = canvas(editor);
                var layer = button(canvas, "relu-1");
                assertEquals(origin, layer.getLocation());
                mouse(layer, MouseEvent.MOUSE_PRESSED, new Point(10, 10));
                mouse(layer, MouseEvent.MOUSE_DRAGGED, new Point(50, 37));
                mouse(layer, MouseEvent.MOUSE_RELEASED, new Point(10, 10));
                moved.set(new Point(origin.x + 40, origin.y + 27));
                assertEquals(moved.get(), button(canvas(editor), "relu-1").getLocation());
                var refusal = assertThrows(IOException.class, () -> editor.save(saved));
                assertEquals("Disconnected input: relu-1.input/0", refusal.getMessage());
                assertFalse(Files.exists(saved));

                button(canvas(editor), "Input").doClick(0);
                control(editor.parameters, JComboBox.class, "Features").setSelectedItem(InputShapes.FeatureKind.SYMBOLIC);
                control(editor.parameters, JTextField.class, "Symbol").setText("draft_width");
                button(editor.parameters, "Apply input shapes").doClick(0);
                assertEquals(moved.get(), button(canvas(editor), "relu-1").getLocation());
                assertEquals("Disconnected", button(canvas(editor), reluInlet).getAccessibleContext().getAccessibleDescription());
                assertThrows(IOException.class, () -> editor.save(saved));

                dragWire(canvas(editor), "relu-1 · Output 1", inlet, 0);
                button(canvas(editor), activation.name()).doClick(0);
                assertTrue(labels(editor.connections).contains("← identity-1"), editor.status::getText);
                dragWire(canvas(editor), "identity-1 · Output 1", reluInlet, 0);
                button(canvas(editor), "relu-1").doClick(0);
                assertTrue(labels(editor.connections).contains("← identity-1"), editor.status::getText);
                dragWire(canvas(editor), "relu-1 · Output 1", inlet, 0);
                button(canvas(editor), activation.name()).doClick(0);
                assertTrue(labels(editor.connections).contains("← relu-1"), editor.status::getText);
                assertDoesNotThrow(() -> editor.save(saved));

                canvas = canvas(editor);
                button(canvas, "relu-1").doClick(0);
                var binding = canvas.getInputMap().get(KeyStroke.getKeyStroke(KeyEvent.VK_DELETE, 0));
                canvas.getActionMap().get(binding).actionPerformed(new ActionEvent(canvas, 0, "Delete"));
                canvas = canvas(editor);
                button(canvas, activation.name()).doClick(0);
                assertTrue(labels(editor.connections).contains("← identity-1"), editor.status::getText);
                dragWire(canvas, first.title() + " · " + first.portName(true, 0), inlet, 0);
                button(canvas(editor), activation.name()).doClick(0);
                assertTrue(labels(editor.connections).contains("← " + first.name()), labels(editor.connections)::toString);
                assertDoesNotThrow(() -> editor.save(reconnected));

                catalog = layoutCatalog(editor, "conv");
                dragCatalogToBlankCanvas(catalog, ModelLayerCatalog.CONV_2D, canvas(editor));
                assertTrue(editor.status.getText().contains("No compatible data input or result"), editor.status::getText);
                assertFalse(editor.needsSave());

                catalog = layoutCatalog(editor, "gather");
                dragCatalogToBlankCanvas(catalog, ModelLayerCatalog.GATHER, canvas(editor));
                assertTrue(editor.status.getText().contains("required descriptor for indices"), editor.status::getText);
                assertFalse(editor.needsSave());
            } finally { editor.close(); }
        });
        var edited = Artifacts.load(saved);
        var relu = use(authored(edited).structure(), "relu-1").orElseThrow();
        var properties = edited.program().metadata().orElseThrow().applicationProperties();
        assertEquals(moved.get(), ModelLayout.position(properties, "use/" + relu.useId().orElseThrow()));
        assertEquals(new InputShapes.FeatureBinding(InputShapes.FeatureKind.SYMBOLIC, "draft_width"),
                InputShapes.featureBinding(properties, 0));
        assertEquals(loaded.artifact().program().portNames(), edited.program().portNames());
        assertSnapshot(loaded.artifact().state(), edited.state());
        var reopened = ModelFixtures.load(reconnected);
        assertTrue(use(reopened.definition(), "relu-1").isEmpty());
        assertEquals(loaded.artifact().program().portNames(), reopened.artifact().program().portNames());
    }

    private static Point dragCatalogToBlankCanvas(JTree tree, ModelLayerCatalog layer, NetworkCanvas canvas) {
        var path = catalogPath(tree, layer);
        tree.scrollPathToVisible(path);
        var bounds = tree.getPathBounds(path);
        var visible = canvas.getVisibleRect();
        var destination = new Point(visible.x + visible.width / 2, visible.y + visible.height / 2);
        if (canvas.catalogInletAt(destination) != null) destination = new Point(5, 5);
        assertSame(canvas, canvas.getComponentAt(destination));
        assertNull(canvas.catalogInletAt(destination));
        mouse(tree, MouseEvent.MOUSE_PRESSED, new Point(bounds.x + bounds.width + 2, bounds.y + bounds.height / 2));
        mouse(canvas, MouseEvent.MOUSE_DRAGGED, destination);
        mouse(canvas, MouseEvent.MOUSE_RELEASED, destination);
        return destination;
    }

    static NetworkCanvas canvas(ModelEditor editor) {
        var canvas = components(editor.view()).filter(NetworkCanvas.class::isInstance).map(NetworkCanvas.class::cast)
                .findFirst().orElseThrow();
        canvas.setSize(800, 600);
        canvas.doLayout();
        return canvas;
    }

    static JButton button(Component root, String accessibleName) {
        return control(root, JButton.class, accessibleName);
    }

    static <T extends javax.swing.JComponent> T control(Component root, Class<T> type, String accessibleName) {
        return components(root).filter(type::isInstance).map(type::cast)
                .filter(item -> accessibleName.equals(item.getAccessibleContext().getAccessibleName())).findFirst().orElseThrow();
    }

    private static Stream<Component> components(Component component) {
        return Stream.concat(Stream.of(component), component instanceof Container parent
                ? Arrays.stream(parent.getComponents()).flatMap(ModelEditorTest::components) : Stream.empty());
    }

    private static Point center(Component component) {
        return new Point(component.getX() + component.getWidth() / 2, component.getY() + component.getHeight() / 2);
    }

    private static void dragWire(NetworkCanvas canvas, String output, String input) {
        dragWire(canvas, output, input, 12);
    }

    private static void dragWire(NetworkCanvas canvas, String output, String input, int offsetX) {
        var from = button(canvas, output);
        var to = center(button(canvas, input));
        var nearPort = new Point(to.x + offsetX - from.getX(), to.y - from.getY());
        mouse(from, MouseEvent.MOUSE_PRESSED, new Point(9, 9));
        mouse(from, MouseEvent.MOUSE_DRAGGED, nearPort);
        mouse(from, MouseEvent.MOUSE_RELEASED, nearPort);
    }

    private static void mouse(Component component, int event, Point point) {
        int modifiers = event == MouseEvent.MOUSE_RELEASED ? 0 : InputEvent.BUTTON1_DOWN_MASK;
        int button = event == MouseEvent.MOUSE_DRAGGED ? MouseEvent.NOBUTTON : MouseEvent.BUTTON1;
        component.dispatchEvent(new MouseEvent(component, event, 0, modifiers, point.x, point.y, 1, false, button));
    }

    @Test void wiringGatherLayersUsesDeclaredInputPortsEvenWhenDescriptorsMatch() {
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var model = Model.builder().input(DataType.FLOAT32, 3)
                .input("first", indices).input("second", indices)
                .named("pick").gather("second", 0).named("reorder").gather("first", 0).build();
        var source = authored(ModelPreparation.inference(model, model.initialState()));
        var ports = new AuthoredPorts(source.graph());
        assertEquals(rootInput(source, 2).result(), unalias(ports, ports.inputs(namedUse(source, "pick")).get(1)));
        assertEquals(rootInput(source, 1).result(), unalias(ports, ports.inputs(namedUse(source, "reorder")).get(1)));
    }

    @Test void editsAnAuthoredCharacterDecoderWithoutLosingItsMask(@TempDir Path temp) throws Exception {
        var shape = Shape.of(2, 4);
        var model = Model.builder().input(new TensorDescriptor(DataType.INT64, shape))
                .input("valid", new TensorDescriptor(DataType.BOOL, shape))
                .named("tokens").embedding(12, 8)
                .named("decoder1").transformerDecoder(2, 16, o -> o.paddingMask(true).rotary(true), "valid")
                .named("decoder2").transformerDecoder(2, 16, o -> o.paddingMask(true).rotary(true), "valid")
                .named("output").linear(12).build();
        var original = ModelPreparation.inference(model, model.initialState());
        var source = authored(original);
        var first = namedUse(source, "decoder1");
        var second = namedUse(source, "decoder2");
        var secondId = second.useId().orElseThrow();
        var inlet = second.layer().inputs().getFirst();
        var activation = Model.builder().inputExact(inlet).named("tanh-1").tanh().build();
        var inserted = ModelRevision.open(original).withBlockBeforeUse(secondId, 0, "tanh-1", activation, 0, List.of());
        assertThrows(IllegalArgumentException.class, () -> inserted.withOperand(first.useId().orElseThrow(), 0,
                namedUse(inserted.authoredSource().orElseThrow(), "decoder2").anchor().orElseThrow()).build(true));
        var built = inserted.build(true);
        assertTrue(built.initialized().isEmpty());
        var saved = temp.resolve("transformer-edited.synmodel");
        Artifacts.save(saved, built.artifact());
        var edited = Artifacts.load(saved);
        for (var entry : original.state().schema().entries())
            assertEquals(-1L, original.state().data(entry.name()).mismatch(edited.state().data(entry.name())), entry.name());
        var reopened = authored(edited);
        var ports = new AuthoredPorts(reopened.graph());
        var mask = rootInput(reopened, 1).result();
        assertEquals(mask, unalias(ports, ports.inputs(namedUse(reopened, "decoder1")).get(1)));
        var operands = ports.inputs(namedUse(reopened, "decoder2"));
        assertEquals(unalias(ports, namedUse(reopened, "tanh-1").anchor().orElseThrow().result()),
                unalias(ports, operands.getFirst()));
        assertEquals(mask, unalias(ports, operands.get(1)));
    }

    private static ModelStructure.Anchor rootInput(Model.Source source, int index) {
        return new ModelStructure.Anchor(List.of(), source.graph().inputs().get(source.inputs().get(index).graphInputIndex()));
    }

    private static ValueId unalias(AuthoredPorts ports, ValueId value) {
        for (var producer = ports.producer(value); producer != null && producer.operation() instanceof GraphOperation.Alias;
             producer = ports.producer(value)) value = producer.inputs().getFirst();
        return value;
    }
}
