package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.extensions.onnx.OnnxDocument;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import java.awt.Component;
import java.awt.Container;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collections;
import java.util.Set;
import java.util.concurrent.Callable;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JScrollPane;
import javax.swing.JToggleButton;
import javax.swing.JViewport;
import javax.swing.SwingUtilities;
import javax.swing.event.ChangeEvent;
import javax.swing.event.ChangeListener;
import javax.swing.tree.DefaultMutableTreeNode;
import javax.swing.tree.TreePath;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxModelTest {
    @Test void rewiresAnExpandedGroupAndKeepsSelectionWhenShowingInitializers(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).linear(2).relu().tanh().build();
        var source = temp.resolve("source.onnx");
        Onnx.write(source, ModelPreparation.inference(model, model.initialState()));
        var document = OnnxDocument.open(source, false);
        var diagram = document.groupedDiagram();
        String relu = diagram.children().stream().filter(op -> op.kind().equals("Relu")).findFirst().orElseThrow().name();
        String tanh = diagram.children().stream().filter(op -> op.kind().equals("Tanh")).findFirst().orElseThrow().name();
        String initializer = document.groupedDiagram(true).children().stream().filter(op -> op.kind().equals("Initializer"))
                .findFirst().orElseThrow().attributes().get("onnxInitializer");
        var grouped = temp.resolve("grouped.onnx");
        document.group(null, Set.of(relu, tanh), "Activation").save(grouped);
        var sourceView = ModelEditor.readSource(grouped, false);
        var editor = onEdt(() -> new ModelEditor(grouped, sourceView, () -> {}));
        var saved = temp.resolve("rewired.onnx");
        try {
            var viewport = onEdt(() -> control(editor.view(), JScrollPane.class, "Model canvas").getViewport());
            awaitLayout(viewport, null);
            awaitLayout(viewport, () -> control(viewport, JButton.class, "Expand Activation").doClick(0));
            awaitLayout(viewport, () -> {
                var inner = control(viewport, NetworkCanvas.class, "Activation operations");
                assertFalse(components(viewport).filter(JButton.class::isInstance)
                        .anyMatch(button -> initializer.equals(button.getAccessibleContext().getAccessibleName())));
                control(inner, JButton.class, tanh).doClick(0);
                assertSelected(editor, tanh);
                control(editor.view(), JToggleButton.class, "Show all initializers").doClick(0);
            });
            awaitLayout(viewport, () -> {
                control(viewport, JButton.class, initializer);
                assertSelected(editor, tanh);
                var inner = control(viewport, NetworkCanvas.class, "Activation operations");
                control(inner, JButton.class, "Input · Output 1").doClick(0);
                String title = tanh.substring(tanh.lastIndexOf('/') + 1);
                control(inner, JButton.class, title + " · Input 1").doClick(0);
            });
            SwingUtilities.invokeAndWait(() -> assertDoesNotThrow(() -> editor.save(saved)));
        } finally {
            SwingUtilities.invokeAndWait(editor::close);
        }
        var group = OnnxDocument.open(saved, false).groupedDiagram().children().getFirst();
        assertEquals("Activation", group.name());
        var rewired = group.children().stream().filter(op -> op.name().equals(tanh)).findFirst().orElseThrow();
        assertEquals("in:0", rewired.attributes().get("input/0"));
        assertEquals(group.attributes().get("inputName/0"), rewired.attributes().get("inputName/0"));
    }

    @Test void undoDisablesInsertionUntilTheSelectedOperationHasItsRestoredIndex(@TempDir Path temp) throws Exception {
        var model = Model.builder().input(DataType.FLOAT32, 1, 2).relu().tanh().sigmoid().build();
        var source = temp.resolve("source.onnx");
        Onnx.write(source, ModelPreparation.inference(model, model.initialState()));
        var document = OnnxDocument.open(source, false);
        var operations = document.groupedDiagram().children();
        String relu = operations.stream().filter(op -> op.kind().equals("Relu")).findFirst().orElseThrow().name();
        String tanh = operations.stream().filter(op -> op.kind().equals("Tanh")).findFirst().orElseThrow().name();
        String sigmoid = operations.stream().filter(op -> op.kind().equals("Sigmoid")).findFirst().orElseThrow().name();
        var grouped = temp.resolve("grouped.onnx");
        document.group(null, Set.of(relu, tanh, sigmoid), "Activations").save(grouped);
        var sourceView = ModelEditor.readSource(grouped, false);
        var editor = onEdt(() -> new ModelEditor(grouped, sourceView, () -> {}));
        var saved = temp.resolve("inserted.onnx");
        try {
            var viewport = onEdt(() -> control(editor.view(), JScrollPane.class, "Model canvas").getViewport());
            var insert = onEdt(() -> control(editor.view(), JButton.class, "Insert before"));
            awaitLayout(viewport, null);
            awaitLayout(viewport, () -> control(viewport, JButton.class, "Expand Activations").doClick(0));
            awaitLayout(viewport, () -> {
                var tree = editor.catalog.tree();
                var root = (DefaultMutableTreeNode) tree.getModel().getRoot();
                var identity = Collections.list(root.depthFirstEnumeration()).stream().map(DefaultMutableTreeNode.class::cast)
                        .filter(node -> node.getUserObject() == ModelLayerCatalog.IDENTITY).findFirst().orElseThrow();
                tree.setSelectionPath(new TreePath(identity.getPath()));
                control(viewport, JButton.class, tanh).doClick(0);
                assertTrue(insert.isEnabled());
                insert.doClick(0);
            });
            awaitLayout(viewport, () -> {
                control(viewport, JButton.class, tanh).doClick(0);
                assertTrue(insert.isEnabled());
                control(editor.view(), JButton.class, "Undo").doClick(0);
                assertFalse(insert.isEnabled(), "The previous Tanh index now belongs to Sigmoid");
                insert.doClick(0);
                assertFalse(editor.needsSave());
            });
            awaitLayout(viewport, () -> {
                assertSelected(editor, tanh);
                assertTrue(insert.isEnabled());
                insert.doClick(0);
            });
            SwingUtilities.invokeAndWait(() -> assertDoesNotThrow(() -> editor.save(saved)));
        } finally {
            SwingUtilities.invokeAndWait(editor::close);
        }

        var group = OnnxDocument.open(saved, false).groupedDiagram().children().getFirst();
        assertEquals("Activations", group.name());
        var inserted = group.children().get(1);
        assertEquals("Identity", inserted.kind());
        assertEquals("out:0:" + relu, inserted.attributes().get("input/0"));
        var before = group.children().get(2);
        assertEquals(tanh, before.name());
        assertEquals("out:0:" + inserted.name(), before.attributes().get("input/0"));
        var after = group.children().getLast();
        assertEquals(sigmoid, after.name());
        assertEquals("out:0:" + tanh, after.attributes().get("input/0"));
    }

    private static void assertSelected(ModelEditor editor, String name) {
        assertTrue(components(editor.parameters).filter(JLabel.class::isInstance).map(JLabel.class::cast)
                .anyMatch(label -> name.equals(label.getText())));
    }

    private static void awaitLayout(JViewport viewport, Runnable change) throws Exception {
        var ready = new CompletableFuture<Void>();
        SwingUtilities.invokeAndWait(() -> {
            var previous = change == null ? null : viewport.getView();
            var listener = new ChangeListener() {
                @Override public void stateChanged(ChangeEvent event) {
                    if (viewport.getView() instanceof NetworkCanvas && viewport.getView() != previous) {
                        viewport.removeChangeListener(this);
                        ready.complete(null);
                    }
                }
            };
            viewport.addChangeListener(listener);
            if (change != null) change.run();
            listener.stateChanged(null);
        });
        ready.get(5, TimeUnit.SECONDS);
    }

    private static <T> T onEdt(Callable<T> read) throws Exception {
        var task = new FutureTask<>(read);
        SwingUtilities.invokeAndWait(task);
        return task.get();
    }

    private static <T extends JComponent> T control(Component root, Class<T> type, String name) {
        return components(root).filter(type::isInstance).map(type::cast)
                .filter(item -> name.equals(item.getAccessibleContext().getAccessibleName())).findFirst().orElseThrow();
    }

    private static Stream<Component> components(Component component) {
        return Stream.concat(Stream.of(component), component instanceof Container parent
                ? Arrays.stream(parent.getComponents()).flatMap(OnnxModelTest::components) : Stream.empty());
    }
}
