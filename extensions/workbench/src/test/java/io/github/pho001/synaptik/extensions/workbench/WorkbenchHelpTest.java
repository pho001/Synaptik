package io.github.pho001.synaptik.extensions.workbench;

import io.github.pho001.synaptik.extensions.workbench.help.WorkbenchHelp;
import io.github.pho001.synaptik.extensions.workbench.workflow.Workflow;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowEditor;
import io.github.pho001.synaptik.extensions.workbench.workflow.WorkflowHelp;
import java.awt.Component;
import java.awt.Container;
import java.awt.event.MouseEvent;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.concurrent.Executors;
import java.util.stream.Stream;
import javax.swing.JButton;
import javax.swing.JEditorPane;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import javax.swing.text.BadLocationException;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class WorkbenchHelpTest {
    @Test void searchOpensLocalArticlesAndBackRestoresTheResults() throws Exception {
        SwingUtilities.invokeAndWait(() -> {
            var help = new WorkbenchHelp(WorkflowHelp.topics());
            var reader = components(help).filter(JEditorPane.class::isInstance).map(JEditorPane.class::cast).findFirst().orElseThrow();
            var search = components(help).filter(JTextField.class::isInstance).map(JTextField.class::cast).findFirst().orElseThrow();
            var back = button(help, "Back");
            assertFalse(back.isEnabled());
            assertTrue(text(reader).contains("Run your first notebook cell"));
            assertTrue(text(reader).contains("Filter a signal in a workflow"));
            assertTrue(text(reader).contains("Inspect a model’s inputs"));

            search.setText("padded LENGTH");
            search.postActionEvent();
            assertTrue(text(reader).contains("Search results"));
            assertTrue(text(reader).contains("Dataset Batch"));
            clickLink(reader, "Dataset Batch");
            assertTrue(text(reader).contains("Targets (targets)"));
            back.doClick(0);
            assertTrue(text(reader).contains("Search results"));
            assertEquals("padded LENGTH", search.getText());

            search.setText("<unknown&topic>");
            button(help, "Search").doClick(0);
            assertTrue(text(reader).contains("No matching topics"));
            button(help, "Contents").doClick(0);
            assertTrue(text(reader).contains("Run your first notebook cell"));
            back.doClick(0);
            assertEquals("<unknown&topic>", search.getText());
            assertTrue(text(reader).contains("No matching topics"));
        });
    }

    @Test void contextUsesTheSelectedBlocksCatalogId() throws Exception {
        var path = Path.of("examples/signal-generator-fir.workflow.json");
        var graph = Workflow.read(path);
        try (var worker = Executors.newSingleThreadExecutor()) {
            SwingUtilities.invokeAndWait(() -> {
                var editor = new WorkflowEditor(graph, path, worker, () -> {}, null);
                try {
                    assertEquals(WorkbenchHelp.WORKFLOW, WorkbenchWindow.helpTopic(editor));
                    button(editor.view(), "FIR Filter").doClick(0);
                    assertEquals("signal.fir", WorkbenchWindow.helpTopic(editor));
                    var help = new WorkbenchHelp(WorkflowHelp.topics());
                    help.open(WorkbenchWindow.helpTopic(editor));
                    var reader = components(help).filter(JEditorPane.class::isInstance).map(JEditorPane.class::cast).findFirst().orElseThrow();
                    assertTrue(text(reader).contains("Cutoff / lower edge (Hz)"));
                } finally {
                    editor.close();
                }
            });
        }
    }

    private static void clickLink(JEditorPane reader, String label) {
        try {
            reader.setSize(700, 600);
            int start = text(reader).indexOf(label);
            assertTrue(start >= 0);
            var bounds = reader.modelToView2D(start + 1);
            reader.dispatchEvent(new MouseEvent(reader, MouseEvent.MOUSE_CLICKED, 0, 0,
                    (int) bounds.getX(), (int) bounds.getCenterY(), 1, false, MouseEvent.BUTTON1));
        } catch (BadLocationException error) { throw new AssertionError(error); }
    }

    private static String text(JEditorPane reader) {
        var document = reader.getDocument();
        try { return document.getText(0, document.getLength()); }
        catch (BadLocationException error) { throw new AssertionError(error); }
    }

    private static JButton button(Container parent, String label) {
        return components(parent).filter(JButton.class::isInstance).map(JButton.class::cast)
                .filter(button -> label.equals(button.getText())).findFirst().orElseThrow();
    }

    private static Stream<Component> components(Component parent) {
        return parent instanceof Container group
                ? Stream.concat(Stream.of(parent), Arrays.stream(group.getComponents()).flatMap(WorkbenchHelpTest::components))
                : Stream.of(parent);
    }
}
