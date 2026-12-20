package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.extensions.workbench.ui.SwingControls;
import io.github.pho001.synaptik.extensions.workbench.ui.WorkbenchTheme;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.awt.KeyboardFocusManager;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JPanel;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;
import javax.swing.SwingUtilities;
import org.eclipse.elk.core.options.Direction;

/** A tensor computation without editable authored source. */
final class CapturedModel implements ModelEditor.GraphContent {
    private final ModelEditor editor;
    private final ModelStructure definition;
    private final Map<Integer, ModelEditor.InputFeatures> inputSources;
    private final JScrollPane viewport = new JScrollPane();
    private ModelArtifact artifact;
    private ModelFile.Origin origin;
    private Path path;
    private ModelLayout layout;
    private NetworkLayout.Node selection;

    CapturedModel(ModelEditor editor, ModelEditor.Loaded loaded, Map<Integer, ModelEditor.InputFeatures> inputSources) {
        this.editor = editor;
        this.inputSources = Map.copyOf(inputSources);
        artifact = loaded.artifact();
        definition = loaded.definition();
        origin = loaded.origin();
        layout = ModelLayout.read(artifact.program().metadata().map(metadata -> metadata.applicationProperties()).orElseGet(Map::of));
        viewport.getAccessibleContext().setAccessibleName("Model canvas");
        viewport.getVerticalScrollBar().setUnitIncrement(24);
        viewport.getHorizontalScrollBar().setUnitIncrement(24);
        var reason = artifact.runSection().isPresent() ? "Saved run architecture"
                : artifact.program().statefulTraining().isPresent() ? "Captured training algorithms"
                : artifact.program().inputNames().isEmpty() ? "Editing requires at least one data input"
                : "Captured inference without an editable layer definition";
        editor.status.setText(reason + " · read only. Save As creates a .synmodel copy.");
        refresh();
    }

    @Override public JComponent canvas() { return viewport; }
    @Override public Path path() { return path; }
    @Override public boolean needsSave() { return false; }
    @Override public Direction direction() { return layout.direction(); }
    @Override public ModelEditor.InputSignature inputSignature() {
        var precision = PrecisionPolicy.valueOf(definition.attributes().get("precision"));
        return new ModelEditor.InputSignature(definition.layer().inputs(), artifact.program().inputNames(), precision);
    }

    @Override public void arrange(Direction next) {
        layout = new ModelLayout(next, Map.of());
        if (viewport.getViewport().getView() instanceof NetworkCanvas) refresh();
    }

    @Override public void showLayerDetails(boolean show) {
        if (viewport.getViewport().getView() instanceof NetworkCanvas canvas) canvas.showLayerDetails(show);
    }

    private void refresh() {
        NetworkLayout.Result result;
        try {
            result = NetworkLayout.compute(definition, direction());
        } catch (NetworkLayout.ScopeLimit exceeded) {
            var diagnostic = "Diagram unavailable: " + exceeded.getMessage();
            viewport.setViewportView(new JLabel(diagnostic, JLabel.CENTER));
            editor.status.append("\n" + diagnostic);
            showSignature();
            return;
        }
        if (selection != null) {
            var id = NetworkCanvas.id(selection);
            selection = result.nodes().stream().filter(node -> NetworkCanvas.id(node).equals(id)).findFirst().orElse(null);
        }
        var position = viewport.getViewport().getViewPosition();
        var previous = viewport.getViewport().getView();
        var focus = KeyboardFocusManager.getCurrentKeyboardFocusManager().getFocusOwner();
        boolean retainFocus = previous != null && focus != null && SwingUtilities.isDescendingFrom(focus, previous);
        var canvas = new NetworkCanvas(result, selection, node -> {
            selection = node;
            showInspector();
        }, layout.positions(), null);
        canvas.showLayerDetails(editor.layerDetails.isSelected());
        viewport.setViewportView(canvas);
        viewport.getViewport().setViewPosition(position);
        if (retainFocus) canvas.requestFocusInWindow();
        showInspector();
    }

    private void showInspector() {
        editor.parameters.removeAll();
        editor.connections.removeAll();
        var program = artifact.program();
        if (selection != null && selection.structure() != null) {
            var layer = selection.structure().layer();
            heading(layer.name() + " · " + layer.kind());
            for (int i = 0; i < layer.inputs().size(); i++)
                row(editor.connections, "Input " + (i + 1) + " · " + describe(layer.inputs().get(i)));
            for (int i = 0; i < layer.outputs().size(); i++)
                row(editor.connections, "Output " + (i + 1) + " · " + describe(layer.outputs().get(i)));
        } else if (selection != null && selection.title().equals("Output")) {
            heading("Model outputs");
            var outputs = definition.layer().outputs();
            var names = program.outputNames();
            for (int i = 0; i < outputs.size(); i++) {
                var port = names.get(i) + " · " + describe(outputs.get(i));
                row(editor.parameters, port);
                row(editor.connections, port);
            }
        } else {
            heading("Model inputs");
            var inputs = definition.layer().inputs();
            var names = program.inputNames();
            for (int i = 0; i < inputs.size(); i++) {
                row(editor.parameters, names.get(i) + " · " + describe(inputs.get(i)));
                var source = inputSources.get(i);
                if (source != null) {
                    row(editor.parameters, "Source · " + source.source());
                    if (source.shape() != null) row(editor.parameters, "Workflow shape  " + InputShapes.describe(source.shape()));
                }
            }
        }
        editor.parameters.revalidate();
        editor.parameters.repaint();
        editor.connections.revalidate();
        editor.connections.repaint();
    }

    private void showSignature() {
        var program = artifact.program();
        editor.parameters.add(portList("Model inputs", program.inputNames(), definition.layer().inputs(), inputSources));
        editor.connections.add(portList("Model outputs", program.outputNames(), definition.layer().outputs(), Map.of()));
    }

    private static JTextArea portList(String title, List<String> names, List<TensorDescriptor> ports,
                                      Map<Integer, ModelEditor.InputFeatures> sources) {
        var text = new StringBuilder(title).append('\n');
        for (int i = 0; i < ports.size(); i++) {
            text.append('\n').append(names.get(i)).append(" · ").append(describe(ports.get(i)));
            var source = sources.get(i);
            if (source != null) {
                text.append("\nSource · ").append(source.source());
                if (source.shape() != null) text.append("\nWorkflow shape  ").append(InputShapes.describe(source.shape()));
            }
        }
        var view = new JTextArea(text.toString());
        view.setEditable(false);
        view.setCaretPosition(0);
        view.getAccessibleContext().setAccessibleName(title);
        return view;
    }

    private static String describe(TensorDescriptor port) { return port.dataType() + " " + port.shape(); }

    private void heading(String text) {
        var label = row(editor.parameters, text);
        WorkbenchTheme.heading(label, 15f);
    }

    private static JLabel row(JPanel panel, String text) {
        var label = new JLabel(text);
        label.putClientProperty("html.disable", true);
        panel.add(SwingControls.row(label));
        return label;
    }

    @Override public ModelArtifact exportSnapshot() { return artifact; }

    @Override public void save(Path target) throws IOException {
        origin = ModelFile.saveCopy(artifact, origin, target);
        artifact = origin.artifact();
        path = target;
        editor.modelChanged();
    }
}
