package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ValueType;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import javax.swing.BorderFactory;
import javax.swing.JComponent;
import javax.swing.JScrollPane;
import javax.swing.JTextArea;

/** A structured program has a public value signature, not an editable NN hierarchy. */
final class StructuredModel implements ModelEditor.DocumentContent {
    private final ModelEditor editor;
    private final JScrollPane view;
    private ModelArtifact artifact;
    private ModelFile.Origin origin;
    private Path path;

    StructuredModel(ModelEditor editor, ModelEditor.StructuredSource source) {
        this.editor = editor;
        artifact = source.artifact();
        origin = source.origin();
        var program = artifact.program();
        var text = new StringBuilder("Structured inference\n\n");
        appendPorts(text, "Inputs", program.inputNames(), program.inputTypes());
        text.append('\n');
        appendPorts(text, "Outputs", program.outputNames(), program.outputTypes());
        var ports = new JTextArea(text.toString());
        ports.setEditable(false);
        ports.setBorder(BorderFactory.createEmptyBorder(12, 12, 12, 12));
        ports.setCaretPosition(0);
        ports.getAccessibleContext().setAccessibleName("Structured model ports");
        view = new JScrollPane(ports);
        editor.status.setText("Structured model · read only. Save As creates a .synmodel copy.");
    }

    private static void appendPorts(StringBuilder text, String heading, List<String> names, List<ValueType> types) {
        text.append(heading).append('\n');
        if (names.isEmpty()) text.append("None\n");
        for (int i = 0; i < names.size(); i++) {
            text.append(names.get(i)).append(" · ").append(describe(types.get(i))).append('\n');
        }
    }

    private static String describe(ValueType type) {
        return switch (type) {
            case ValueType.Tensor tensor -> tensor.descriptor().toString();
            case ValueType.Sequence sequence -> "Sequence<" + describe(sequence.element()) + ">";
            case ValueType.OptionalValue optional -> "Optional<" + describe(optional.element()) + ">";
            case ValueType.Associative map -> "Map<" + map.key() + ", " + describe(map.element()) + ">";
            case ValueType.Sparse sparse -> "Sparse<" + sparse.descriptor() + ">";
            case ValueType.SparseSpecial sparse -> "Sparse<" + describe(sparse.tensor()) + ">";
            case ValueType.Text text -> "STRING " + text.shape();
            case ValueType.Complex complex -> complex.precision() + " " + complex.shape();
        };
    }

    @Override public JComponent canvas() { return view; }
    @Override public boolean editable() { return false; }
    @Override public Path path() { return path; }
    @Override public boolean needsSave() { return false; }

    @Override public void save(Path target) throws IOException {
        var destination = ModelFile.documentPath(target);
        var copy = ModelFile.forSaveAs(artifact, origin, destination);
        var version = ModelFile.publish(origin.path(), origin.version(), destination, copy);
        origin = new ModelFile.Origin(destination, version, copy);
        artifact = copy;
        path = target;
        editor.modelChanged();
    }
}
