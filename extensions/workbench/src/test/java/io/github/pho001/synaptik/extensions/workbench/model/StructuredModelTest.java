package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.Component;
import java.awt.Container;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import javax.swing.JButton;
import javax.swing.JTextArea;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class StructuredModelTest {
    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void inspectsOrderedCompositePortsBeforeAndAfterNativeSave(boolean imported, @TempDir Path temp) throws Exception {
        var artifact = structuredArtifact();
        var program = artifact.program();
        var sequence = (ValueType.Sequence) ((ValueType.OptionalValue) program.inputTypes().getFirst()).element();
        var vector = (ValueType.Tensor) sequence.element();
        var count = (ValueType.Tensor) program.inputTypes().getLast();
        var source = temp.resolve(imported ? "structured.onnx" : "structured.synmodel");
        var copy = temp.resolve("copy.synmodel");
        if (imported) Onnx.write(source, artifact);
        else Artifacts.save(source, artifact);
        var original = assertInstanceOf(ModelEditor.StructuredSource.class, ModelEditor.readSource(source, false));
        assertEquals(imported, original.origin() == null);
        String optionalLabel = "Optional<Sequence<" + vector.descriptor() + ">>";
        var signature = List.of("Inputs", "samples · " + optionalLabel, "count · " + count.descriptor(),
                "Outputs", "count · " + count.descriptor(), "result · " + optionalLabel);

        for (var path : List.of(source, copy)) {
            var loaded = path.equals(source) ? original
                    : assertInstanceOf(ModelEditor.StructuredSource.class, ModelEditor.readSource(path, false));
            assertEquals(original.artifact().program(), loaded.artifact().program());
            SwingUtilities.invokeAndWait(() -> {
                var editor = new ModelEditor(path, loaded, () -> {});
                try {
                    editor.replaceNetworkWith(() -> fail("A structured graph is not a tensor network"));
                    var ports = components(editor.view()).filter(JTextArea.class::isInstance).map(JTextArea.class::cast)
                            .filter(area -> "Structured model ports".equals(area.getAccessibleContext().getAccessibleName()))
                            .findFirst().orElseThrow();
                    assertEquals(signature, ports.getText().lines()
                            .filter(line -> line.contains(" · ") || line.equals("Inputs") || line.equals("Outputs")).toList());
                    assertFalse(ports.isEditable());
                    assertFalse(editor.editable());
                    assertFalse(components(editor.view()).filter(JButton.class::isInstance).map(JButton.class::cast)
                            .anyMatch(button -> "Replace network…".equals(button.getText())));
                    if (path.equals(source)) {
                        assertNull(editor.path());
                        assertDoesNotThrow(() -> editor.save(copy));
                        assertEquals(copy, editor.path());
                    }
                } finally { editor.close(); }
            });
            if (imported && path.equals(source)) Files.delete(source);
        }
    }

    private static ModelArtifact structuredArtifact() {
        var vector = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(2)));
        var optional = new ValueType.OptionalValue(new ValueType.Sequence(vector));
        var samples = new StructuredGraph.Port("samples", optional);
        var countType = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.scalar()));
        var count = new StructuredGraph.Port("count", countType);
        var result = new StructuredGraph.Port("result", optional);
        var identity = new StructuredGraph.Builtin(StructuredGraph.Kind.IDENTITY, List.of(samples.name()),
                List.of(result), 0, false);
        var state = new StateSchema(List.of());
        var block = new StructuredGraph.Block(List.of(samples, count), List.of(identity), List.of(count, result));
        return new ModelArtifact(ModelProgram.structured(new StructuredGraph(block, state)), StateSnapshot.of(state, Map.of()));
    }

    private static Stream<Component> components(Component component) {
        return component instanceof Container container
                ? Stream.concat(Stream.of(component), Arrays.stream(container.getComponents()).flatMap(StructuredModelTest::components))
                : Stream.of(component);
    }
}
