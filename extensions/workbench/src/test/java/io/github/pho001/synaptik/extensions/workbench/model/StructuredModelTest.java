package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.OptionalValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.extensions.onnx.OnnxDocument;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.Component;
import java.awt.Container;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.stream.Stream;
import javax.swing.JButton;
import javax.swing.JTextArea;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class StructuredModelTest {
    @Test void inspectsOrderedCompositePortsAndKeepsTheSavedCopyRunnable(@TempDir Path temp) throws Exception {
        var artifact = structuredArtifact();
        var program = artifact.program();
        var sequence = (ValueType.Sequence) ((ValueType.OptionalValue) program.inputTypes().getFirst()).element();
        var vector = (ValueType.Tensor) sequence.element();
        var count = (ValueType.Tensor) program.inputTypes().getLast();
        var source = temp.resolve("structured.synmodel");
        var copy = temp.resolve("copy.synmodel");
        var token = Artifacts.save(source, artifact);
        String optionalLabel = "Optional<Sequence<" + vector.descriptor() + ">>";
        var signature = List.of("Inputs", "samples · " + optionalLabel, "count · " + count.descriptor(),
                "Outputs", "count · " + count.descriptor(), "result · " + optionalLabel);

        for (var path : List.of(source, copy)) {
            var loaded = ModelEditor.readSource(path, false);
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
                    if (path.equals(source)) assertDoesNotThrow(() -> editor.save(copy));
                } finally { editor.close(); }
            });
        }
        assertEquals(token, Artifacts.versionToken(source));
        assertEquals(artifact.program(), Artifacts.load(copy).program());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(copy).compileInference()) {
            var value = HostValue.floats(Shape.of(2), -4, 2);
            var outputs = session.runValues(List.of(OptionalValue.of(sequence, SequenceValue.of(vector, List.of(value))),
                    HostValue.longs(Shape.scalar(), 7)));
            assertArrayEquals(new long[]{7}, ((HostValue) outputs.getFirst()).toLongArray());
            var rows = (SequenceValue) ((OptionalValue) outputs.getLast()).value().orElseThrow();
            assertArrayEquals(value.toFloatArray(), ((HostValue) rows.elements().getFirst()).toFloatArray());
        }
    }

    @Test void preservesTheOnnxEditorForACompositeArtifactWithEmbeddedSource(@TempDir Path temp) throws Exception {
        var onnx = temp.resolve("original.onnx");
        var embedded = temp.resolve("embedded.synmodel");
        Onnx.write(onnx, structuredArtifact());
        OnnxDocument.open(onnx, false).saveSynaptik(embedded);
        var loaded = ModelEditor.readSource(embedded, false);
        assertTrue(loaded.artifact().program().structuredInference().isPresent());
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(embedded, loaded, () -> {});
            try {
                assertTrue(editor.canSaveOnnx());
                assertTrue(editor.editable());
            } finally { editor.close(); }
        });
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
