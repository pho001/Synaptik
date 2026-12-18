package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.OptionalValue;
import io.github.pho001.synaptik.execution.SequenceValue;
import io.github.pho001.synaptik.extensions.onnx.Onnx;
import io.github.pho001.synaptik.extensions.onnx.OnnxDocument;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.Component;
import java.awt.Container;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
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

    @Test void inferenceSessionExportOfPackagedOnnxTrainingOpensAsCaptured(@TempDir Path temp) throws Exception {
        var source = packedAddModel(temp, true);
        var token = Artifacts.versionToken(source);
        var input = HostValue.floats(Shape.of(2), 2, 3);
        var copy = temp.resolve("prediction.synmodel");
        var original = assertInstanceOf(ModelEditor.OnnxSource.class, ModelEditor.readSource(source, false));
        assertEquals("external_update",
                original.artifact().program().statefulTraining().orElseThrow().algorithms().getFirst().name());
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(source).compileInference()) {
            session.save(copy);
            var captured = assertInstanceOf(ModelEditor.Loaded.class, ModelEditor.readSource(copy, false));
            assertTrue(captured.artifact().program().statefulTraining().isEmpty());
            assertTrue(captured.revision().authoredSource().isEmpty());
            try (var reopened = Execution.on(runtime).load(copy).compileInference()) {
                assertArrayEquals(new float[]{3, 4}, reopened.run(List.of(input)).getFirst().toFloatArray());
            }
        }
        assertEquals(token, Artifacts.versionToken(source));
    }

    @Test void inferenceSessionPreservesOnnxOnlyForTheOriginalValuesAndBindings(@TempDir Path temp) throws Exception {
        var source = packedAddModel(temp, false);
        var snapshot = Artifacts.load(source);
        var token = Artifacts.versionToken(source);
        var shape = ((ValueType.Tensor) snapshot.program().inputTypes().getFirst()).descriptor().shape();
        var axis = assertInstanceOf(DynamicDimension.class, shape.dimension(0));
        var bindings = new ShapeBindings(Map.of(axis, 2L));
        var unchanged = temp.resolve("unchanged.synmodel");
        var changed = temp.resolve("changed.synmodel");
        var restored = temp.resolve("restored.synmodel");
        var specialized = temp.resolve("specialized.synmodel");
        var relabeled = temp.resolve("relabeled.synmodel");
        var input = HostValue.floats(Shape.of(2), 2, 3);
        var name = snapshot.state().schema().entries().getFirst().name();
        var replacement = StateSnapshot.of(snapshot.state().schema(),
                Map.of(name, HostValue.floats(Shape.scalar(), 7).toByteArray()));

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            try (var session = execution.load(source).constrainShapes(bindings).compileInference()) {
                session.save(unchanged);
                assertInstanceOf(ModelEditor.OnnxSource.class, ModelEditor.readSource(unchanged, false));
                session.restore(replacement);
                session.save(changed);
                assertInstanceOf(ModelEditor.Loaded.class, ModelEditor.readSource(changed, false));
                try (var reopened = execution.load(changed).compileInference()) {
                    assertArrayEquals(new float[]{9, 10}, reopened.run(List.of(input)).getFirst().toFloatArray());
                }
                session.restore(snapshot.state());
                session.save(restored);
                assertInstanceOf(ModelEditor.OnnxSource.class, ModelEditor.readSource(restored, false));
            }
            try (var session = execution.load(source).shapes(bindings).compileInference()) {
                session.save(specialized);
                var captured = assertInstanceOf(ModelEditor.Loaded.class, ModelEditor.readSource(specialized, false));
                assertEquals(bindings.dimensions(), captured.artifact().program().dimensions());
            }
        }
        var renamed = snapshot.program().withPortNames(List.of("new_features"), snapshot.program().outputNames());
        Artifacts.save(relabeled, new ModelArtifact(renamed, snapshot.state(), snapshot.storedValues()));
        assertEquals(List.of("new_features"),
                assertInstanceOf(ModelEditor.Loaded.class, ModelEditor.readSource(relabeled, false)).artifact().program().inputNames());
        assertEquals(token, Artifacts.versionToken(source));
        assertInstanceOf(ModelEditor.OnnxSource.class, ModelEditor.readSource(source, false));
    }

    @Test void interchangeSessionExportsChangedWeightsWithoutTheOldOnnxSource(@TempDir Path temp) throws Exception {
        var source = packedAddModel(temp, true);
        var original = Artifacts.load(source);
        var unchanged = temp.resolve("unchanged.synmodel");
        var changed = temp.resolve("changed.synmodel");
        var input = HostValue.floats(Shape.of(2), 2, 3);

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).statefulTraining(original)) {
            Artifacts.save(unchanged, session.artifact());
            assertInstanceOf(ModelEditor.OnnxSource.class, ModelEditor.readSource(unchanged, false));
            session.step(0, List.of(input));
            Artifacts.save(changed, session.artifact());
            var captured = assertInstanceOf(ModelEditor.Loaded.class, ModelEditor.readSource(changed, false));
            try (var resumed = Execution.on(runtime).statefulTraining(captured.artifact())) {
                assertArrayEquals(new float[]{9, 10}, resumed.predict(List.of(input)).getFirst().toFloatArray());
            }
        }
        assertInstanceOf(ModelEditor.OnnxSource.class, ModelEditor.readSource(source, false));
    }

    private static Path packedAddModel(Path directory, boolean trainable) throws IOException {
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("items")));
        var weight = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, weight.descriptor())));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(input.add(weight))).withInputs(List.of(input, weight)),
                schema, Map.of("weight", weight), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("features"), List.of("prediction"));
        if (trainable) {
            var next = weight.add(ScalarValue.float32(6));
            var step = StatefulTraining.capture(schema, Map.of(program.inputNames().getFirst(), input),
                    Map.of("weight", weight), Map.of("training_output", next), Map.of("weight", next));
            var initialize = StatefulTraining.capture(schema, Map.of(), Map.of("weight", weight), Map.of(),
                    Map.of("weight", Tensor.scalar(ScalarValue.float32(1))));
            program = program.withStatefulTraining(new StatefulTraining(schema, Map.of(),
                    List.of(new StatefulTraining.Algorithm("external_update", Optional.of(initialize), Optional.of(step)))));
        }
        var state = StateSnapshot.of(schema, Map.of("weight", HostValue.floats(Shape.scalar(), 1).toByteArray()));
        var onnx = directory.resolve("add.onnx");
        var embedded = directory.resolve("embedded.synmodel");
        Onnx.write(onnx, new ModelArtifact(program, state));
        OnnxDocument.open(onnx, false).saveSynaptik(embedded);
        return embedded;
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
