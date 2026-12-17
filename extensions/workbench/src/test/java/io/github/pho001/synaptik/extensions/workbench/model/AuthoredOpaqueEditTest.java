package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.awt.Component;
import java.awt.Container;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.stream.Stream;
import javax.swing.JButton;
import javax.swing.JComponent;
import javax.swing.JLabel;
import javax.swing.JTextField;
import javax.swing.SwingUtilities;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class AuthoredOpaqueEditTest {
    private static final String BUFFER = "adjust/offset";
    private static final Shape DATA = Shape.of(2, 3, 2);
    private static final Shape INDEX = Shape.of(1);
    private static final HostValue SAVED_OFFSET = HostValue.floats(DATA, 1, 1, 2, 1, 3, 1, 4, 1, 5, 1, 6, 1);

    @Test void editsGatherAcrossReopenedDocumentsWithoutRebindingOpaqueState(@TempDir Path temp) throws Exception {
        var descriptor = SAVED_OFFSET.descriptor();
        var offset = Tensor.input(descriptor);
        var schema = new StateSchema(List.of(new StateEntry("offset", StateRole.BUFFER, descriptor)));
        var closed = new AtomicBoolean();
        var adjust = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema, Map.of("offset", offset),
                (inputs, state, mode) -> {
                    if (closed.get()) throw new AssertionError("Use the saved computation, not the Java callback");
                    var data = inputs.getFirst();
                    var previous = state.get("offset");
                    return mode == ForwardMode.TRAINING
                            ? new ForwardResult(List.of(data.sub(previous)), Map.of("offset", previous.add(data)))
                            : ForwardResult.of(data.add(previous));
                });
        var model = Model.builder().inputExact(descriptor).named("encoder").linear(2).then("adjust", adjust)
                .named("selected").gather("ids", 1).input("ids", new TensorDescriptor(DataType.INT64, INDEX))
                .named("head").linear(1).build();
        var authored = model.source().orElseThrow();
        var opaque = use(authored.structure(), "adjust");
        assertEquals("Opaque", opaque.layer().kind());
        assertEquals(List.of(new ModelStructure.StateUse("offset", BUFFER)), opaque.stateUses());
        closed.set(true);
        var initial = model.initialState(Map.of(
                "encoder/weight", HostValue.floats(Shape.of(2, 2), 1, 2, -1, 1).toByteArray(),
                "encoder/bias", HostValue.floats(Shape.of(2), 3, -2).toByteArray(),
                BUFFER, SAVED_OFFSET.toByteArray(),
                "head/weight", HostValue.floats(Shape.of(1, 2), 2, -1).toByteArray(),
                "head/bias", HostValue.floats(Shape.of(1), 5).toByteArray()));
        var original = temp.resolve("opaque.synmodel");
        var moved = temp.resolve("batch-axis.synmodel");
        var restored = temp.resolve("time-axis.synmodel");
        Artifacts.save(original, ModelPreparation.inference(model, initial));
        var originalBytes = Files.readAllBytes(original);

        editAxis(original, moved, "1", "0");
        editAxis(moved, restored, "0", "-2");
        assertArrayEquals(originalBytes, Files.readAllBytes(original));

        var inputs = List.of(HostValue.floats(DATA, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12), HostValue.longs(INDEX, 1));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            var execution = Execution.on(runtime);
            // Encoder rows are (8,-1), (14,-1), ..., (38,-1). The head computes 2*x-y+5
            // after adding the saved offsets in inference or subtracting them in training.
            assertExecution(execution, original, inputs, Shape.of(2, 1, 1), new float[]{37, 79}, new float[]{31, 61});
            assertExecution(execution, moved, inputs, Shape.of(1, 3, 1), new float[]{65, 79, 93}, new float[]{51, 61, 71});
            assertExecution(execution, restored, inputs, Shape.of(2, 1, 1), new float[]{37, 79}, new float[]{31, 61});
        }
        for (var file : List.of(original, moved, restored)) {
            var saved = Artifacts.load(file);
            var source = saved.program().source().orElseThrow();
            assertEquals(authored.stateSlots(), source.stateSlots(), file.toString());
            assertEquals(initial.schema(), saved.state().schema(), file.toString());
            for (var entry : initial.schema().entries())
                assertEquals(-1L, initial.data(entry.name()).mismatch(saved.state().data(entry.name())), entry.name());
            for (var name : List.of("encoder", "adjust", "selected", "head"))
                assertEquals(use(authored.structure(), name).useId(), use(source.structure(), name).useId(), name);
            assertEquals(opaque.stateUses(), use(source.structure(), "adjust").stateUses());
        }
        var restoredDefinition = ModelRevision.open(Artifacts.load(restored)).definition();
        assertEquals("-2", use(restoredDefinition, "selected").attributes().get("axis"));
    }

    private static void editAxis(Path from, Path to, String before, String after) throws Exception {
        var opened = ModelEditor.readSource(from, false);
        SwingUtilities.invokeAndWait(() -> {
            var editor = new ModelEditor(from, opened, () -> {});
            try {
                assertTrue(editor.editable());
                control(editor.view(), JButton.class, "adjust").doClick(0);
                // Data, the saved buffer and model input all have the same descriptor. Only the
                // encoder provides this inlet; the inspector must not invent a state or mode source.
                assertEquals(List.of("← encoder"), incoming(editor));
                control(editor.view(), JButton.class, "selected").doClick(0);
                assertEquals(List.of("← adjust", "← ids"), incoming(editor));
                var axis = control(editor.parameters, JTextField.class, "Axis");
                assertEquals(before, axis.getText());
                axis.setText(after);
                control(editor.parameters, JButton.class, "Apply axis").doClick(0);
                assertTrue(editor.needsSave());
                control(editor.view(), JButton.class, "adjust").doClick(0);
                assertEquals(List.of("← encoder"), incoming(editor));
                assertDoesNotThrow(() -> editor.save(to));
                assertFalse(editor.needsSave());
            } finally {
                editor.close();
            }
        });
    }

    private static void assertExecution(Execution execution, Path file, List<HostValue> inputs, Shape shape,
                                        float[] expectedInference, float[] expectedTraining) throws Exception {
        var saved = Artifacts.load(file);
        try (var session = execution.load(saved).compileInference()) {
            var output = session.run(inputs).getFirst();
            assertEquals(new TensorDescriptor(DataType.FLOAT32, shape), output.descriptor(), file.toString());
            assertArrayEquals(expectedInference, output.toFloatArray(), file.toString());
        }
        var reopened = Model.fromSource(saved.program().source().orElseThrow(), saved.state());
        var values = inputs.stream().map(value -> Tensor.input(value.descriptor())).toList();
        var bindings = new HashMap<Tensor, HostValue>();
        for (int i = 0; i < inputs.size(); i++) bindings.put(values.get(i), inputs.get(i));
        for (var entry : saved.state().schema().entries())
            bindings.put(reopened.stateInputs().get(entry.name()), HostValue.copyOf(entry.descriptor(), saved.state().data(entry.name())));
        assertTrue(reopened.forward(values, ForwardMode.INFERENCE).updates().isEmpty());
        var training = reopened.forward(values, ForwardMode.TRAINING);
        assertEquals(Set.of(BUFFER), training.updates().keySet(), file.toString());
        var result = execution.compute(List.of(training.output(), training.updates().get(BUFFER)), bindings);
        assertEquals(new TensorDescriptor(DataType.FLOAT32, shape), result.getFirst().descriptor(), file.toString());
        assertArrayEquals(expectedTraining, result.getFirst().toFloatArray(), file.toString());
        assertEquals(SAVED_OFFSET.descriptor(), result.getLast().descriptor());
        assertArrayEquals(HostValue.floats(DATA, 9, 0, 16, 0, 23, 0, 30, 0, 37, 0, 44, 0).toByteArray(),
                result.getLast().toByteArray(), file.toString());
    }

    private static ModelStructure use(ModelStructure root, String name) {
        return root.children().stream().filter(child -> child.layer().name().equals(name)).findFirst().orElseThrow();
    }

    private static List<String> incoming(ModelEditor editor) {
        return components(editor.connections).filter(JLabel.class::isInstance).map(JLabel.class::cast).map(JLabel::getText)
                .filter(text -> text.startsWith("← ")).toList();
    }

    private static <T extends JComponent> T control(Component root, Class<T> type, String name) {
        return components(root).filter(type::isInstance).map(type::cast)
                .filter(item -> name.equals(item.getAccessibleContext().getAccessibleName())).findFirst()
                .orElseThrow(() -> new AssertionError("Missing control: " + name));
    }

    private static Stream<Component> components(Component component) {
        return Stream.concat(Stream.of(component), component instanceof Container parent
                ? Arrays.stream(parent.getComponents()).flatMap(AuthoredOpaqueEditTest::components) : Stream.empty());
    }
}
