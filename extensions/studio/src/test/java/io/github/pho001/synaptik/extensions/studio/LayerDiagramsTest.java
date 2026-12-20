package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

class LayerDiagramsTest {
    @Test void lstmShowsIfgoGatesAndBothCarryPathsAsOneActiveCellWithoutChangingStoredStructure() {
        var model = Model.builder().input(DataType.FLOAT32, 12, 4, 16).named("lstm").lstm(8).build();
        var layer = model.structure().children().getFirst();
        var outputs = List.copyOf(layer.children());
        assertEquals(List.of("finalHidden", "finalCell"),
                outputs.stream().map(output -> output.attributes().get("outputRole")).toList());
        var diagram = LayerDiagrams.of(layer);
        assertTrue(diagram.note().contains("one active time step; time steps: 12"));
        assertEquals("[4,32]", value(diagram, "packed preactivations").shape());
        assertEquals("z_i = z[:,0:8]", value(diagram, "input gate i input").equation());
        assertEquals("z_f = z[:,8:16]", value(diagram, "forget gate f input").equation());
        assertEquals("z_g = z[:,16:24]", value(diagram, "candidate g input").equation());
        assertEquals("z_o = z[:,24:32]", value(diagram, "output gate o input").equation());
        assertEdge(diagram, "c_prev", "retained memory");
        assertEdge(diagram, "forget gate f", "retained memory");
        assertEdge(diagram, "input gate i", "new memory");
        assertEdge(diagram, "candidate g", "new memory");
        assertEdge(diagram, "cell update", "c_t");
        assertEdge(diagram, "cell update", "cell activation");
        assertEdge(diagram, "output gate o", "hidden update");
        assertEquals("h = o * a", value(diagram, "hidden update").equation());
        assertEquals(outputs, layer.children(), "logical expansion must preserve the declared LSTM results");
        assertCanvas(diagram);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void renamedAuthoredLstmKeepsTheBiasInItsReopenedCellEquations(boolean cell, @TempDir Path temp) throws Exception {
        var model = cell
                ? Recurrent.lstmCell("memory", new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 4)), 5,
                        PrecisionPolicy.FLOAT32, InitializationOptions.defaults(23))
                : Model.builder().input(DataType.FLOAT32, 3, 2, 4).named("memory").lstm(5).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var use = original.definition().children().getFirst().useId().orElseThrow();
        var path = temp.resolve("renamed.synmodel");
        Artifacts.save(path, original.withUseName(use, "encoder").build(true).artifact());

        var renamed = ModelRevision.open(Artifacts.load(path)).definition().children().getFirst();
        var diagram = LayerDiagrams.of(renamed);
        assertEquals("Internal: LSTM / encoder", diagram.title());
        assertEdge(diagram, "bias", "input bias");
        assertEdge(diagram, "input bias", "packed preactivations");
    }

    @Test void gruUsesResetAfterHiddenProjectionAndItsOwnUpdateConvention() {
        var model = Model.builder().input(DataType.FLOAT32, 3, 2, 5).gru(7).build();
        var diagram = LayerDiagrams.of(model.structure().children().getFirst());
        assertEdge(diagram, "hidden projection", "candidate recurrent");
        assertEdge(diagram, "candidate recurrent", "reset after projection");
        assertEdge(diagram, "reset r", "reset after projection");
        assertEdge(diagram, "reset after projection", "candidate preactivation");
        assertEquals("h_n = hp[:,14:21]", value(diagram, "candidate recurrent").equation());
        assertEquals("delta = h_prev - n", value(diagram, "hidden difference").equation());
        assertEquals("h = n + weighted", value(diagram, "hidden update").equation());
        assertCanvas(diagram);
    }

    @Test void linearRespectsOptionalBiasAndRnnShowsItsTanhRecurrence() {
        for (boolean bias : List.of(false, true)) {
            var model = Model.builder().input(DataType.FLOAT32, 4, 16).linear(8, bias).build();
            var diagram = LayerDiagrams.of(model.structure().children().getFirst());
            assertEquals(bias, diagram.nodes().stream().anyMatch(node ->
                    node.target() instanceof MermaidDiagram.Computation value && value.name().equals("bias")));
            assertEquals("[8,16]", value(diagram, "W").shape());
            assertCanvas(diagram);
        }
        var model = Model.builder().input(DataType.FLOAT32, 3, 2, 5).rnn(7).build();
        var diagram = LayerDiagrams.of(model.structure().children().getFirst());
        assertEquals("h = tanh(z)", value(diagram, "hidden activation").equation());
        assertEdge(diagram, "h_prev", "hidden projection");
        assertCanvas(diagram);
    }

    @Test void capturedRecurrentPrimitivesOfferInternalEquationsWithoutInventingAnIrChildRegion() {
        var model = Model.builder().input(DataType.FLOAT32, 3, 2, 5).lstm(7).build();
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var declarations = new ArrayList<>(inputs);
        declarations.addAll(model.stateInputs().values());
        var captured = StateCapture.capture(CaptureRequest.forward(model.forward(inputs)).withInputs(declarations),
                model.schema(), model.stateInputs(), Map.of());
        var region = new ArtifactInspection.Region("inference", captured.graph().graph());
        int index = 0;
        while (!(region.graph().nodes().get(index).operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof StructuredOperation.Lstm)) index++;
        assertTrue(LayerDiagrams.supports(region, index));
        var diagram = LayerDiagrams.of(region, index);
        assertTrue(diagram.note().contains("time steps: 3 (max)"));
        assertEquals("[2,7]", value(diagram, "h_t").shape());
        var node = new MermaidDiagram.Node("LSTM", MermaidDiagram.Shape.BOX, new MermaidDiagram.Operation(region, index));
        assertTrue(MermaidCard.of(0, node).body().contains("internal operations  [g]"));
        assertTrue(ModelDetails.target(null, value(diagram, "cell update")).lines().contains("Equation: c_t = retained + update"));
    }

    @Test void unknownLeavesStayOpaqueAndDeclaredChildrenAlwaysTakePrecedence() {
        var model = Model.builder().input(DataType.FLOAT32, 3, 2, 5).lstm(7).build();
        var leaf = model.structure().children().getFirst();
        assertTrue(LayerDiagrams.supports(leaf));
        var declared = new ModelStructure(leaf.layer(), List.of(leaf), leaf.attributes());
        assertFalse(LayerDiagrams.supports(declared));
        var custom = Model.builder().input(DataType.FLOAT32, 3, 2, 5).then(Tensor::tanh).build().structure().children().getFirst();
        assertFalse(LayerDiagrams.supports(custom));
        assertThrows(IllegalArgumentException.class, () -> LayerDiagrams.of(custom));
    }

    private static int index(MermaidDiagram diagram, String name) {
        for (int i = 0; i < diagram.nodes().size(); i++)
            if (diagram.nodes().get(i).target() instanceof MermaidDiagram.Computation value && value.name().equals(name)) return i;
        throw new AssertionError("Missing logical operation " + name);
    }
    private static MermaidDiagram.Computation value(MermaidDiagram diagram, String name) {
        return (MermaidDiagram.Computation) diagram.nodes().get(index(diagram, name)).target();
    }
    private static void assertEdge(MermaidDiagram diagram, String from, String to) {
        assertTrue(diagram.edges().stream().anyMatch(edge -> edge.from() == index(diagram, from) && edge.to() == index(diagram, to)), from + " -> " + to);
    }
    private static void assertCanvas(MermaidDiagram diagram) {
        for (boolean horizontal : List.of(false, true)) {
            var canvas = MermaidRenderer.render(diagram, horizontal);
            for (int i = 0; i < diagram.nodes().size(); i++) {
                var card = MermaidCard.of(i, diagram.nodes().get(i));
                var box = canvas.box(i);
                assertTrue(canvas.lines().get(box.y() + 1).contains(card.header()));
                for (int row = 0; row < card.body().size(); row++)
                    assertTrue(canvas.lines().get(box.y() + 3 + row).contains(card.body().get(row)));
            }
        }
    }
}
