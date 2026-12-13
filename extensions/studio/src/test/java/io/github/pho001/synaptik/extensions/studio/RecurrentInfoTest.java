package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class RecurrentInfoTest {
    @Test void denseRecurrentCardsAndInspectorCountTimeRatherThanBatchFeaturesOrHiddenUnits() {
        var models = List.of(Model.builder().input(DataType.FLOAT32, 12, 4, 16).rnn(8).build(),
                Model.builder().input(DataType.FLOAT32, 12, 4, 16).gru(8).build(),
                Model.builder().input(DataType.FLOAT32, 12, 4, 16).lstm(8).build());
        for (var model : models) {
            var layer = model.structure().children().getFirst();
            assertTrue(card(layer).body().contains("time steps: 12"));
            assertTrue(ModelDetails.block(layer, List.of()).lines().contains("Time steps: 12"));
            var diagram = NnDiagrams.of(model.structure(), false, model.schema());
            for (boolean horizontal : List.of(false, true)) {
                var canvas = MermaidRenderer.render(diagram, horizontal);
                var box = canvas.box(2);
                assertTrue(canvas.lines().get(box.y() + 3).contains("time steps: 12"));
            }
        }
    }

    @Test void lstmInspectorShowsLengthsBeforeExternalHiddenAndCellStates() {
        var options = new RecurrentOptions(8, RecurrentDirection.FORWARD, RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT);
        var model = Model.builder().input(DataType.FLOAT32, 12, 4, 16).lstm(options).build();
        var layer = model.structure().children().getFirst();
        assertEquals("Lengths", ModelBuilderDraft.inputLabel(layer.layer().kind(), 1));
        assertTrue(ModelDetails.block(layer, List.of()).lines().contains("input[1]: int64[4]"));
        assertEquals(model.inputDescriptors(), layer.layer().inputs());
    }

    @Test void lengthAwareLayersAndRecurrentIrDistinguishMaximumFromActiveRuntimeLengths() {
        var model = Model.builder().input(DataType.FLOAT32, 12, 4, 16).lstm(new RecurrentOptions(8, SequenceLengths.SHARED_INPUT)).build();
        var layer = model.structure().children().getFirst();
        assertTrue(card(layer).body().contains("time steps: 12 (max)"));
        assertTrue(ModelDetails.block(layer, List.of()).lines().contains("Active steps: Runtime lengths per sample"));
        var document = capture(model);
        var region = document.roots().getFirst();
        int index = index(region, GraphOperation.Primitive.class);
        // Find the recurrent producer, rather than the zero initial-state constants.
        while (!(region.graph().nodes().get(index).operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof StructuredOperation.Lstm)) index++;
        assertTrue(operationCard(region, index).body().contains("time steps: 12 (max)"));
        assertTrue(ModelDetails.operation(document, region, index).lines().contains("Time steps: 12 (max)"));
    }

    @Test void scanUsesItsDeclaredSequencePortAndAxisAndCapturedIrUsesNormalizedTimeMajorPort() {
        var carry = descriptor(4, 3);
        var step = Model.define(PrecisionPolicy.FLOAT32, List.of(carry, carry, carry), new StateSchema(List.of()),
                Map.of(), (inputs, state, mode) -> ForwardResult.of(List.of(inputs.get(0).add(inputs.get(2)), inputs.get(1))));
        for (int axis : new int[]{1, -2}) {
            var model = ControlFlow.scan("scan", step, 2, List.of(descriptor(4, 6, 3)), axis, true);
            assertTrue(card(model.structure()).body().contains("time steps: 6"));
            assertTrue(ModelDetails.block(model.structure(), List.of()).lines().contains("Time steps: 6"));
            var document = capture(model);
            var region = document.roots().getFirst();
            int index = index(region, GraphOperation.Scan.class);
            assertTrue(operationCard(region, index).body().contains("time steps: 6"));
            assertTrue(ModelDetails.operation(document, region, index).lines().contains("Time steps: 6"));
        }
    }

    @Test void whileNeverTreatsCarryShapeAsAnIterationCountEvenForAConstantPredicate() {
        var carry = descriptor(12, 4);
        var body = Model.define(PrecisionPolicy.FLOAT32, List.of(carry), new StateSchema(List.of()), Map.of(),
                (inputs, state, mode) -> ForwardResult.of(inputs));
        var model = ControlFlow.whileLoop("while", 1, inputs -> Tensor.scalar(ScalarValue.bool(false)), body);
        assertTrue(card(model.structure()).body().contains("iterations: dynamic (condition)"));
        var document = capture(model);
        var region = document.roots().getFirst();
        int index = index(region, GraphOperation.While.class);
        assertTrue(operationCard(region, index).body().contains("iterations: dynamic (condition)"));
        assertTrue(ModelDetails.operation(document, region, index).lines().contains("Iterations: dynamic (condition)"));
    }

    @Test void symbolicOrUndeclaredTimeRemainsExplicitAndOrdinaryRankThreeLayersAreNotRecurrent() {
        var symbolic = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("T"),
                new StaticDimension(4), new StaticDimension(16)));
        assertTrue(card(structure("LSTM", List.of(symbolic), Map.of())).body().contains("time steps: T (runtime)"));
        assertTrue(card(structure("Scan", List.of(descriptor(4, 3)), Map.of())).body().contains("time steps: unknown"));
        assertTrue(card(structure("Scan", List.of(descriptor(4, 3)), Map.of("carryCount", "0", "sequenceAxis", "3")))
                .body().contains("time steps: unknown"));
        assertTrue(RecurrentInfo.of(structure("Linear", List.of(symbolic), Map.of())).isEmpty());
        assertTrue(card(structure("LSTM", List.of(descriptor(0, 4, 16)), Map.of())).body().contains("time steps: 0"));
    }

    private static ArtifactInspection capture(Model model) {
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        var declarations = new ArrayList<>(inputs);
        declarations.addAll(model.stateInputs().values());
        var graph = StateCapture.capture(CaptureRequest.forward(model.forward(inputs)).withInputs(declarations),
                model.schema(), model.stateInputs(), Map.of());
        return ArtifactInspection.from(new ModelArtifact(new ModelProgram(graph, Optional.empty(), Map.of(),
                Optional.empty(), Optional.of(model.structure())), model.initialState()), null, "recurrence");
    }
    private static int index(ArtifactInspection.Region region, Class<? extends GraphOperation> type) {
        for (int i = 0; i < region.graph().nodes().size(); i++)
            if (type.isInstance(region.graph().nodes().get(i).operation())) return i;
        throw new AssertionError("Missing " + type.getSimpleName());
    }
    private static MermaidCard operationCard(ArtifactInspection.Region region, int index) {
        return MermaidCard.of(0, new MermaidDiagram.Node("operation", MermaidDiagram.Shape.BOX, new MermaidDiagram.Operation(region, index)));
    }
    private static MermaidCard card(ModelStructure structure) {
        return MermaidCard.of(0, new MermaidDiagram.Node("block", MermaidDiagram.Shape.BOX, new MermaidDiagram.Block(structure)));
    }
    private static ModelStructure structure(String kind, List<TensorDescriptor> inputs, Map<String, String> attributes) {
        return new ModelStructure(new LayerInfo("block", kind, inputs, inputs, List.of()), List.of(), attributes);
    }
    private static TensorDescriptor descriptor(long... dimensions) { return new TensorDescriptor(DataType.FLOAT32, Shape.of(dimensions)); }
}
