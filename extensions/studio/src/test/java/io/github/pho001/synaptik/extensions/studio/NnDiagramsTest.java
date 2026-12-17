package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class NnDiagramsTest {
    private static final TensorDescriptor F32 = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());

    @Test void sharedRepeatedBlocksHaveOneCanonicalStateBoxAndDistinctReferencesWithoutReplay() {
        var calls = new AtomicInteger();
        var block = Model.define(PrecisionPolicy.FLOAT32, List.of(F32),
                new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, F32))),
                Map.of("weight", Tensor.input(F32)), (inputs, state, mode) -> {
                    calls.incrementAndGet();
                    return ForwardResult.of(inputs.getFirst().add(state.get("weight")));
                });
        var repeat = ControlFlow.repeat("repeat", 3, block);
        int before = calls.get();
        var diagram = NnDiagrams.of(repeat.structure(), true);
        assertEquals(before, calls.get());
        var states = diagram.nodes().stream().filter(node -> node.target() instanceof MermaidDiagram.State).toList();
        assertEquals(1, states.size());
        assertEquals(repeat.schema().entries().getFirst().name(), ((MermaidDiagram.State) states.getFirst().target()).name());
        assertEquals(3, diagram.edges().stream().filter(MermaidDiagram.Edge::dotted).count());
        assertEquals(3, diagram.nodes().stream().filter(node -> node.target() instanceof MermaidDiagram.Block).count());
        assertCanvas(diagram);
        assertFalse(NnDiagrams.of(repeat.structure(), false).nodes().stream()
                .anyMatch(node -> node.target() instanceof MermaidDiagram.State));
    }

    @Test void actualConditionalMetadataRoutesOriginalInputsToBranchesNotPredicateTensors() {
        Model identity = pure(List.of(F32), (inputs, state, mode) -> ForwardResult.of(inputs));
        Model choice = ControlFlow.conditional("choice", inputs -> Tensor.scalar(ScalarValue.bool(true)), identity, identity);
        var diagram = NnDiagrams.of(choice.structure(), false);
        int predicate = block(diagram, choice.structure().children().get(0));
        int yes = block(diagram, choice.structure().children().get(1));
        int no = block(diagram, choice.structure().children().get(2));
        int decision = index(diagram, "Predicate result");
        assertEdge(diagram, predicate, decision, "scalar BOOL");
        assertEdge(diagram, decision, yes, "true route");
        assertEdge(diagram, decision, no, "false route");
        assertEdge(diagram, 0, yes, "branch inputs");
        assertEdge(diagram, 0, no, "branch inputs");
        assertTrue(diagram.edges().stream().noneMatch(edge -> edge.from() == predicate && (edge.to() == yes || edge.to() == no)));
        assertCanvas(diagram);
    }

    @Test void actualWhileAndScanMetadataKeepCarryFeedbackExitAndSequenceDirection() {
        Model identity = pure(List.of(F32), (inputs, state, mode) -> ForwardResult.of(inputs));
        Model loop = ControlFlow.whileLoop("loop", 1, inputs -> Tensor.scalar(ScalarValue.bool(false)), identity);
        var whileDiagram = NnDiagrams.of(loop.structure(), false);
        int condition = block(whileDiagram, loop.structure().children().get(0));
        int body = block(whileDiagram, loop.structure().children().get(1));
        int carry = index(whileDiagram, "Current carry (1)");
        int next = index(whileDiagram, "Next carry (1)");
        assertEdge(whileDiagram, carry, condition, "current carry");
        assertEdge(whileDiagram, body, next, "next carry");
        assertEdge(whileDiagram, next, carry, "iteration feedback");
        assertTrue(whileDiagram.edges().stream().anyMatch(edge -> edge.to() == 1 && edge.label().contains("zero iterations")));
        Model step = pure(List.of(F32, F32), (inputs, state, mode) ->
                ForwardResult.of(List.of(inputs.get(0).add(inputs.get(1)), inputs.get(1))));
        Model scan = ControlFlow.scan("scan", step, 1,
                List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(3))), 0, true);
        var scanDiagram = NnDiagrams.of(scan.structure(), false);
        int stepBox = block(scanDiagram, scan.structure().children().getFirst());
        assertEdge(scanDiagram, stepBox, index(scanDiagram, "Next state"), "next carry");
        assertTrue(scanDiagram.edges().stream().anyMatch(edge -> edge.from() == index(scanDiagram, "Next state")
                && edge.to() == index(scanDiagram, "Current state") && edge.feedback()));
        assertEdge(scanDiagram, stepBox, index(scanDiagram, "Stacked outputs (all steps)"), "time-major emissions");
        assertTrue(scanDiagram.note().contains("reverse"));
        for (var diagram : List.of(whileDiagram, scanDiagram)) assertCanvas(diagram);
    }

    @Test void scanSeparatesSequenceSlicesAndStateAndDoesNotDrawAnImpossibleEmptySequenceBypass() {
        Model step = pure(List.of(F32, F32), (inputs, state, mode) -> ForwardResult.of(inputs.get(0).add(inputs.get(1))));
        for (int steps : new int[]{0, 1, 6}) {
            var model = ControlFlow.scan("scan", step, 1, List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(steps))), 0, false);
            var diagram = NnDiagrams.of(model.structure(), false);
            assertTrue(diagram.edges().stream().noneMatch(edge -> edge.from() == edge.to()));
            assertEquals(steps > 1 ? 1 : 0, diagram.edges().stream().filter(MermaidDiagram.Edge::feedback).count());
            int initial = index(diagram, "Initial state"), result = index(diagram, "Final state");
            int body = block(diagram, model.structure().children().getFirst());
            if (steps == 0) {
                assertEdge(diagram, initial, result, "initial carry: zero time steps");
                assertTrue(diagram.edges().stream().noneMatch(edge -> edge.to() == body));
                assertTrue(MermaidCard.of(body, diagram.nodes().get(body)).body().contains("not executed (empty sequence)"));
            } else {
                assertTrue(diagram.nodes().stream().noneMatch(node -> node.label().toLowerCase().contains("empty")));
                assertEdge(diagram, initial, index(diagram, "Current state"), "initial carry");
                assertEdge(diagram, index(diagram, "Sequence slice at t"), body, "sequence slice");
                assertEdge(diagram, index(diagram, "Next state"), result, "final carry after last time step");
                assertTrue(diagram.edges().stream().noneMatch(edge -> edge.from() == initial && edge.to() == result));
            }
            assertCanvas(diagram);
            if (steps == 6) for (boolean horizontal : List.of(false, true))
                assertFalse(String.join("\n", MermaidRenderer.render(diagram, horizontal).lines()).contains("╪"),
                        "state and sequence inputs should keep their order without crossing");
        }
    }

    @Test void cardsShowEveryBoundaryPortAndUseLocalNamesWithoutLosingTheCanonicalMetadata() {
        var vector = new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 4));
        var sequence = new TensorDescriptor(DataType.FLOAT32, Shape.of(6, 1, 4));
        var boundary = new MermaidDiagram.Node("Scope inputs (2)", MermaidDiagram.Shape.BOX,
                new MermaidDiagram.Boundary("inputs", List.of(vector, sequence)));
        assertEquals(List.of("0: f32[1,4]", "1: f32[6,1,4]"), MermaidCard.of(0, boundary).body());
        var name = "scan-6-time-steps/step/recurrent-step";
        var structure = new ModelStructure(new LayerInfo(name, "Sequential", List.of(vector), List.of(vector), List.of()), List.of(), Map.of());
        var card = MermaidCard.of(2, new MermaidDiagram.Node(name, MermaidDiagram.Shape.BOX, new MermaidDiagram.Block(structure)));
        assertEquals("N2: Sequential · recurrent-step", card.header());
        assertTrue(ModelDetails.block(structure, List.of()).lines().contains("Name: " + name));
    }

    @Test void authoredOpaqueLeafStillShowsItsPortsAndCanonicalState() {
        var offset = new StateEntry("offset", StateRole.BUFFER, F32);
        var custom = Model.define(PrecisionPolicy.FLOAT32, List.of(F32), new StateSchema(List.of(offset)),
                Map.of("offset", Tensor.input(F32)),
                (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().add(state.get("offset"))));
        var model = Model.builder().inputExact(F32).then("custom", custom).build();
        var leaf = model.source().orElseThrow().structure().children().getFirst();
        var diagram = NnDiagrams.authoredOutline(leaf, true, model.schema());
        int use = block(diagram, leaf);
        assertEdge(diagram, 0, use, "opaque inputs");
        assertEdge(diagram, use, 1, "opaque outputs");
        int state = index(diagram, "State: custom/offset");
        assertEdge(diagram, state, use, "declared state reference");
        assertEquals(new MermaidDiagram.State("custom/offset"), diagram.nodes().get(state).target());
    }

    @Test void unknownDeepScopesAreContainmentOnlyAndNeverRecursivelyFlattened() {
        ModelStructure deep = structure("bottom", "Custom", List.of(), Map.of());
        for (int i = 0; i < 20_000; i++) deep = structure("scope" + i, "Custom", List.of(deep), Map.of());
        var diagram = NnDiagrams.of(deep, true);
        assertEquals(4, diagram.nodes().size());
        assertEquals(1, diagram.edges().stream().filter(MermaidDiagram.Edge::dotted).count());
        int root = block(diagram, deep), child = block(diagram, deep.children().getFirst());
        assertTrue(diagram.edges().stream().anyMatch(edge -> edge.from() == root && edge.to() == child && edge.dotted()));
        assertTrue(diagram.edges().stream().noneMatch(edge -> edge.from() == child && !edge.dotted()));
        assertTrue(diagram.source(false).length() < 2000);
    }

    @Test void residualProjectionAndZeroRepeatKeepDeclaredRoutes() {
        var leaf = structure("child", "Custom", List.of(), Map.of());
        var select = structure("select", "Select", List.of(), Map.of("index", "1"));
        var projection = structure("project", "Projection", List.of(leaf, select), Map.of("outputIndex", "1"));
        var sum = structure("sum", "ResidualAdd", List.of(), Map.of());
        var diagram = NnDiagrams.of(structure("residual", "Residual", List.of(projection, sum), Map.of("skipInput", "0")), false);
        assertEdge(diagram, 0, block(diagram, sum), "skip input 0");
        var projected = NnDiagrams.of(projection, false);
        assertEdge(projected, block(projected, leaf), block(projected, select), "result tuple");
        assertEdge(projected, block(projected, select), 1, "selected output 1");
        var empty = NnDiagrams.of(structure("zero", "Repeat", List.of(), Map.of("count", "0")), false);
        assertEdge(empty, 0, 1, "identity");
    }

    @Test void netronCardsUseDeclaredWeightShapesKeepCategoryColorsAndNeverLoseMetadataAtJunctions() {
        var model = Model.builder().input(DataType.FLOAT32, 100, 1, 28, 28)
                .conv2d(16, 3, 3).relu().maxPool2d(2, 2).flatten().linear(10).build();
        var diagram = NnDiagrams.of(model.structure(), false, model.schema());
        assertFalse(diagram.nodes().stream().anyMatch(node -> node.target() instanceof MermaidDiagram.State));
        var conv = MermaidCard.of(2, diagram.nodes().get(2));
        assertTrue(conv.body().stream().anyMatch(row -> row.contains("kernel 3x3") && row.contains("stride 1x1")));
        assertTrue(conv.body().stream().noneMatch(row -> row.contains("dilation") || row.contains("groups")));
        var previous = TuiTheme.current();
        try {
            for (boolean horizontal : List.of(false, true)) {
                var canvas = MermaidRenderer.render(diagram, horizontal);
                assertTrue(String.join("\n", canvas.lines()).contains("f32[100,16,26,26]"));
                for (int id = 0; id < diagram.nodes().size(); id++) {
                    var box = canvas.box(id); var card = MermaidCard.of(id, diagram.nodes().get(id));
                    assertTrue(canvas.lines().get(box.y() + 1).contains(card.header()));
                    for (int row = 0; row < card.body().size(); row++)
                        assertTrue(canvas.lines().get(box.y() + 3 + row).contains(card.body().get(row)));
                }
                for (var preset : TuiTheme.Preset.values()) {
                    TuiTheme.select(preset);
                    var box = canvas.box(2);
                    assertEquals(TuiTheme.graphHeader(MermaidCard.Kind.LAYER), canvas.line(box.y() + 1, 2).styleAt(box.x() + 1));
                    assertEquals(TuiTheme.style(TuiTheme.Role.TEXT), canvas.line(box.y() + 3, 2).styleAt(box.x() + 2));
                    var relu = canvas.box(3);
                    if (preset != TuiTheme.Preset.CONTRAST) assertNotEquals(canvas.line(box.y() + 1, 2).styleAt(box.x() + 1),
                            canvas.line(relu.y() + 1, 2).styleAt(relu.x() + 1));
                }
            }
        } finally { TuiTheme.select(previous); }
    }

    @Test void linearCardsShowBoundWeightAndBiasDescriptorsWithoutGuessingMissingState() {
        for (boolean bias : List.of(false, true)) {
            var model = Model.builder().input(DataType.FLOAT32, 100, 800).linear(128, bias).build();
            var diagram = NnDiagrams.of(model.structure(), false, model.schema());
            var card = MermaidCard.of(2, diagram.nodes().get(2));
            assertTrue(card.header().contains("Linear"));
            assertTrue(card.body().contains("Weights: f32[128,800]"));
            assertEquals(bias, card.body().contains("Bias: f32[128]"));
            for (boolean horizontal : List.of(false, true)) {
                var canvas = MermaidRenderer.render(diagram, horizontal);
                var box = canvas.box(2);
                for (int row = 0; row < card.body().size(); row++)
                    assertTrue(canvas.lines().get(box.y() + 3 + row).contains(card.body().get(row)));
            }
            var noSchema = NnDiagrams.of(model.structure(), false);
            assertFalse(MermaidCard.of(2, noSchema.nodes().get(2)).body().stream().anyMatch(line -> line.startsWith("Weights:") || line.startsWith("Bias:")));
        }
    }

    private static void assertCanvas(MermaidDiagram diagram) {
        for (boolean horizontal : List.of(false, true)) {
            var canvas = MermaidRenderer.render(diagram, horizontal);
            for (int i = 0; i < diagram.nodes().size(); i++) {
                var box = canvas.box(i);
                assertTrue(canvas.lines().get(box.y() + 1).contains(MermaidCard.of(i, diagram.nodes().get(i)).header()));
            }
        }
    }

    private static Model pure(List<TensorDescriptor> inputs, Model.Definition definition) {
        return Model.define(PrecisionPolicy.FLOAT32, inputs, new StateSchema(List.of()), Map.of(), definition);
    }
    private static ModelStructure structure(String name, String kind, List<ModelStructure> children, Map<String, String> attributes) {
        return new ModelStructure(new LayerInfo(name, kind, List.of(F32), List.of(F32), List.of()), children, attributes);
    }
    private static int block(MermaidDiagram diagram, ModelStructure structure) {
        for (int i = 0; i < diagram.nodes().size(); i++)
            if (diagram.nodes().get(i).target() instanceof MermaidDiagram.Block target && target.structure() == structure) return i;
        throw new AssertionError("missing block");
    }
    private static int index(MermaidDiagram diagram, String label) {
        for (int i = 0; i < diagram.nodes().size(); i++) if (diagram.nodes().get(i).label().equals(label)) return i;
        throw new AssertionError("missing label " + label);
    }
    private static void assertEdge(MermaidDiagram diagram, int from, int to, String label) {
        assertTrue(diagram.edges().stream().anyMatch(edge -> edge.from() == from && edge.to() == to && edge.label().equals(label)));
    }
}
