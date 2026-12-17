package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredModelEditTest {
    private static final TensorDescriptor DATA = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
    private static final TensorDescriptor IDS = new TensorDescriptor(DataType.INT64, Shape.of(2));
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());

    @Test void reordersAnOuterProducerThenEditsTheSameNestedGatherAfterReopening(@TempDir Path temp) throws Exception {
        var entry = use("entry", "identity", List.of(DATA), v(4), List.of());
        var inner = use("inner/lookup", "gather", List.of(DATA, IDS), v(2), List.of(new RegionStep(n(1), "whenTrue")));
        var late = use("late", "identity", List.of(DATA), v(6), List.of());
        var artifact = source(entry, inner, late);
        var original = ModelRevision.open(artifact);
        var moved = original.withOperand(entry.useId().orElseThrow(), 0, late.anchor().orElseThrow());
        var file = temp.resolve("reordered.synmodel");
        Artifacts.save(file, moved.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(file));
        var nested = reopened.definition().children().get(1);
        assertEquals(inner.useId(), nested.useId());
        var path = nested.anchor().orElseThrow().region();
        assertNotEquals(inner.anchor().orElseThrow().region(), path);
        var before = reopened.authoredSource().orElseThrow().graph();
        var owner = before.node(path.getFirst().enclosingNode());
        assertInstanceOf(GraphOperation.If.class, owner.operation());
        assertEquals(List.of(v(3), v(4), v(1)), owner.inputs());

        var rejected = assertThrows(IllegalArgumentException.class,
                () -> reopened.withOperand(nested.useId().orElseThrow(), 0, late.anchor().orElseThrow()));
        assertTrue(rejected.getMessage().contains("inner/lookup.data"), rejected::getMessage);
        assertTrue(rejected.getMessage().contains("different region"), rejected::getMessage);
        var edited = reopened.withGatherAxis(nested.useId().orElseThrow(), -2).build(true).artifact();
        var next = temp.resolve("edited.synmodel");
        Artifacts.save(next, edited);
        var restored = ModelRevision.open(Artifacts.load(next));
        assertEquals("-2", restored.definition().children().get(1).attributes().get("axis"));
        var graph = restored.authoredSource().orElseThrow().graph();
        var conditional = assertInstanceOf(GraphOperation.If.class, graph.node(path.getFirst().enclosingNode()).operation());
        assertEquals(gather(-2), conditional.whenTrue().graph().nodes().getFirst().operation());
        assertEquals(List.of(v(0), v(1)), conditional.whenTrue().graph().nodes().getFirst().inputs());
        assertEquals(List.of(v(0)), conditional.whenFalse().results());
    }

    @Test void cannotBypassAnOpaqueCallbackThroughItsHiddenOutputAlias() {
        var model = Model.builder().inputExact(DATA).named("opaque").then(value -> value.neg()).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var authored = revision.authoredSource().orElseThrow();
        var block = revision.definition().children().getFirst();
        assertInstanceOf(GraphOperation.Alias.class, authored.graph().nodes().getLast().operation());
        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withOperand(block.useId().orElseThrow(), 0,
                new Anchor(List.of(), authored.graph().inputs().getFirst())));
        assertTrue(failure.getMessage().contains("opaque.input/0"), failure::getMessage);
    }

    @Test void reconnectsAnOpaqueChildOnlyWithoutChangingItsInputDescriptor(@TempDir Path temp) throws Exception {
        var input = DATA.withShape(Shape.of(2, 3));
        var wider = DATA.withShape(Shape.of(2, 5));
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(input), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(Tensor.scalar(ScalarValue.int64(
                        data.getFirst().descriptor().shape().dimension(1).staticSize().orElseThrow()))));
        var model = Model.builder().inputExact(input).input("peer", input).input("wider", wider)
                .named("entry").identity().then("explicit-width", child).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var entry = revision.definition().children().getFirst().useId().orElseThrow();
        var newInput = source.graph().inputs().get(source.inputs().get(2).graphInputIndex());
        var failure = assertThrows(IllegalArgumentException.class,
                () -> revision.withOperand(entry, 0, new Anchor(List.of(), newInput)));
        assertTrue(failure.getMessage().contains("explicit-width"), failure::getMessage);

        var peer = source.graph().inputs().get(source.inputs().get(1).graphInputIndex());
        var rewired = revision.withOperand(entry, 0, new Anchor(List.of(), peer)).build(true).artifact();
        var path = temp.resolve("reconnected-opaque.synmodel");
        Artifacts.save(path, rewired);
        var reopened = Artifacts.load(path).program().source().orElseThrow();
        var ports = new AuthoredPorts(reopened.graph());
        assertEquals(List.of(peer), ports.inputs(reopened.structure().children().getFirst()));
        assertEquals(List.of(input), reopened.structure().children().getLast().layer().inputs());
    }

    @Test void preservesAnOpaqueCallbacksBoundaryWhenTheFollowingGatherChangesShape(@TempDir Path temp) throws Exception {
        var model = Model.builder().inputExact(DATA).named("expand").then(value -> value.expandDims(0))
                .input("ids", IDS).named("gather").gather("ids", 0).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var gather = original.definition().children().getLast().useId().orElseThrow();
        var edited = temp.resolve("after-opaque.synmodel");
        Artifacts.save(edited, original.withGatherAxis(gather, 1).build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(edited));
        var opaque = reopened.definition().children().getFirst();
        assertEquals(List.of(DATA), opaque.layer().inputs());
        assertEquals(List.of(DATA.withShape(Shape.of(1, 2, 2))), opaque.layer().outputs());
        assertEquals(List.of(DATA.withShape(Shape.of(1, 2, 2))), reopened.definition().layer().outputs());
    }

    @Test void refusesToSaveOutOfDateInputsForUnanchoredAndOpaqueDescendants() {
        var input = DATA.withShape(Shape.of(2, 4));
        for (boolean opaque : List.of(false, true)) {
            var builder = Model.builder().inputExact(input).input("ids", IDS).named("gather").gather("ids", 1).named("tail");
            var model = (opaque ? builder.then(value -> value.sum()) : builder.relu()).build();
            var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
            var gather = revision.definition().children().getFirst().useId().orElseThrow();
            var failure = assertThrows(IllegalArgumentException.class, () -> revision.withGatherAxis(gather, 0));
            assertTrue(failure.getMessage().contains("tail"), failure::getMessage);
            assertEquals("1", revision.definition().children().getFirst().attributes().get("axis"));
            var compatible = revision.withGatherAxis(gather, -1).build(true);
            assertEquals(model.outputDescriptor(), compatible.model().orElseThrow().outputDescriptor());
        }
    }

    @Test void changesTheAxisWithAnUnaffectedUnanchoredLayerBeforeGather() {
        var input = DATA.withShape(Shape.of(2, 4));
        var ids = IDS.withShape(Shape.of(3));
        var model = Model.builder().inputExact(input).named("prefix").relu()
                .input("ids", ids).named("gather").gather("ids", 1).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var gather = original.definition().children().getLast().useId().orElseThrow();
        var edited = original.withGatherAxis(gather, 0).build(true).artifact();
        var reopened = ModelRevision.open(edited);
        assertEquals(original.definition().children().getFirst().layer(), reopened.definition().children().getFirst().layer());
        assertEquals(Shape.of(3, 4), reopened.definition().layer().outputs().getFirst().shape());
    }

    @Test void updatesTheUnanchoredForkOutputFromItsAnchoredMergeAfterReopening(@TempDir Path temp) throws Exception {
        var x = DATA.withShape(Shape.of(2));
        var y = DATA.withShape(Shape.of(3));
        var model = Model.builder().inputExact(x).input("y", y).fork("join")
                .branch("a", branch -> branch.identity()).branch("b", branch -> branch.identity()).concat(0).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var fork = original.definition().children().getFirst();
        var merge = fork.children().getLast().useId().orElseThrow();
        var graph = original.authoredSource().orElseThrow().graph();
        assertEquals(Shape.of(4), fork.layer().outputs().getFirst().shape());
        var changed = original.withOperand(merge, 1, new Anchor(List.of(), graph.inputs().get(1)));
        var file = temp.resolve("reshaped-fork.synmodel");
        Artifacts.save(file, changed.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(file)).definition();
        var group = reopened.children().getFirst();
        assertEquals(List.of(x), group.layer().inputs());
        assertEquals(List.of(DATA.withShape(Shape.of(5))), group.layer().outputs());
        assertEquals(group.layer().outputs(), group.children().getLast().layer().outputs());
        assertEquals(group.layer().outputs(), reopened.layer().outputs());
    }

    @Test void reconnectingConcatDoesNotTurnBranchOutputAliasesIntoInputPorts(@TempDir Path temp) throws Exception {
        var input = DATA.withShape(Shape.of(2));
        var branchOutput = DATA.withShape(Shape.of(1, 2));
        var model = Model.builder().inputExact(input).fork("join")
                .branch("a", branch -> branch.reshape(1, 2)).branch("b", branch -> branch.reshape(1, 2))
                .concat(0).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var fork = original.definition().children().getFirst();
        assertEquals("Branch", fork.children().getFirst().layer().kind());
        var first = fork.children().getFirst().anchor().orElseThrow();
        var merge = fork.children().getLast().useId().orElseThrow();
        var edited = temp.resolve("reconnected-branch.synmodel");
        Artifacts.save(edited, original.withOperand(merge, 1, first).build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(edited));
        var connected = reopened.definition().children().getFirst();
        for (var branch : connected.children().subList(0, 2)) {
            assertEquals(List.of(input), branch.layer().inputs());
            assertEquals(List.of(branchOutput), branch.layer().outputs());
        }
        var source = reopened.authoredSource().orElseThrow().graph();
        assertEquals(List.of(first.result(), first.result()), source.nodes().getLast().inputs());
    }

    @Test void keepsRepeatedPublicationsAndTheMatchingStateUpdateOnTheEditedValue(@TempDir Path temp) throws Exception {
        var vector = DATA.withShape(Shape.of(2));
        var use = use("selected", "identity", List.of(vector), v(3), List.of());
        var root = new ModelStructure(new LayerInfo("model", "Sequential", List.of(vector, vector),
                List.of(vector, vector), List.of("buffer")), List.of(use), Map.of());
        var graph = new Graph(java.util.stream.IntStream.range(0, 4)
                .mapToObj(index -> new GraphValue(v(index), vector)).toList(),
                List.of(new GraphNode(n(0), new GraphOperation.Alias(), List.of(v(0)), List.of(v(3)))),
                List.of(v(0), v(1), v(2)), List.of(v(3)));
        var schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, vector)));
        var state = StateSnapshot.of(schema, Map.of("buffer", new byte[2 * Float.BYTES]));
        var capture = new CapturedGraph(graph, List.of(v(3), v(3), v(3)), List.of());
        var computation = new StatefulGraph(capture, schema, List.of(new StateBinding(2, OptionalInt.of(2))), 2);
        var source = new Model.Source(computation, root, PrecisionPolicy.FLOAT32,
                List.of(new Model.DataInput("x", 0, Model.InputPolicy.EXACT), new Model.DataInput("y", 1, Model.InputPolicy.EXACT)),
                List.of("first", "second"), OptionalInt.empty(),
                Map.of("buffer", new Model.StateSlot(UUID.randomUUID(), "buffer", false, Optional.empty())));
        var model = Model.fromSource(source, state);
        var revision = ModelRevision.open(ModelPreparation.inference(model, state));
        var edited = temp.resolve("shared-publication.synmodel");
        Artifacts.save(edited, revision.withOperand(use.useId().orElseThrow(), 0, new Anchor(List.of(), v(1))).build(true).artifact());
        var document = Artifacts.load(edited);
        assertEquals(List.of("first", "second"), document.program().outputNames());
        assertEquals(1, document.program().inference().graph().graph().outputs().size());
        var reopened = ModelRevision.open(document).build(true).model().orElseThrow();
        var x = Tensor.input(vector);
        var y = Tensor.input(vector);
        var result = reopened.forward(List.of(x, y), ForwardMode.TRAINING);
        assertSame(y, result.outputs().getFirst());
        assertSame(y, result.outputs().getLast());
        assertSame(y, result.updates().get("buffer"));
    }

    private static ModelArtifact source(ModelStructure entry, ModelStructure inner, ModelStructure late) {
        var formal = List.of(new GraphValue(v(0), DATA), new GraphValue(v(1), IDS));
        var yes = new GraphRegion(new Graph(List.of(formal.getFirst(), formal.getLast(), new GraphValue(v(2), DATA)),
                List.of(new GraphNode(n(0), gather(1), List.of(v(0), v(1)), List.of(v(2)))),
                List.of(v(0), v(1)), List.of(v(2))), List.of(v(2)), List.of());
        var no = new GraphRegion(new Graph(formal, List.of(), List.of(v(0), v(1)), List.of(v(0))), List.of(v(0)), List.of());
        var graph = new Graph(List.of(new GraphValue(v(0), DATA), new GraphValue(v(1), IDS), new GraphValue(v(2), DATA),
                new GraphValue(v(3), BOOL), new GraphValue(v(4), DATA), new GraphValue(v(5), DATA), new GraphValue(v(6), DATA)),
                List.of(new GraphNode(n(0), new GraphOperation.Alias(), List.of(v(0)), List.of(v(4))),
                        new GraphNode(n(1), new GraphOperation.If(yes, no), List.of(v(3), v(4), v(1)), List.of(v(5))),
                        new GraphNode(n(2), new GraphOperation.Alias(), List.of(v(2)), List.of(v(6)))),
                List.of(v(0), v(1), v(2), v(3)), List.of(v(5)));
        var schema = new StateSchema(List.of());
        var state = StateSnapshot.of(schema, Map.of());
        var root = new ModelStructure(new LayerInfo("model", "Sequential", List.of(DATA, IDS, DATA), List.of(DATA), List.of()),
                List.of(entry, inner, late), Map.of());
        var source = new Model.Source(new StatefulGraph(new CapturedGraph(graph, List.of(v(5)), List.of()), schema, List.of(), 1),
                root, PrecisionPolicy.FLOAT32, List.of(new Model.DataInput("x", 0, Model.InputPolicy.EXACT),
                new Model.DataInput("ids", 1, Model.InputPolicy.EXACT), new Model.DataInput("y", 2, Model.InputPolicy.EXACT)),
                List.of("output"), OptionalInt.of(3), Map.of());
        return ModelPreparation.inference(Model.fromSource(source, state), state);
    }

    private static ModelStructure use(String name, String kind, List<TensorDescriptor> inputs, ValueId result, List<RegionStep> path) {
        return new ModelStructure(new LayerInfo(name, kind, inputs, List.of(inputs.getFirst()), List.of()), List.of(), Map.of(),
                Optional.of(UUID.randomUUID()), List.of(), Optional.of(new Anchor(path, result)));
    }

    private static GraphOperation gather(int axis) { return new GraphOperation.Primitive(new IndexOperation.Gather(axis)); }
    private static ValueId v(int i) { return new ValueId(i); }
    private static NodeId n(int i) { return new NodeId(i); }
}
