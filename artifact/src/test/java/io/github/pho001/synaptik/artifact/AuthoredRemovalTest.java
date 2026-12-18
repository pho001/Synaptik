package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphDependencies;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.control.Merging;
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
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.UUID;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredRemovalTest {
    private static final TensorDescriptor DATA = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
    private static final TensorDescriptor IDS = new TensorDescriptor(DataType.INT64, Shape.of(2));

    @TempDir Path directory;

    @Test void removesTheRenamedFirstCallButKeepsItsSharedWeightForTheSecondCall() throws IOException {
        var block = Model.builder().inputExact(DATA).named("project").linear(2, false).build();
        var model = Model.builder().inputExact(DATA).input("unused", IDS).then("left", block).then("right", block).build();
        var slot = "left/project/weight";
        var values = model.initialState(Map.of(slot, floats(1, 2, 3, 4)));
        var saved = roundTrip("shared", ModelPreparation.inference(model, values));
        var revision = ModelRevision.open(saved);
        var left = use(revision, "left/project");
        var right = use(revision, "right/project");
        var leftId = id(left);
        var rightId = id(right);
        assertNotEquals(leftId, rightId);
        assertNotEquals(left.anchor(), right.anchor());
        assertEquals(List.of(new ModelStructure.StateUse("weight", slot)), left.stateUses());
        assertEquals(left.stateUses(), right.stateUses());
        assertEquals(List.of(slot), names(saved.state().schema().entries()));

        var renamed = roundTrip("renamed", revision.withUseName(leftId, "ignore-this-label").build(true).artifact());
        var reopened = ModelRevision.open(renamed);
        var before = reopened.authoredSource().orElseThrow();
        assertEquals(leftId, id(use(reopened, "ignore-this-label")));
        assertEquals(rightId, id(use(reopened, "right/project")));
        assertEquals(saved.program().source().orElseThrow().stateSlots(), before.stateSlots());
        var oldInput = dataValue(before, 0);
        assertEquals(List.of(left.anchor().orElseThrow().result()), inputs(before, use(reopened, "right/project")));
        var built = reopened.withoutUse(leftId, new Anchor(List.of(), oldInput)).build(true);
        var removed = roundTrip("bypassed", built.artifact());
        var result = ModelRevision.open(removed);
        var after = result.authoredSource().orElseThrow();
        assertFalse(uses(result.definition()).anyMatch(use -> use.useId().filter(leftId::equals).isPresent()));
        var survivor = use(result, "right/project");
        assertEquals(rightId, id(survivor));
        assertEquals(right.stateUses(), survivor.stateUses());
        assertEquals(List.of(dataValue(after, 0)), inputs(after, survivor));
        assertEquals(before.inputs(), after.inputs());
        assertEquals(before.outputNames(), after.outputNames());
        assertEquals(List.of(DATA, IDS), after.structure().layer().inputs());
        assertEquals(List.of(DATA), after.structure().layer().outputs());
        assertEquals(1, matmuls(after.graph()));
        assertEquals(before.stateSlots(), after.stateSlots());
        assertEquals(List.of(slot), names(built.retained()));
        assertEquals(List.of(), built.initialized());
        assertEquals(-1L, values.data(slot).mismatch(removed.state().data(slot)));
        assertEquals(after, ModelRevision.open(Artifacts.load(directory.resolve("bypassed.synmodel")))
                .authoredSource().orElseThrow());

        var emptyLeft = result.definition().children().getFirst();
        assertEquals(revision.definition().children().getFirst().useId(), emptyLeft.useId());
        assertEquals(List.of(), emptyLeft.layer().stateNames());
        var withoutBoth = roundTrip("bypassed-both",
                result.withoutUse(rightId, new Anchor(List.of(), dataValue(after, 0))).build(true).artifact());
        var empty = withoutBoth.program().source().orElseThrow();
        assertEquals(List.of(), withoutBoth.state().schema().entries());
        assertEquals(Map.of(), empty.stateSlots());
        assertEquals(List.of(dataValue(empty, 0)), empty.computation().graph().forwardOutputs());
    }

    @Test void movesAnOwnersColdRecipeToTheSurvivingBorrowerAcrossFiles() throws IOException {
        var owner = Model.builder().inputExact(DATA).seed(83).named("projection").linear(2, false).build();
        var table = owner.stateInputs().get("projection/weight");
        var model = Model.builder().inputExact(DATA).seed(97).then("owner", owner).named("borrower").linear(table).build();
        var slot = "owner/projection/weight";
        var snapshot = model.initialState(Map.of(slot, floats(79, 83, 89, 97)));
        var initial = owner.initialState();
        assertNotEquals(-1L, initial.data("projection/weight").mismatch(snapshot.data(slot)));
        var saved = roundTrip("cold-owner", ModelPreparation.inference(model, snapshot));
        var revision = ModelRevision.open(saved);
        var source = revision.authoredSource().orElseThrow();
        var ownerId = id(use(revision, "owner/projection"));
        var borrowerId = id(use(revision, "borrower"));

        var derived = roundTrip("cold-borrower", revision.withoutUse(ownerId, new Anchor(List.of(), dataValue(source, 0)))
                .build(true).artifact());
        var reopened = ModelRevision.open(derived);
        assertEquals(borrowerId, id(use(reopened, "borrower")));
        assertEquals(source.stateSlots(), reopened.authoredSource().orElseThrow().stateSlots());
        assertEquals(-1L, snapshot.data(slot).mismatch(derived.state().data(slot)));
        var fresh = reopened.build(false);
        assertEquals(List.of(slot), names(fresh.initialized()));
        assertEquals(List.of(), fresh.retained());
        assertEquals(-1L, initial.data("projection/weight").mismatch(fresh.artifact().state().data(slot)));
    }

    @Test void preservesTheColdRecipeOfAWeightPublishedDirectlyAfterRemoval() throws IOException {
        var model = Model.builder().inputExact(DATA).seed(109).named("projection").linear(2, false).build();
        var slot = "projection/weight";
        var snapshot = model.initialState(Map.of(slot, floats(101, 103, 107, 109)));
        var freshValues = model.initialState();
        assertNotEquals(-1L, freshValues.data(slot).mismatch(snapshot.data(slot)));
        var original = roundTrip("weight-owner", ModelPreparation.inference(model, snapshot));
        var revision = ModelRevision.open(original);
        var source = revision.authoredSource().orElseThrow();
        var weightInput = source.computation().bindings().getFirst().inputIndex();
        var derived = revision.withoutUse(id(use(revision, "projection")),
                new Anchor(List.of(), source.graph().inputs().get(weightInput)));
        assertEquals(-1L, freshValues.data(slot).mismatch(derived.build(false).artifact().state().data(slot)));

        var saved = roundTrip("direct-weight", derived.build(true).artifact());
        var reopened = ModelRevision.open(saved);
        var after = reopened.authoredSource().orElseThrow();
        assertEquals(source.stateSlots(), after.stateSlots());
        assertEquals(-1L, snapshot.data(slot).mismatch(saved.state().data(slot)));
        var publishedWeight = after.graph().inputs().get(after.computation().bindings().getFirst().inputIndex());
        assertEquals(List.of(publishedWeight), after.computation().graph().forwardOutputs());
        var fresh = reopened.build(false);
        assertEquals(List.of(slot), names(fresh.initialized()));
        assertEquals(-1L, freshValues.data(slot).mismatch(fresh.artifact().state().data(slot)));
    }

    @Test void keepsTheColdRecipeWhenAConsumerUsesADifferentRoleAndFamily() throws IOException {
        var owner = Model.builder().inputExact(DATA).seed(163).named("projection").linear(2, false).build();
        var table = owner.stateInputs().get("projection/weight");
        var schema = new StateSchema(List.of(new StateEntry("table", StateRole.PARAMETER, table.descriptor())));
        var model = Model.builder().inputExact(DATA).then("owner", owner).named("sum")
                .then(schema, Map.of("table", table), (data, state) -> data.add(state.get("table"))).build();
        var slot = "owner/projection/weight";
        var snapshot = model.initialState(Map.of(slot, floats(19, 23, 29, 31)));
        var saved = roundTrip("different-role-owner", ModelPreparation.inference(model, snapshot));
        var revision = ModelRevision.open(saved);
        var source = revision.authoredSource().orElseThrow();
        var sum = use(revision, "sum");
        assertEquals(List.of(new ModelStructure.StateUse("table", slot)), sum.stateUses());

        var derived = roundTrip("different-role-recipe",
                revision.withoutUse(id(use(revision, "owner/projection")), new Anchor(List.of(), dataValue(source, 0)))
                        .build(true).artifact());
        var reopened = ModelRevision.open(derived);
        assertEquals(id(sum), id(use(reopened, "sum")));
        assertEquals(sum.stateUses(), use(reopened, "sum").stateUses());
        assertEquals(source.stateSlots(), reopened.authoredSource().orElseThrow().stateSlots());
        assertEquals(-1L, snapshot.data(slot).mismatch(derived.state().data(slot)));
        var fresh = reopened.build(false);
        assertEquals(List.of(slot), names(fresh.initialized()));
        assertEquals(-1L, owner.initialState().data("projection/weight").mismatch(fresh.artifact().state().data(slot)));
    }

    @Test void rejectsBroadcastingAnElementwiseMergeAfterBypass() {
        var broadcast = DATA.withShape(Shape.of(2, 1));
        for (boolean multiply : List.of(false, true)) {
            var fork = Model.builder().inputExact(DATA).input("replacement", broadcast).fork("pair")
                    .branch("first", b -> b.identity()).branch("second", b -> b.identity());
            var model = (multiply ? fork.multiply() : fork.add()).build();
            var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
            var source = revision.authoredSource().orElseThrow();
            var origin = new Anchor(List.of(), dataValue(source, 1));
            var first = id(use(revision, "pair/first"));
            var diagnostic = assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(first, origin));
            assertTrue(diagnostic.getMessage().contains("Merge inputs must have exactly equal descriptors at pair/merge"),
                    diagnostic::getMessage);
        }
    }

    @Test void preservesAnUnanchoredPrefixWhenAReplacementOnlyRetypesThePublicOutput() throws IOException {
        var input = DATA.withShape(Shape.of(2, 1, 3));
        var wider = DATA.withShape(Shape.of(2, 1, 5));
        var model = Model.builder().inputExact(input).input("replacement", wider)
                .named("prefix").maxPool1d(1).named("head").linear(3).build();
        var revision = ModelRevision.open(AuthoredModelEditTest.historicalUnanchored(model, "prefix"));
        var source = revision.authoredSource().orElseThrow();
        var before = use(revision, "prefix");
        var head = use(revision, "head");
        assertTrue(before.anchor().isEmpty());
        var prefix = new AuthoredPorts(source.graph()).producer(inputs(source, head).getFirst());
        var origin = new Anchor(List.of(), dataValue(source, 1));
        var derived = roundTrip("wide-bypass", revision.withoutUse(id(head), origin).build(true).artifact());
        var reopened = ModelRevision.open(derived);
        var after = reopened.authoredSource().orElseThrow();
        assertEquals(before, use(reopened, "prefix"));
        assertTrue(after.graph().nodes().stream().anyMatch(node -> node.operation().equals(prefix.operation())
                && GraphDependencies.from(after.graph(), node.outputs()).uses(dataValue(after, 0))));
        assertEquals(List.of(wider), after.structure().layer().outputs());
        assertEquals(List.of(dataValue(after, 1)), after.computation().graph().forwardOutputs());
    }

    @Test void retypesTheAnchoredSuccessorWithoutRetypingTheUnanchoredPrefix() throws IOException {
        var input = DATA.withShape(Shape.of(2, 1, 3));
        var wider = DATA.withShape(Shape.of(2, 1, 5));
        var model = Model.builder().inputExact(input).input("replacement", wider)
                .named("prefix").maxPool1d(1).named("projection").linear(3).named("successor").identity().build();
        var revision = ModelRevision.open(AuthoredModelEditTest.historicalUnanchored(model, "prefix"));
        var source = revision.authoredSource().orElseThrow();
        var prefix = use(revision, "prefix");
        var projection = use(revision, "projection");
        var successor = use(revision, "successor");
        assertTrue(prefix.anchor().isEmpty());
        assertEquals(List.of(projection.anchor().orElseThrow().result()), inputs(source, successor));

        var origin = new Anchor(List.of(), dataValue(source, 1));
        var derived = roundTrip("wide-successor", revision.withoutUse(id(projection), origin).build(true).artifact());
        var reopened = ModelRevision.open(derived);
        var after = reopened.authoredSource().orElseThrow();
        var revisedSuccessor = use(reopened, "successor");
        assertEquals(prefix, use(reopened, "prefix"));
        assertEquals(id(successor), id(revisedSuccessor));
        assertEquals(List.of(wider), revisedSuccessor.layer().inputs());
        assertEquals(List.of(wider), revisedSuccessor.layer().outputs());
        assertEquals(List.of(dataValue(after, 1)), inputs(after, revisedSuccessor));
        assertEquals(List.of(revisedSuccessor.anchor().orElseThrow().result()), after.computation().graph().forwardOutputs());
    }

    @Test void rejectsBypassingAnInvariantWithADifferentShapeWithoutLeavingAStaleWhileCondition() throws IOException {
        var scalar = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
        var wider = DATA.withShape(Shape.of(2, 3));
        var input = Tensor.input(scalar);
        var original = Tensor.input(DATA);
        var other = Tensor.input(wider);
        var forwarded = TensorProducer.replay(new IndexOperation.Contiguous(), List.of(original), List.of(DATA)).output(0);
        var check = List.of(Tensor.input(scalar), Tensor.input(DATA));
        var carry = List.of(Tensor.input(scalar), Tensor.input(DATA));
        var condition = FunctionBody.recomputing(check, List.of(check.getLast().sum().lessThan(check.getFirst())));
        var body = FunctionBody.recomputing(carry, List.of(carry.getFirst()));
        var result = While.apply(List.of(input), List.of(forwarded), condition, body);
        var base = GraphCapture.capture(CaptureRequest.forward(result).withInputs(List.of(input, original, other)));
        var graph = base.graph();
        var wire = graph.nodes().getFirst();
        var loop = graph.nodes().getLast();
        var predicate = assertInstanceOf(GraphOperation.While.class, loop.operation()).condition();
        var nodes = List.of(new GraphNode(wire.id(), new GraphOperation.Alias(), wire.inputs(), wire.outputs()), loop);
        graph = new Graph(graph.values(), nodes, graph.inputs(), graph.outputs());
        var entry = aliasUse("edge", wire.outputs().getFirst().value());
        var reduction = new ModelStructure(new LayerInfo("sum", "Sum", List.of(DATA), List.of(scalar), List.of()),
                List.of(), Map.of(), Optional.of(UUID.randomUUID()), List.of(), Optional.of(new Anchor(
                        List.of(new RegionStep(loop.id(), "condition")),
                        predicate.graph().nodes().getFirst().outputs().getFirst())));
        var descriptors = List.of(scalar, DATA, wider);
        var tree = new ModelStructure(new LayerInfo("model", "Sequential", descriptors, List.of(scalar), List.of()),
                List.of(entry, reduction), Map.of());
        var schema = new StateSchema(List.of());
        var computation = new StatefulGraph(new CapturedGraph(graph, base.forwardOutputs(), List.of()), schema, List.of(), 1);
        var ports = List.of(new Model.DataInput("carry", 0, Model.InputPolicy.EXACT),
                new Model.DataInput("old", 1, Model.InputPolicy.EXACT), new Model.DataInput("wide", 2, Model.InputPolicy.EXACT));
        var source = new Model.Source(computation, tree, PrecisionPolicy.FLOAT32, ports, List.of("final"),
                OptionalInt.empty(), Map.of());
        var state = StateSnapshot.of(schema, Map.of());
        var artifact = ModelPreparation.inference(Model.fromSource(source, state), state);
        var revision = ModelRevision.open(roundTrip("while-shape", artifact));

        var error = assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(id(entry),
                new Anchor(List.of(), dataValue(source, 2))));
        assertTrue(error.getMessage().contains("Cannot retype a nested graph boundary"), error::getMessage);
        var safe = revision.withoutUse(id(entry), new Anchor(List.of(), dataValue(source, 1))).build(true);
        var reopened = ModelRevision.open(roundTrip("while-same-shape", safe.artifact()));
        assertEquals(reduction.layer(), use(reopened, "sum").layer());
        var after = reopened.authoredSource().orElseThrow();
        assertEquals(dataValue(after, 1), after.graph().nodes().getLast().inputs().getLast());
    }

    @Test void retypesAnUnselectedRepeatPortAndItsTupleWhenBypassingAnExpansion() throws IOException {
        var input = DATA.withShape(Shape.of(2, 4));
        var wide = DATA.withShape(Shape.of(2, 8));
        var tuple = Model.define(PrecisionPolicy.FLOAT32, List.of(wide, IDS), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(data));
        var nested = Model.builder().inputExact(wide).input("side", IDS)
                .repeat("stack", 0, tuple, 1, "side").build();
        var model = Model.builder().inputExact(input).input("side", IDS)
                .named("expansion").linear(8).then("nested", nested, "side").build();
        var saved = roundTrip("repeat-expansion", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var source = revision.authoredSource().orElseThrow();
        var group = use(revision, "nested/model");
        var boundary = group.children().stream().filter(child -> child.layer().kind().equals("ScopeInput"))
                .findFirst().orElseThrow();
        var diagnostic = assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(id(boundary),
                new Anchor(List.of(), inputs(source, boundary).getFirst())));
        assertTrue(diagnostic.getMessage().contains("scope input boundary"), diagnostic::getMessage);
        var repeat = uses(group).filter(child -> child.layer().kind().equals("Repeat")).findFirst().orElseThrow();
        assertEquals(List.of(wide, IDS), repeat.layer().inputs());
        assertEquals(List.of(wide, IDS), repeat.layer().outputs());

        var origin = new Anchor(List.of(), dataValue(source, 0));
        var built = revision.withoutUse(id(use(revision, "expansion")), origin).build(true);
        var derived = roundTrip("repeat-bypassed", built.artifact());
        var reopened = ModelRevision.open(derived);
        var after = reopened.authoredSource().orElseThrow();
        var revisedGroup = use(reopened, "nested/model");
        var revisedRepeat = uses(revisedGroup).filter(candidate -> candidate.useId().equals(repeat.useId()))
                .findFirst().orElseThrow();
        var port = revisedRepeat.children().getFirst();
        var portInput = inputs(after, port).getFirst();
        assertEquals(List.of(input, IDS), revisedGroup.layer().inputs());
        assertEquals(List.of(input, IDS), revisedRepeat.layer().inputs());
        assertEquals(List.of(input, IDS), revisedRepeat.layer().outputs());
        assertEquals(List.of(input), port.layer().inputs());
        assertEquals(List.of(input), port.layer().outputs());
        assertEquals(input, after.graph().value(portInput).descriptor());
        assertEquals(input, after.graph().value(port.anchor().orElseThrow().result()).descriptor());
        assertEquals(List.of(dataValue(after, 0)), inputs(after, use(reopened, boundary.layer().name())));
        assertEquals(saved.program().outputTypes(), derived.program().outputTypes());
        var side = Tensor.input(IDS);
        assertSame(side, reopened.build(true).model().orElseThrow().forward(List.of(Tensor.input(input), side)).getFirst());
    }

    @Test void rejectsRetypingTheActualInputsOfAnUnanchoredConsumer() {
        var input = DATA.withShape(Shape.of(2, 1, 3));
        var wider = DATA.withShape(Shape.of(2, 1, 5));
        var model = Model.builder().inputExact(input).input("replacement", wider)
                .named("projection").linear(3).named("unknown-consumer").maxPool1d(1).identity().build();
        var revision = ModelRevision.open(AuthoredModelEditTest.historicalUnanchored(model, "unknown-consumer"));
        var source = revision.authoredSource().orElseThrow();
        var origin = new Anchor(List.of(), dataValue(source, 1));
        var error = assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(id(use(revision, "projection")), origin));
        assertTrue(error.getMessage().contains("Cannot verify changed inputs of unanchored use unknown-consumer"), error::getMessage);
    }

    @Test void repeatedNarrowFillDescriptorEditsRetainOnlyTheCurrentPrivateLiteral() throws IOException {
        var shortType = new TensorDescriptor(NarrowInteger.INT4, Shape.of(2));
        var longType = shortType.withShape(Shape.of(3));
        var model = Model.builder().inputExact(shortType).input("other", longType).named("fill").onesLike().build();
        var revision = ModelRevision.open(roundTrip("narrow-fill", ModelPreparation.inference(model, model.initialState())));
        var result = id(use(revision, "fill"));
        int originalNodes = revision.authoredSource().orElseThrow().graph().nodes().size();
        for (int i = 0; i < 6; i++) {
            var nextType = i % 2 == 0 ? longType : shortType;
            var source = revision.authoredSource().orElseThrow();
            var reference = new Anchor(List.of(), dataValue(source, i % 2 == 0 ? 1 : 0));
            revision = ModelRevision.open(roundTrip("narrow-fill-" + i,
                    revision.withDescriptorReference(result, reference).build(true).artifact()));
            assertEquals(originalNodes, revision.authoredSource().orElseThrow().graph().nodes().size());
            assertEquals(List.of(nextType), use(revision, "fill").layer().outputs());
        }
    }

    @Test void protectsAStateUpdateFedOnlyThroughAChangedDescriptorReference() throws IOException {
        var input = DATA.withShape(Shape.of(2));
        var wider = DATA.withShape(Shape.of(3));
        var model = Model.builder().inputExact(input).input("same", input).input("wider", wider)
                .named("reference").identity().named("fill").onesLike().named("update").sum(0, false).build();
        var base = model.source().orElseThrow();
        var graph = base.graph();
        var buffer = new ValueId(graph.values().size());
        var scalar = DATA.withShape(Shape.scalar());
        var values = new ArrayList<>(graph.values());
        values.add(new GraphValue(buffer, scalar));
        var inputs = new ArrayList<>(graph.inputs());
        inputs.add(buffer);
        var published = base.computation().graph().forwardOutputs().getFirst();
        var captured = new CapturedGraph(new Graph(values, graph.nodes(), inputs, graph.outputs()),
                List.of(published, published), List.of());
        var schema = new StateSchema(List.of(new StateEntry("counter", StateRole.BUFFER, scalar)));
        var snapshot = StateSnapshot.of(schema, Map.of("counter", floats(0)));
        var source = new Model.Source(new StatefulGraph(captured, schema,
                List.of(new StateBinding(inputs.size() - 1, OptionalInt.of(1))), 1), base.structure(), base.precision(),
                base.inputs(), base.outputNames(), base.modeInputIndex(),
                Map.of("counter", new Model.StateSlot(UUID.randomUUID(), "counter", false, Optional.empty())));
        var saved = roundTrip("descriptor-buffer", ModelPreparation.inference(Model.fromSource(source, snapshot), snapshot));
        var revision = ModelRevision.open(saved);
        var reference = id(use(revision, "reference"));
        var error = assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(reference,
                new Anchor(List.of(), dataValue(source, 2))));
        assertTrue(error.getMessage().contains("state update for counter"), error::getMessage);
        var equivalent = revision.withoutUse(reference, new Anchor(List.of(), dataValue(source, 1))).build(true);
        var retained = equivalent.artifact().state();
        assertEquals(-1L, snapshot.data("counter").mismatch(retained.data("counter")));
    }

    @Test void rejectsChangingAnOpaqueInputDescriptorEvenWithoutADataEdge() throws IOException {
        var input = DATA.withShape(Shape.of(2, 3));
        var wider = DATA.withShape(Shape.of(2, 5));
        var model = Model.builder().inputExact(input).input("replacement", wider).named("projection").linear(3)
                .named("width-constant").then(value -> {
                    var shape = value.descriptor().shape();
                    var width = ((StaticDimension) shape.dimension(shape.rank() - 1)).size();
                    return Tensor.scalar(ScalarValue.float32(width));
                }).build();
        var saved = roundTrip("opaque-shape", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var source = revision.authoredSource().orElseThrow();
        var projection = use(revision, "projection");
        var opaque = use(revision, "width-constant");
        assertEquals("Opaque", opaque.layer().kind());
        var alias = new AuthoredPorts(source.graph()).producer(opaque.anchor().orElseThrow().result());
        var constant = new AuthoredPorts(source.graph()).producer(alias.inputs().getFirst());
        assertEquals(List.of(), constant.inputs());
        var error = assertThrows(IllegalArgumentException.class,
                () -> revision.withoutUse(id(projection), new Anchor(List.of(), dataValue(source, 1))));
        assertTrue(error.getMessage().contains("Cannot verify changed inputs of width-constant"), error::getMessage);
    }

    @Test void retypesTheNamedBranchBoundaryWithItsConcatOperandAcrossFiles() throws IOException {
        var input = DATA.withShape(Shape.of(1, 2));
        var wide = DATA.withShape(Shape.of(1, 3));
        var model = Model.builder().inputExact(input).fork("join")
                .branch("named", b -> b.named("linear").linear(3)).branch("identity", b -> b.identity())
                .concat(-1).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var branch = use(revision, "join/named");
        assertEquals("Branch", branch.layer().kind());
        assertEquals(List.of(wide), branch.layer().outputs());
        var linear = use(revision, "join/named/linear");
        var rebuilt = revision.withoutUse(id(linear), new Anchor(List.of(), dataValue(source, 0))).build(true);
        var saved = roundTrip("narrow-concat", rebuilt.artifact());
        var reopened = ModelRevision.open(saved);
        var after = reopened.authoredSource().orElseThrow();
        var editedBranch = use(reopened, "join/named");
        var merge = use(reopened, "join/merge");
        var operands = inputs(after, merge);
        assertEquals(id(branch), id(editedBranch));
        assertEquals(List.of(input), editedBranch.layer().inputs());
        assertEquals(List.of(input), editedBranch.layer().outputs());
        assertEquals(input, after.graph().value(operands.getFirst()).descriptor());
        assertEquals(dataValue(after, 0), operands.getFirst());
        assertEquals(DATA.withShape(Shape.of(1, 4)), reopened.definition().layer().outputs().getFirst());
    }

    @Test void rejectsChangingAnOpaqueInputDescriptorWhenTheChildHasAnExplicitPort() throws IOException {
        var input = DATA.withShape(Shape.of(2, 3));
        var replacement = DATA.withShape(Shape.of(2, 5));
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(input), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(Tensor.scalar(ScalarValue.int64(
                        data.getFirst().descriptor().shape().dimension(1).staticSize().orElseThrow()))));
        var model = Model.builder().inputExact(input).input("replacement", replacement)
                .named("projection").linear(3).then("explicit-width", child).build();
        var saved = roundTrip("remove-before-explicit-width", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var source = revision.authoredSource().orElseThrow();
        var opaque = use(revision, "explicit-width");
        var boundary = new AuthoredPorts(source.graph()).producer(opaque.anchor().orElseThrow().result());
        var origin = new Anchor(List.of(), dataValue(source, 1));
        var error = assertThrows(IllegalArgumentException.class,
                () -> revision.withoutUse(id(use(revision, "projection")), origin));
        assertTrue(error.getMessage().contains("Cannot retype a nested graph boundary at " + boundary.id()), error::getMessage);
    }

    @Test void dropsOnlyThePrivateBiasOfATerminalHeadTiedToAFrozenEmbedding() throws IOException {
        var table = Tensor.input(DataType.FLOAT32, Shape.of(3, 2));
        var bias = Tensor.input(DataType.FLOAT32, Shape.of(3));
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, table.descriptor())));
        var embedding = Model.builder().inputExact(IDS).named("lookup")
                .then(schema, Map.of("weight", table), (ids, state) -> state.get("weight").embedding(ids))
                .build().withTrainableParameters(List.of());
        var model = Model.builder().inputExact(IDS).then("tokens", embedding).named("head").linear(table, bias).build();
        var weightName = "tokens/weight";
        var biasName = "head/bias";
        var initial = model.initialState(Map.of(weightName, floats(7, 11, 13, 17, 19, 23), biasName, floats(5, 3, 2)));
        var saved = roundTrip("tied-head", ModelPreparation.inference(model, initial)
                .withRunSection(new RunSection(new byte[] {1, 7, 3})));
        assertTrue(saved.runSection().isPresent());
        var revision = ModelRevision.open(saved);
        var lookup = use(revision, "tokens/lookup");
        var head = use(revision, "head");
        assertEquals(List.of(new ModelStructure.StateUse("weight", weightName)), lookup.stateUses());
        assertEquals(List.of(new ModelStructure.StateUse("weight", weightName), new ModelStructure.StateUse("bias", biasName)),
                head.stateUses());
        var before = revision.authoredSource().orElseThrow();
        assertEquals(List.of(biasName, weightName), names(before.computation().schema().entries()));
        var weight = before.stateSlots().get(weightName);
        assertFalse(weight.trainable());
        assertTrue(before.stateSlots().get(biasName).trainable());
        assertNotEquals(weight.ownerId(), before.stateSlots().get(biasName).ownerId());

        var built = revision.withoutUse(id(head), lookup.anchor().orElseThrow()).build(true);
        var document = roundTrip("embed-only", built.artifact());
        var edited = ModelRevision.open(document);
        var after = edited.authoredSource().orElseThrow();
        var retained = use(edited, "tokens/lookup");
        assertEquals(id(lookup), id(retained));
        assertEquals(lookup.stateUses(), retained.stateUses());
        assertEquals(List.of(weightName), names(document.state().schema().entries()));
        assertEquals(Map.of(weightName, weight), after.stateSlots());
        assertEquals(List.of(weightName), names(built.retained()));
        assertEquals(List.of(), built.initialized());
        assertEquals(List.of(), built.model().orElseThrow().trainableParameters());
        assertEquals(-1L, initial.data(weightName).mismatch(document.state().data(weightName)));
        assertEquals(List.of(retained.anchor().orElseThrow().result()), after.computation().graph().forwardOutputs());
        assertEquals(List.of(DATA), after.structure().layer().outputs());
        assertEquals(0, matmuls(after.graph()));
        assertTrue(document.runSection().isEmpty());
    }

    @Test void preservesDisconnectedUsesAndLogicalPublicationsWhenTheReplacementIsLater() throws IOException {
        var base = aliases(false);
        var revision = ModelRevision.open(base);
        var removed = use(revision, "remove");
        var origin = use(revision, "origin");
        var spare = use(revision, "spare");
        var document = roundTrip("reordered", revision.withoutUse(id(removed), origin.anchor().orElseThrow()).build(true).artifact());
        var edited = ModelRevision.open(document);
        var source = edited.authoredSource().orElseThrow();
        var survivor = use(edited, "consumer");
        var wiredOrigin = use(edited, "origin");
        var wiredSpare = use(edited, "spare");
        assertEquals(id(origin), id(wiredOrigin));
        assertEquals(id(spare), id(wiredSpare));
        assertEquals(List.of(wiredOrigin.anchor().orElseThrow().result()), inputs(source, survivor));
        assertEquals(List.of(dataValue(source, 2)), inputs(source, wiredSpare));
        assertEquals(List.of("first", "second", "again"), source.outputNames());
        var output = wiredOrigin.anchor().orElseThrow().result();
        var update = source.computation().bindings().getFirst().updateIndex().orElseThrow();
        var publications = source.computation().graph().forwardOutputs();
        assertEquals(List.of(survivor.anchor().orElseThrow().result(), output, output), publications.subList(0, update));
        assertEquals(List.of(dataValue(source, 0)), new AuthoredPorts(source.graph()).producer(publications.get(update)).inputs());
        assertEquals(-1L, base.state().data("buffer").mismatch(document.state().data("buffer")));
        var x = Tensor.input(DATA);
        var y = Tensor.input(DATA);
        var z = Tensor.input(DATA);
        var result = edited.build(true).model().orElseThrow().forward(List.of(x, y, z), ForwardMode.TRAINING);
        assertEquals(List.of(y, y, y), result.outputs());
        assertSame(x, result.updates().get("buffer"));
    }

    @Test void removesThePureReaderOfABufferButNotTheWriter() throws IOException {
        var buffer = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var inputs = List.of(buffer.descriptor());
        var schema = new StateSchema(List.of(new StateEntry("count", StateRole.BUFFER, buffer.descriptor())));
        var bindings = Map.of("count", buffer);
        var writer = Model.define(PrecisionPolicy.FLOAT32, inputs, schema, bindings, (values, state, mode) ->
                new ForwardResult(List.of(state.get("count")),
                        mode == ForwardMode.TRAINING ? Map.of("count", values.getFirst()) : Map.of()));
        var reader = Model.define(PrecisionPolicy.FLOAT32, inputs, schema, bindings,
                (values, state, mode) -> ForwardResult.of(state.get("count")));
        var model = Merging.stack("pair", 0, List.of(new Merging.Branch("writer", writer), new Merging.Branch("reader", reader)));
        var slot = "pair/writer/count";
        var state = model.initialState(Map.of(slot, floats(5)));
        var saved = roundTrip("buffer-pair", ModelPreparation.inference(model, state));
        var revision = ModelRevision.open(saved);
        var source = revision.authoredSource().orElseThrow();
        var origin = new Anchor(List.of(), dataValue(source, 0));
        var writerId = id(use(revision, "pair/writer"));
        var readerId = id(use(revision, "pair/reader"));
        var diagnostic = assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(writerId, origin));
        assertTrue(diagnostic.getMessage().contains("state update for " + slot), diagnostic::getMessage);

        var derived = roundTrip("buffer-writer", revision.withoutUse(readerId, origin).build(true).artifact());
        var reopened = ModelRevision.open(derived);
        assertEquals(writerId, id(use(reopened, "pair/writer")));
        assertEquals(source.stateSlots(), reopened.authoredSource().orElseThrow().stateSlots());
        assertEquals(-1L, state.data(slot).mismatch(derived.state().data(slot)));
        var before = Tensor.scalar(ScalarValue.float32(5));
        var after = Tensor.scalar(ScalarValue.float32(7));
        var revised = reopened.build(true).model().orElseThrow();
        var training = revised.forward(List.of(after), Map.of(slot, before), ForwardMode.TRAINING);
        var inference = revised.forward(List.of(after), Map.of(slot, before), ForwardMode.INFERENCE);
        assertEquals(List.of(before, after), training.output().provenance().orElseThrow().producer().inputs());
        assertEquals(List.of(before, after), inference.output().provenance().orElseThrow().producer().inputs());
        assertSame(after, training.updates().get(slot));
        assertTrue(inference.updates().isEmpty());
    }

    @Test void reportsCyclesStateUpdatesAndCrossRegionValues() {
        var revision = ModelRevision.open(aliases(false));
        var removed = id(use(revision, "remove"));
        var cycle = assertThrows(IllegalArgumentException.class,
                () -> revision.withoutUse(removed, use(revision, "consumer").anchor().orElseThrow()));
        assertTrue(cycle.getMessage().contains("cycle"), cycle::getMessage);
        var scoped = assertThrows(IllegalArgumentException.class,
                () -> revision.withoutUse(removed, new Anchor(List.of(new RegionStep(new NodeId(0), "whenTrue")), v(0))));
        assertTrue(scoped.getMessage().contains("region"), scoped::getMessage);
        var updating = ModelRevision.open(aliases(true));
        var effect = assertThrows(IllegalArgumentException.class,
                () -> updating.withoutUse(id(use(updating, "remove")), use(updating, "origin").anchor().orElseThrow()));
        assertTrue(effect.getMessage().contains("state update for buffer"), effect::getMessage);
    }

    @Test void refusesAnUndeclaredSecondDataInputEvenWhenTheNamedInletIsVerified() throws IOException {
        var marker = new ModelStructure(new LayerInfo("input", "ScopeInput", List.of(DATA), List.of(DATA), List.of()),
                List.of(), Map.of(), Optional.of(UUID.randomUUID()), List.of(), Optional.of(new Anchor(List.of(), v(2))));
        var block = new ModelStructure(new LayerInfo("block", "Sequential", List.of(DATA), List.of(DATA), List.of()),
                List.of(marker), Map.of(), Optional.of(UUID.randomUUID()), List.of(), Optional.of(new Anchor(List.of(), v(4))));
        var graph = new Graph(java.util.stream.IntStream.range(0, 5).mapToObj(i -> new GraphValue(v(i), DATA)).toList(),
                List.of(alias(0, 0, 2), new GraphNode(new NodeId(1), new GraphOperation.Primitive(new Operation.Add()),
                        List.of(v(2), v(1)), List.of(v(3))), alias(2, 3, 4)), List.of(v(0), v(1)), List.of(v(4)));
        var root = new ModelStructure(new LayerInfo("model", "Sequential", List.of(DATA, DATA), List.of(DATA), List.of()),
                List.of(block), Map.of());
        var schema = new StateSchema(List.of());
        var source = new Model.Source(new StatefulGraph(new CapturedGraph(graph, List.of(v(4)), List.of()),
                schema, List.of(), 1), root, PrecisionPolicy.FLOAT32,
                List.of(new Model.DataInput("x", 0, Model.InputPolicy.EXACT), new Model.DataInput("y", 1, Model.InputPolicy.EXACT)),
                List.of("value"), OptionalInt.empty(), Map.of());
        var state = StateSnapshot.of(schema, Map.of());
        var revision = ModelRevision.open(roundTrip("implicit-second-input",
                ModelPreparation.inference(Model.fromSource(source, state), state)));
        assertFalse(revision.canRemoveUse(id(block)));
        assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(id(block)));
    }

    @Test void refusesRemovingABlockWhoseInletComesFromItsOwnChild() throws IOException {
        var relu = new ModelStructure(new LayerInfo("relu", "ReLU", List.of(DATA), List.of(DATA), List.of()),
                List.of(), Map.of(), Optional.of(UUID.randomUUID()), List.of(), Optional.of(new Anchor(List.of(), v(1))));
        var marker = new ModelStructure(new LayerInfo("input", "ScopeInput", List.of(DATA), List.of(DATA), List.of()),
                List.of(), Map.of(), Optional.of(UUID.randomUUID()), List.of(), Optional.of(new Anchor(List.of(), v(2))));
        var block = new ModelStructure(new LayerInfo("block", "Sequential", List.of(DATA), List.of(DATA), List.of()),
                List.of(relu, marker), Map.of(), Optional.of(UUID.randomUUID()), List.of(), Optional.of(new Anchor(List.of(), v(3))));
        var graph = new Graph(java.util.stream.IntStream.range(0, 4).mapToObj(i -> new GraphValue(v(i), DATA)).toList(),
                List.of(new GraphNode(new NodeId(0), new GraphOperation.Primitive(new ElementwiseOperation.Relu()),
                                List.of(v(0)), List.of(v(1))), alias(1, 1, 2), alias(2, 2, 3)),
                List.of(v(0)), List.of(v(3)));
        var root = new ModelStructure(new LayerInfo("model", "Sequential", List.of(DATA), List.of(DATA), List.of()), List.of(block), Map.of());
        var schema = new StateSchema(List.of());
        var source = new Model.Source(new StatefulGraph(new CapturedGraph(graph, List.of(v(3)), List.of()),
                schema, List.of(), 1), root, PrecisionPolicy.FLOAT32, List.of(new Model.DataInput("x", 0, Model.InputPolicy.EXACT)),
                List.of("value"), OptionalInt.empty(), Map.of());
        var state = StateSnapshot.of(schema, Map.of());
        var revision = ModelRevision.open(roundTrip("self-fed-marker",
                ModelPreparation.inference(Model.fromSource(source, state), state)));
        assertFalse(revision.canRemoveUse(id(block)));
        var error = assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(id(block)));
        assertTrue(error.getMessage().contains("an internal result is still in use"), error::getMessage);
    }

    @Test void keepsTheColdRecipeWhenAnotherUseReadsTheRemovedOwnersWeight() throws IOException {
        var model = Model.builder().inputExact(DATA).seed(83).named("projection").linear(2, false).named("reader").identity().build();
        var name = "projection/weight";
        var snapshot = model.initialState(Map.of(name, floats(79, 83, 89, 97)));
        var original = ModelRevision.open(ModelPreparation.inference(model, snapshot));
        var source = original.authoredSource().orElseThrow();
        var weightInput = source.computation().bindings().getFirst().inputIndex();
        var weight = new Anchor(List.of(), source.graph().inputs().get(weightInput));
        var revision = original.withOperand(id(use(original, "reader")), 0, weight);
        var saved = roundTrip("auto-shared-weight", revision.withoutUse(id(use(original, "projection"))).build(true).artifact());
        var reopened = ModelRevision.open(saved);
        assertEquals(source.stateSlots(), reopened.authoredSource().orElseThrow().stateSlots());
        assertEquals(-1L, snapshot.data(name).mismatch(saved.state().data(name)));
        assertEquals(-1L, model.initialState().data(name).mismatch(reopened.build(false).artifact().state().data(name)));
        assertEquals(0, matmuls(reopened.authoredSource().orElseThrow().graph()));
    }

    @Test void keepsThePrivateUpdateOfAStateValueStillReadOutsideTheRemovedBlock() throws IOException {
        var removable = aliasUse("remove", 2);
        var remove = new ModelStructure(new LayerInfo("remove", "Identity", List.of(DATA), List.of(DATA), List.of("buffer")),
                List.of(), Map.of(), removable.useId(), List.of(), removable.anchor());
        var reader = aliasUse("read-buffer", 3);
        var outputs = List.of(v(2), v(3), v(1));
        var graph = new Graph(java.util.stream.IntStream.range(0, 4).mapToObj(i -> new GraphValue(v(i), DATA)).toList(),
                List.of(alias(0, 0, 2), alias(1, 1, 3)), List.of(v(0), v(1)), outputs);
        var root = new ModelStructure(new LayerInfo("model", "Sequential", List.of(DATA), List.of(DATA, DATA),
                List.of("buffer")), List.of(remove, reader), Map.of());
        var schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, DATA)));
        var slot = new Model.StateSlot(UUID.randomUUID(), "buffer", false, Optional.empty());
        var computation = new StatefulGraph(new CapturedGraph(graph, outputs, List.of()), schema,
                List.of(new StateBinding(1, OptionalInt.of(2))), 2);
        var source = new Model.Source(computation, root, PrecisionPolicy.FLOAT32,
                List.of(new Model.DataInput("data", 0, Model.InputPolicy.EXACT)), List.of("data", "saved"),
                OptionalInt.empty(), Map.of("buffer", slot));
        var state = StateSnapshot.of(schema, Map.of("buffer", floats(29, 31, 37, 41)));
        var revision = ModelRevision.open(ModelPreparation.inference(Model.fromSource(source, state), state));
        var saved = roundTrip("buffer-still-read", revision.withoutUse(id(remove)).build(true).artifact());
        var after = saved.program().source().orElseThrow();
        var binding = after.computation().bindings().getFirst();
        assertEquals(v(0), after.computation().graph().forwardOutputs().getFirst());
        assertEquals(after.graph().inputs().get(binding.inputIndex()),
                after.computation().graph().forwardOutputs().get(binding.updateIndex().orElseThrow()));
        assertEquals(-1L, state.data("buffer").mismatch(saved.state().data("buffer")));
    }

    private static ModelArtifact aliases(boolean updateUsesRemovedValue) {
        var removed = aliasUse("remove", 4);
        var consumer = aliasUse("consumer", 5);
        var origin = aliasUse("origin", 6);
        var spare = aliasUse("spare", 7);
        var update = updateUsesRemovedValue ? v(4) : v(8);
        var publications = List.of(v(5), v(4), v(4), update);
        var nodes = new ArrayList<>(List.of(alias(0, 0, 4), alias(1, 4, 5), alias(2, 2, 6), alias(3, 3, 7)));
        var values = new ArrayList<>(List.of(new GraphValue(v(0), DATA), new GraphValue(v(1), DATA), new GraphValue(v(2), DATA),
                new GraphValue(v(3), DATA), new GraphValue(v(4), DATA), new GraphValue(v(5), DATA),
                new GraphValue(v(6), DATA), new GraphValue(v(7), DATA)));
        if (!updateUsesRemovedValue) {
            nodes.add(alias(4, 0, 8));
            values.add(new GraphValue(v(8), DATA));
        }
        var graph = new Graph(values, nodes, List.of(v(0), v(1), v(2), v(3)), publications.stream().distinct().toList());
        var root = new ModelStructure(new LayerInfo("model", "Sequential", List.of(DATA, DATA, DATA),
                List.of(DATA, DATA, DATA), List.of("buffer")), List.of(removed, consumer, origin, spare), Map.of());
        var schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, DATA)));
        var state = StateSnapshot.of(schema, Map.of("buffer", floats(29, 31, 37, 41)));
        var computation = new StatefulGraph(new CapturedGraph(graph, publications, List.of()), schema,
                List.of(new StateBinding(1, OptionalInt.of(3))), 3);
        var source = new Model.Source(computation, root, PrecisionPolicy.FLOAT32,
                List.of(new Model.DataInput("x", 0, Model.InputPolicy.EXACT), new Model.DataInput("y", 2, Model.InputPolicy.EXACT),
                        new Model.DataInput("z", 3, Model.InputPolicy.EXACT)), List.of("first", "second", "again"), OptionalInt.empty(),
                Map.of("buffer", new Model.StateSlot(UUID.randomUUID(), "buffer", false, Optional.empty())));
        return ModelPreparation.inference(Model.fromSource(source, state), state);
    }

    private static ModelStructure aliasUse(String name, int result) {
        return new ModelStructure(new LayerInfo(name, "Identity", List.of(DATA), List.of(DATA), List.of()), List.of(), Map.of(),
                Optional.of(UUID.randomUUID()), List.of(), Optional.of(new Anchor(List.of(), v(result))));
    }

    private static GraphNode alias(int node, int operand, int result) {
        return new GraphNode(new NodeId(node), new GraphOperation.Alias(), List.of(v(operand)), List.of(v(result)));
    }

    private static ValueId v(int i) { return new ValueId(i); }

    private ModelArtifact roundTrip(String name, ModelArtifact artifact) throws IOException {
        var file = directory.resolve(name + ".synmodel");
        Artifacts.save(file, artifact);
        return Artifacts.load(file);
    }

    private static ModelStructure use(ModelRevision revision, String name) {
        return uses(revision.definition()).filter(use -> use.layer().name().equals(name)).findFirst().orElseThrow();
    }

    private static Stream<ModelStructure> uses(ModelStructure root) {
        return Stream.concat(Stream.of(root), root.children().stream().flatMap(AuthoredRemovalTest::uses));
    }

    private static UUID id(ModelStructure use) { return use.useId().orElseThrow(); }

    private static ValueId dataValue(Model.Source source, int index) {
        return source.graph().inputs().get(source.inputs().get(index).graphInputIndex());
    }

    private static List<ValueId> inputs(Model.Source source, ModelStructure use) {
        return new AuthoredPorts(source.graph()).inputs(use);
    }

    private static List<String> names(List<StateEntry> entries) { return entries.stream().map(StateEntry::name).toList(); }

    private static long matmuls(Graph graph) {
        return graph.nodes().stream().filter(node -> node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof LinearOperation.Matmul).count();
    }

    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(Float.BYTES * values.length).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }
}
