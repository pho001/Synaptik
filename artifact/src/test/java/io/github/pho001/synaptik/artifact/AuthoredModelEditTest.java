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
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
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
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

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

    @Test void editsBothWhileScopesAndRetypesTheCarryOnlyWhenTheWholeBoundaryAgrees() {
        var wider = DATA.withShape(Shape.of(2, 3));
        var inputTypes = List.of(DATA, wider, BOOL, BOOL);
        var formals = List.of(new GraphValue(v(0), DATA), new GraphValue(v(1), wider),
                new GraphValue(v(2), BOOL), new GraphValue(v(3), BOOL));
        var inputs = List.of(v(0), v(1), v(2), v(3));
        var condition = whileRegion(formals, inputs, v(2));
        var body = whileRegion(formals, inputs, v(0));
        var entry = use("entry", "identity", List.of(DATA), v(4), List.of());
        var predicate = use("test", "identity", List.of(BOOL), v(4), List.of(new RegionStep(n(1), "condition")));
        var carry = use("next", "identity", List.of(DATA), v(4), List.of(new RegionStep(n(1), "body")));
        var graph = new Graph(List.of(formals.get(0), formals.get(1), formals.get(2), formals.get(3),
                new GraphValue(v(4), DATA), new GraphValue(v(5), DATA)),
                List.of(new GraphNode(n(0), new GraphOperation.Alias(), List.of(v(0)), List.of(v(4))),
                        new GraphNode(n(1), new GraphOperation.While(condition, body, 1),
                                List.of(v(4), v(1), v(2), v(3)), List.of(v(5)))),
                inputs, List.of(v(5)));
        var root = new ModelStructure(new LayerInfo("model", "Sequential", inputTypes, List.of(DATA), List.of()),
                List.of(entry, predicate, carry), Map.of());
        var schema = new StateSchema(List.of());
        var source = new Model.Source(new StatefulGraph(new CapturedGraph(graph, List.of(v(5)), List.of()), schema, List.of(), 1),
                root, PrecisionPolicy.FLOAT32, List.of(new Model.DataInput("carry", 0, Model.InputPolicy.EXACT),
                new Model.DataInput("wider", 1, Model.InputPolicy.EXACT), new Model.DataInput("first", 2, Model.InputPolicy.EXACT),
                new Model.DataInput("second", 3, Model.InputPolicy.EXACT)), List.of("output"), OptionalInt.empty(), Map.of());
        var state = StateSnapshot.of(schema, Map.of());
        var predicateId = predicate.useId().orElseThrow();
        var conditionPath = predicate.anchor().orElseThrow().region();
        var revision = ModelRevision.open(ModelPreparation.inference(Model.fromSource(source, state), state))
                .withOperand(predicateId, 0, new Anchor(conditionPath, v(3)));
        var invalidPredicate = assertThrows(IllegalArgumentException.class,
                () -> revision.withOperand(predicateId, 0, new Anchor(conditionPath, v(1))));
        assertTrue(invalidPredicate.getMessage().contains("scalar BOOL"), invalidPredicate::getMessage);
        var carryId = carry.useId().orElseThrow();
        var widerInBody = new Anchor(carry.anchor().orElseThrow().region(), v(1));
        var incompatible = assertThrows(IllegalArgumentException.class, () -> revision.withOperand(carryId, 0, widerInBody));
        assertTrue(incompatible.getMessage().contains("while carry"), incompatible::getMessage);

        var edited = revision.withOperand(entry.useId().orElseThrow(), 0, new Anchor(List.of(), v(1)))
                .withOperand(carryId, 0, widerInBody);
        assertEquals(List.of(wider), edited.definition().layer().outputs());
        assertEquals(List.of(wider), edited.definition().children().getLast().layer().inputs());
        assertEquals(List.of(wider), edited.definition().children().getLast().layer().outputs());
        var loop = edited.authoredSource().orElseThrow().graph().node(n(1)).operation();
        var test = loop.region("condition").graph();
        assertEquals(wider, test.value(test.inputs().getFirst()).descriptor());
    }

    @Test void retypesOnlyTheWhileConditionWithoutInvalidatingAnUnchangedBodyRepeat(@TempDir Path temp) throws Exception {
        var carry = BOOL.withShape(Shape.of(2));
        var wider = BOOL.withShape(Shape.of(3));
        var index = IDS.withShape(Shape.scalar());
        var condition = Model.builder().inputExact(carry).input("wider", wider).input("index", index)
                .named("select").identity().named("predicate").gather("index", 0).build();
        var block = Model.builder().inputExact(carry).named("next").identity().build();
        var body = Model.builder().inputExact(carry).input("wider", wider).input("index", index)
                .repeat("repeat", 2, block).named("publish").identity().build();
        var model = Model.builder().inputExact(carry).input("wider", wider).input("index", index)
                .whileLoop("loop", 1, condition, body, "wider", "index").build();
        var originalFile = temp.resolve("original.synmodel");
        Artifacts.save(originalFile, ModelPreparation.inference(model, model.initialState()));
        var original = ModelRevision.open(Artifacts.load(originalFile));
        var loop = original.definition().children().getLast();
        var check = loop.children().getFirst();
        var step = loop.children().get(1);
        var select = childOfKind(check, "Identity");
        var predicate = childOfKind(check, "Gather");
        var repeat = childOfKind(step, "Repeat");
        assertTrue(repeat.anchor().isEmpty());
        assertEquals(List.of(carry), repeat.layer().inputs());

        var before = original.authoredSource().orElseThrow().graph();
        var beforeLoop = assertInstanceOf(GraphOperation.While.class, whileNode(before).operation());
        var beforeCondition = beforeLoop.condition().graph();
        var selectAnchor = select.anchor().orElseThrow();
        var selectId = select.useId().orElseThrow();
        var bodyInput = childOfKind(step, "ScopeInput").anchor().orElseThrow();
        assertEquals(carry, beforeLoop.body().graph().value(bodyInput.result()).descriptor());
        var rejected = assertThrows(IllegalArgumentException.class, () -> original.withOperand(selectId, 0, bodyInput));
        assertTrue(rejected.getMessage().contains("different region"), rejected::getMessage);

        var widerFormal = beforeCondition.inputs().get(1);
        var edited = original.withOperand(selectId, 0, new Anchor(selectAnchor.region(), widerFormal));
        var editedFile = temp.resolve("edited.synmodel");
        Artifacts.save(editedFile, edited.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(editedFile));
        var revised = reopened.authoredSource().orElseThrow();
        var afterLoop = assertInstanceOf(GraphOperation.While.class, whileNode(revised.graph()).operation());
        var afterCondition = afterLoop.condition().graph();
        var revisedLoop = reopened.definition().children().getLast();
        var revisedCheck = revisedLoop.children().getFirst();
        var revisedSelect = childOfKind(revisedCheck, "Identity");
        var revisedPredicate = childOfKind(revisedCheck, "Gather");

        assertEquals(before.values(), revised.graph().values());
        assertEquals(beforeLoop.body(), afterLoop.body());
        assertEquals(step, revisedLoop.children().get(1));
        assertPorts(check, revisedCheck, check.layer().inputs(), check.layer().outputs());
        assertPorts(select, revisedSelect, List.of(wider), List.of(wider));
        assertPorts(predicate, revisedPredicate, List.of(wider, index), List.of(BOOL));
        assertEquals(selectAnchor, revisedSelect.anchor().orElseThrow());
        assertEquals(predicate.anchor(), revisedPredicate.anchor());
        assertEquals(List.of(widerFormal), new AuthoredPorts(afterCondition).inputs(revisedSelect));
        var expectedValues = new ArrayList<>(beforeCondition.values());
        expectedValues.set(selectAnchor.result().value(), new GraphValue(selectAnchor.result(), wider));
        assertEquals(expectedValues, afterCondition.values());
    }

    @Test void retypesScanScopesAndOrderedHistoriesButRejectsShapeChangingBypasses() {
        var sequence = DATA.withShape(Shape.of(3, 2, 2));
        var widerSequence = DATA.withShape(Shape.of(3, 2, 3));
        var emptySequence = DATA.withShape(Shape.of(0, 2, 2));
        var widerSlice = DATA.withShape(Shape.of(2, 3));
        var carryHistory = BOOL.withShape(Shape.of(3));
        var alias = new GraphOperation.Alias();
        var bodyResults = List.of(v(0), v(5));
        var bodyResiduals = List.of(v(0), v(3), v(5));
        var bodyGraph = new Graph(List.of(new GraphValue(v(0), BOOL), new GraphValue(v(1), DATA),
                new GraphValue(v(2), DATA), new GraphValue(v(3), DATA), new GraphValue(v(4), DATA), new GraphValue(v(5), DATA)),
                List.of(new GraphNode(n(0), alias, List.of(v(1)), List.of(v(3))),
                        new GraphNode(n(1), alias, List.of(v(3)), List.of(v(4))),
                        new GraphNode(n(2), alias, List.of(v(4)), List.of(v(5)))),
                List.of(v(0), v(1), v(2)), List.of(v(0), v(5), v(3)));
        var scan = new GraphOperation.Scan(new GraphRegion(bodyGraph, bodyResults, bodyResiduals),
                1, 1, 1, 1, true, false, 0, List.of(), Optional.empty());
        var graphInputs = List.of(v(0), v(1), v(2), v(3), v(4));
        var publications = List.of(v(6), v(7));
        var scanOutputs = List.of(v(6), v(7), v(8), v(9), v(10));
        var graph = new Graph(List.of(new GraphValue(v(0), BOOL), new GraphValue(v(1), sequence),
                new GraphValue(v(2), widerSequence), new GraphValue(v(3), emptySequence), new GraphValue(v(4), DATA),
                new GraphValue(v(5), sequence), new GraphValue(v(6), BOOL), new GraphValue(v(7), sequence),
                new GraphValue(v(8), carryHistory), new GraphValue(v(9), sequence), new GraphValue(v(10), sequence)),
                List.of(new GraphNode(n(0), alias, List.of(v(1)), List.of(v(5))),
                        new GraphNode(n(1), scan, List.of(v(0), v(5), v(4)), scanOutputs)), graphInputs, publications);
        var path = List.of(new RegionStep(n(1), "body"));
        var entry = use("entry", "Identity", List.of(sequence), v(5), List.of());
        var input = use("sample", "ScopeInput", List.of(DATA), v(3), path);
        var emit = use("emit", "Identity", List.of(DATA), v(4), path);
        var output = use("emission", "ScopeOutput", List.of(DATA), v(5), path);
        var step = new ModelStructure(new LayerInfo("step", "ScanStep", List.of(DATA), List.of(DATA), List.of()),
                List.of(input, emit, output), Map.of());
        var root = new ModelStructure(new LayerInfo("model", "Sequential", descriptors(graph, graphInputs),
                descriptors(graph, publications), List.of()), List.of(entry, step), Map.of());
        var source = new Model.Source(new StatefulGraph(new CapturedGraph(graph, publications, List.of()),
                new StateSchema(List.of()), List.of(), publications.size()), root, PrecisionPolicy.FLOAT32,
                List.of(new Model.DataInput("carry", 0, Model.InputPolicy.EXACT),
                        new Model.DataInput("sequence", 1, Model.InputPolicy.EXACT),
                        new Model.DataInput("wider", 2, Model.InputPolicy.EXACT),
                        new Model.DataInput("empty", 3, Model.InputPolicy.EXACT),
                        new Model.DataInput("invariant", 4, Model.InputPolicy.EXACT)),
                List.of("final", "emissions"), OptionalInt.empty(), Map.of());

        var entryUse = AuthoredModelEdit.find(source, entry.useId().orElseThrow());
        var wider = AuthoredModelEdit.replace(source, entryUse, alias, List.of(v(2)));
        var revisedStep = wider.structure().children().getLast();
        assertEquals(List.of(widerSlice), revisedStep.layer().inputs());
        assertEquals(List.of(widerSlice), revisedStep.layer().outputs());
        assertPorts(emit, childOfKind(revisedStep, "Identity"), List.of(widerSlice), List.of(widerSlice));
        var revisedScan = assertInstanceOf(GraphOperation.Scan.class, wider.graph().node(n(1)).operation());
        assertEquals(List.of(BOOL, widerSlice, DATA), descriptors(revisedScan.body().graph(), bodyGraph.inputs()));
        assertEquals(List.of(BOOL, widerSequence, carryHistory, widerSequence, widerSequence),
                descriptors(wider.graph(), scanOutputs));

        var emitUse = AuthoredModelEdit.find(wider, emit.useId().orElseThrow());
        var rewired = AuthoredModelEdit.replace(wider, emitUse, alias, List.of(v(2)));
        var rewiredScan = assertInstanceOf(GraphOperation.Scan.class, rewired.graph().node(n(1)).operation());
        assertTrue(rewiredScan.reverse());
        assertEquals(bodyResults, rewiredScan.body().results());
        assertEquals(bodyResiduals, rewiredScan.body().residuals());
        assertEquals(bodyGraph.outputs(), rewiredScan.body().graph().outputs());
        assertEquals(List.of(BOOL, sequence, carryHistory, widerSequence, sequence), descriptors(rewired.graph(), scanOutputs));

        var empty = AuthoredModelEdit.replace(source, entryUse, alias, List.of(v(3)));
        assertEquals(List.of(BOOL, emptySequence, BOOL.withShape(Shape.of(0)), emptySequence, emptySequence),
                descriptors(empty.graph(), scanOutputs));
        var bypass = assertThrows(IllegalArgumentException.class,
                () -> AuthoredRemoval.remove(source, entry, new Anchor(List.of(), v(3))));
        assertTrue(bypass.getMessage().contains("Cannot retype a nested graph boundary"), bypass::getMessage);
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void rewiresFluentScanOnlyWhenItsDeclaredTimeAxisKeepsTheSamePosition(boolean multiOutput) {
        var scalar = DATA.withShape(Shape.scalar());
        var sequence = DATA.withShape(Shape.of(3));
        var higherRank = DATA.withShape(Shape.of(2, 3));
        var longer = DATA.withShape(Shape.of(4));
        var empty = DATA.withShape(Shape.of(0));
        var dynamicTime = DATA.withShape(Shape.ofDimensions(new DynamicDimension("T")));
        var step = Model.builder().inputExact(scalar).input("invariant", scalar).named("emit").identity().build();
        if (multiOutput) step = withCarriedIndex(step);
        var model = Model.builder().inputExact(sequence).input("higherRank", higherRank)
                .input("longer", longer).input("empty", empty).input("dynamicTime", dynamicTime).input("invariant", scalar)
                .named("entry").identity().scan("scan", step, 0, 1, -1, false, 0, "invariant").build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var entry = revision.definition().children().getFirst().useId().orElseThrow();
        var tail = revision.definition().children().getLast();
        var scan = multiOutput ? childOfKind(tail, "Scan") : tail;
        assertEquals(!multiOutput, scan.anchor().isPresent());

        var failure = assertThrows(IllegalArgumentException.class,
                () -> revision.withOperand(entry, 0, new Anchor(List.of(), dataValue(source, 1))));
        assertTrue(failure.getMessage().contains("Scan scan sequence input 0"), failure::getMessage);
        assertTrue(failure.getMessage().contains("sequenceAxis -1 would move from physical axis 0 to 1"), failure::getMessage);

        var dynamic = assertThrows(IllegalArgumentException.class,
                () -> revision.withOperand(entry, 0, new Anchor(List.of(), dataValue(source, 4))));
        assertTrue(dynamic.getMessage().contains("requires a static time extent"), dynamic::getMessage);

        var validSequences = List.of(longer, empty);
        for (int i = 0; i < validSequences.size(); i++) {
            var replacement = validSequences.get(i);
            var edited = revision.withOperand(entry, 0, new Anchor(List.of(), dataValue(source, 2 + i)));
            var revisedTail = edited.definition().children().getLast();
            var revisedScan = multiOutput ? childOfKind(revisedTail, "Scan") : revisedTail;
            assertPorts(scan, revisedScan, List.of(replacement, scalar),
                    multiOutput ? List.of(replacement, replacement) : List.of(replacement));
            assertEquals(List.of(replacement), edited.definition().layer().outputs());
        }
    }

    @Test void rejectsAnUnbindableBatchShapeDuringAuthoredScanRetype() {
        var batch = new DynamicDimension("B");
        var time = new StaticDimension(3);
        var width = new StaticDimension(2);
        var initial = DATA.withShape(Shape.of(3, 2, 2));
        var invalid = DATA.withShape(Shape.ofDimensions(time, batch, batch));
        var valid = DATA.withShape(Shape.ofDimensions(time, batch, width));
        var step = Model.builder().inputExact(DATA.withShape(Shape.of(2, 2))).named("emit").identity().build();
        var model = Model.builder().inputExact(initial).input("invalid", invalid).input("valid", valid)
                .named("entry").identity().scan("scan", step, 0, 1, 0, false, 0).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var entry = revision.definition().children().getFirst().useId().orElseThrow();
        assertThrows(IllegalArgumentException.class,
                () -> revision.withOperand(entry, 0, new Anchor(List.of(), dataValue(source, 1))));

        var edited = revision.withOperand(entry, 0, new Anchor(List.of(), dataValue(source, 2)));
        var rebuilt = edited.build(true).model().orElseThrow();
        var args = rebuilt.inputDescriptors().stream().map(Tensor::input).toList();
        assertEquals(valid, rebuilt.forward(args).getFirst().descriptor());
    }

    @Test void refusesToRetypeADescriptorSensitiveTupleCallbackInsideAWhile() {
        var carry = BOOL.withShape(Shape.of(2));
        var wider = BOOL.withShape(Shape.of(3));
        var index = IDS.withShape(Shape.scalar());
        var condition = Model.builder().inputExact(carry).input("index", index)
                .named("predicate").gather("index", 0).build();
        var body = Model.define(PrecisionPolicy.FLOAT32, List.of(carry, index), new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(List.of(data.getFirst(), Tensor.scalar(ScalarValue.int64(
                        data.getFirst().descriptor().shape().dimension(0).staticSize().orElseThrow() - 1)))));
        var model = Model.builder().inputExact(carry).input("wider", wider).input("index", index).input("same", carry)
                .named("entry").identity().whileLoop("loop", 2, condition, body, 1, "index").build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var entry = revision.definition().children().getFirst().useId().orElseThrow();

        var rejected = assertThrows(IllegalArgumentException.class, () -> revision.withOperand(entry, 0,
                new Anchor(List.of(), dataValue(source, 1))));
        assertTrue(rejected.getMessage().contains("Opaque use"), rejected::getMessage);
        var rewired = revision.withOperand(entry, 0, new Anchor(List.of(), dataValue(source, 3)));
        var graph = rewired.authoredSource().orElseThrow().graph();
        assertEquals(List.of(dataValue(source, 3)), new AuthoredPorts(graph).inputs(rewired.definition().children().getFirst()));
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2})
    void retypesFluentWhileBoundariesAndTheirUsesAfterReopening(int carryCount, @TempDir Path temp) throws Exception {
        var carry = BOOL.withShape(Shape.of(2));
        var wider = BOOL.withShape(Shape.of(3));
        var index = IDS.withShape(Shape.scalar());
        var condition = Model.builder().inputExact(carry).input("index", index)
                .named("predicate").gather("index", 0).build();
        var body = Model.builder().inputExact(carry).input("index", index)
                .named("next").identity().build();
        if (carryCount == 2) body = withCarriedIndex(body);
        var builder = Model.builder().inputExact(carry).input("wider", wider).input("index", index)
                .named("entry").identity();
        var model = (carryCount == 1 ? builder.whileLoop("loop", 1, condition, body, "index")
                : builder.whileLoop("loop", 2, condition, body, 0, "index")).build();
        var original = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var entry = original.definition().children().getFirst();
        var selection = original.definition().children().getLast();
        var loop = carryCount == 1 ? selection : childOfKind(selection, "While");
        var check = loop.children().getFirst();
        var step = loop.children().get(1);
        var predicate = childOfKind(check, "Gather");
        var next = childOfKind(step, "Identity");

        var source = original.authoredSource().orElseThrow();
        var widerInput = dataValue(source, 1);
        var edited = original.withOperand(entry.useId().orElseThrow(), 0, new Anchor(List.of(), widerInput));
        var file = temp.resolve("retyped-while.synmodel");
        Artifacts.save(file, edited.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(file));
        var root = reopened.definition();
        var revisedEntry = root.children().getFirst();
        var revisedSelection = root.children().getLast();
        var revisedLoop = carryCount == 1 ? revisedSelection : childOfKind(revisedSelection, "While");
        var revisedCheck = revisedLoop.children().getFirst();
        var revisedStep = revisedLoop.children().get(1);
        var revisedPredicate = childOfKind(revisedCheck, "Gather");
        var revisedNext = childOfKind(revisedStep, "Identity");
        var inputs = List.of(wider, index);
        var outputs = inputs.subList(0, carryCount);

        assertEquals(original.definition().layer().inputs(), root.layer().inputs());
        assertEquals(List.of(wider), root.layer().outputs());
        assertPorts(entry, revisedEntry, List.of(wider), List.of(wider));
        assertPorts(loop, revisedLoop, inputs, outputs);
        assertPorts(check, revisedCheck, inputs, List.of(BOOL));
        assertPorts(step, revisedStep, inputs, outputs);
        assertPorts(predicate, revisedPredicate, inputs, List.of(BOOL));
        assertPorts(next, revisedNext, List.of(wider), List.of(wider));

        var graph = reopened.authoredSource().orElseThrow().graph();
        var node = whileNode(graph);
        var operation = assertInstanceOf(GraphOperation.While.class, node.operation());
        assertEquals(carryCount, operation.carryCount());
        assertEquals(List.of(revisedEntry.anchor().orElseThrow().result(), dataValue(source, 2)), node.inputs());
        assertEquals(List.of(widerInput), new AuthoredPorts(graph).inputs(revisedEntry));
        assertEquals(outputs, descriptors(graph, node.outputs()));
        assertEquals(inputs, descriptors(operation.condition().graph(), operation.condition().graph().inputs()));
        assertEquals(inputs, descriptors(operation.body().graph(), operation.body().graph().inputs()));
        assertEquals(outputs, descriptors(operation.body().graph(), operation.body().results()));
        var conditionGraph = operation.condition().graph();
        assertEquals(conditionGraph.inputs(), new AuthoredPorts(conditionGraph).inputs(revisedCheck));
        assertEquals(List.of(new RegionStep(node.id(), "condition")), revisedPredicate.anchor().orElseThrow().region());
        assertEquals(List.of(new RegionStep(node.id(), "body")), revisedNext.anchor().orElseThrow().region());
        if (carryCount == 2) {
            assertPorts(selection, revisedSelection, List.of(wider), List.of(wider));
            assertTrue(revisedLoop.anchor().isEmpty());
            assertScopeAliases(graph, loop, revisedLoop, "ScopeInput", node.inputs());
            var outputAliases = assertScopeAliases(graph, loop, revisedLoop, "ScopeOutput", node.outputs());
            assertEquals(List.of(outputAliases.getFirst()), new AuthoredPorts(graph).inputs(revisedSelection));
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void movesAWhileWithANativeZeroRepeatBodyWithoutChangingItsTuple(boolean extraScopeMetadata, @TempDir Path temp)
            throws Exception {
        var carry = BOOL.withShape(Shape.of(2));
        var index = IDS.withShape(Shape.scalar());
        var tuple = List.of(carry, index);
        var condition = Model.builder().inputExact(carry).input("index", index).gather("index", 0).build();
        var skipped = Model.define(PrecisionPolicy.FLOAT32, tuple, new StateSchema(List.of()), Map.of(),
                (data, state, mode) -> ForwardResult.of(data));
        var body = ControlFlow.repeat("skip", 0, skipped);
        var model = Model.builder().inputExact(carry).input("index", index).input("spare", carry)
                .named("entry").identity().whileLoop("loop", 2, condition, body, 0, "index").build();
        var source = model.source().orElseThrow();
        var outer = whileNode(source.graph());
        var oldBody = assertInstanceOf(GraphOperation.While.class, outer.operation()).body();
        var nativeRepeat = childOfKind(childOfKind(source.structure().children().getLast(), "While"), "Repeat");
        assertEquals(List.of("RepeatPort", "RepeatPort"), nativeRepeat.children().stream().map(use -> use.layer().kind()).toList());

        var path = List.of(new RegionStep(outer.id(), "body"));
        var tree = source.structure();
        if (extraScopeMetadata) {
            var marker = use("skip/input", "ScopeInput", List.of(carry), oldBody.graph().inputs().getFirst(), path);
            tree = AuthoredModelEdit.editUse(tree, nativeRepeat.useId().orElseThrow(),
                    repeat -> withChildren(repeat, List.of(repeat.children().getFirst(), repeat.children().getLast(), marker)));
        }
        // Keep the independent replacement after the loop in the authored graph, not in its dependency chain.
        var late = use("late", "Identity", List.of(carry), v(source.graph().values().size()), List.of());
        var values = new ArrayList<>(source.graph().values());
        var result = late.anchor().orElseThrow().result();
        values.add(new GraphValue(result, carry));
        var nodes = new ArrayList<>(source.graph().nodes());
        nodes.add(new GraphNode(n(nodes.size()), new GraphOperation.Alias(), List.of(dataValue(source, 2)), List.of(result)));
        var graph = new Graph(values, nodes, source.graph().inputs(), source.graph().outputs());
        var original = openAuthored(model, withChildren(tree, List.of(tree.children().getFirst(), tree.children().getLast(), late)), graph);
        var entry = original.definition().children().getFirst();
        var edited = original.withOperand(entry.useId().orElseThrow(), 0, late.anchor().orElseThrow());
        var file = temp.resolve("moved-zero-repeat.synmodel");
        Artifacts.save(file, edited.build(true).artifact());
        var reopened = ModelRevision.open(Artifacts.load(file));
        var restored = reopened.authoredSource().orElseThrow();
        var after = whileNode(restored.graph());
        var revisedBody = assertInstanceOf(GraphOperation.While.class, after.operation()).body();
        var revisedRepeat = AuthoredModelEdit.declaration(restored, nativeRepeat.useId().orElseThrow());
        var afterPath = List.of(new RegionStep(after.id(), "body"));

        assertNotEquals(path, afterPath);
        assertEquals(graph.values(), restored.graph().values());
        var revisedEntry = reopened.definition().children().getFirst();
        assertEquals(List.of(result), new AuthoredPorts(restored.graph()).inputs(revisedEntry));
        assertEquals(List.of(revisedEntry.anchor().orElseThrow().result(), dataValue(restored, 1)), after.inputs());
        assertPorts(nativeRepeat, revisedRepeat, tuple, tuple);
        for (int i = 0; i < tuple.size(); i++) {
            var port = revisedRepeat.children().get(i);
            var prior = nativeRepeat.children().get(i);
            var anchor = port.anchor().orElseThrow();
            assertPorts(prior, port, List.of(tuple.get(i)), List.of(tuple.get(i)));
            assertEquals(new Anchor(afterPath, prior.anchor().orElseThrow().result()), anchor);
            assertEquals(revisedBody.results().get(i), anchor.result());
            assertEquals(List.of(revisedBody.graph().inputs().get(i)), new AuthoredPorts(revisedBody.graph()).inputs(port));
        }
        if (extraScopeMetadata) {
            var marker = childOfKind(revisedRepeat, "ScopeInput");
            assertEquals(new Anchor(afterPath, revisedBody.graph().inputs().getFirst()), marker.anchor().orElseThrow());
        }
        var actuals = source.structure().layer().inputs().stream().map(Tensor::input).toList();
        var output = reopened.build(true).model().orElseThrow().forward(actuals).getFirst();
        assertEquals(List.of(actuals.get(2), actuals.get(1)), output.provenance().orElseThrow().producer().inputs());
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

    @Test void rejectsRetypingThatWouldChangeTheDeclaredActivationAxisOrPrecision() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var rankThree = input.withShape(Shape.of(2, 3, 4));
        var narrow = new TensorDescriptor(DataType.BFLOAT16, input.shape());
        var compatible = input.withShape(Shape.of(4, 3));
        var model = Model.builder().inputExact(input).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .input("rankThree", rankThree).input("narrow", narrow).input("compatible", compatible)
                .named("entry").identity().named("probabilities").softmax(-1).build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var entry = revision.definition().children().getFirst().useId().orElseThrow();
        for (int port : List.of(1, 2)) {
            var replacement = new Anchor(List.of(), dataValue(source, port));
            var failure = assertThrows(IllegalArgumentException.class, () -> revision.withOperand(entry, 0, replacement));
            assertTrue(failure.getMessage().contains("probabilities"), failure::getMessage);
            var bypass = assertThrows(IllegalArgumentException.class, () -> revision.withoutUse(entry, replacement));
            assertTrue(bypass.getMessage().contains("probabilities"), bypass::getMessage);
        }
        var edited = revision.withOperand(entry, 0, new Anchor(List.of(), dataValue(source, 3)));
        var probabilities = edited.definition().children().getLast();
        assertEquals("-1", probabilities.attributes().get("axis"));
        assertEquals(List.of(compatible), probabilities.layer().outputs());
        assertEquals(compatible, edited.build(true).model().orElseThrow().outputDescriptor());
        var bypass = revision.withoutUse(entry, new Anchor(List.of(), dataValue(source, 3)));
        assertEquals(compatible, bypass.build(true).model().orElseThrow().outputDescriptor());
    }

    @Test void refusesReplacingAnUnrankedActivationResultOwnedByAnotherUse() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.unranked());
        var model = Model.builder().inputExact(input).named("normalize").softmax(-1).build();
        var source = model.source().orElseThrow();
        var tree = source.structure();
        var original = tree.children().getFirst();
        var savedLayer = original.layer();
        var mirror = new ModelStructure(new LayerInfo("mirror", savedLayer.kind(), savedLayer.inputs(),
                savedLayer.outputs(), List.of()), List.of(), original.attributes(), Optional.of(UUID.randomUUID()),
                List.of(), original.anchor());
        var shared = AuthoredModelEdit.withStructure(source, new ModelStructure(tree.layer(), List.of(original, mirror),
                tree.attributes(), tree.useId(), tree.stateUses(), tree.anchor()));
        var snapshot = model.initialState();
        var revision = ModelRevision.open(ModelPreparation.inference(Model.fromSource(shared, snapshot), snapshot));
        var exception = assertThrows(IllegalArgumentException.class,
                () -> revision.withActivationAxis(original.useId().orElseThrow(), 0));
        assertTrue(exception.getMessage().contains("also anchored at mirror"), exception::getMessage);
    }

    @Test void identityUsesTheActualReconnectedCastRatherThanItsPreviousInputType() {
        var input = new TensorDescriptor(DataType.BFLOAT16, Shape.of(2, 3));
        var model = Model.builder().input(input).precision(PrecisionPolicy.FLOAT32).named("pass").identity().build();
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var source = revision.authoredSource().orElseThrow();
        var use = revision.definition().children().getFirst();
        var useId = use.useId().orElseThrow();
        var raw = dataValue(source, 0);
        var prepared = new AuthoredPorts(source.graph()).inputs(use).getFirst();

        var changed = revision.withOperand(useId, 0, new Anchor(List.of(), raw));
        assertEquals(List.of(input), changed.definition().children().getFirst().layer().inputs());
        var restored = changed.withOperand(useId, 0, new Anchor(List.of(), prepared));
        var exact = restored.authoredSource().orElseThrow();
        var revised = restored.definition().children().getFirst();
        assertEquals(List.of(prepared), new AuthoredPorts(exact.graph()).inputs(revised));
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, input.shape())), revised.layer().inputs());
    }

    @Test void refusesToSaveOutOfDateInputsForUnanchoredAndOpaqueDescendants() {
        var input = DATA.withShape(Shape.of(2, 4, 3));
        for (boolean opaque : List.of(false, true)) {
            var builder = Model.builder().inputExact(input).input("ids", IDS).named("gather").gather("ids", 1).named("tail");
            var model = (opaque ? builder.then(value -> value.sum()) : builder.maxPool1d(1)).build();
            var revision = ModelRevision.open(opaque ? ModelPreparation.inference(model, model.initialState())
                    : historicalUnanchored(model, "tail"));
            var gather = revision.definition().children().getFirst().useId().orElseThrow();
            var failure = assertThrows(IllegalArgumentException.class, () -> revision.withGatherAxis(gather, 0));
            assertTrue(failure.getMessage().contains("tail"), failure::getMessage);
            assertEquals("1", revision.definition().children().getFirst().attributes().get("axis"));
            var compatible = revision.withGatherAxis(gather, -2).build(true);
            assertEquals(model.outputDescriptor(), compatible.model().orElseThrow().outputDescriptor());
        }
    }

    @Test void changesTheAxisWithAnUnaffectedUnanchoredLayerBeforeGather() {
        var input = DATA.withShape(Shape.of(2, 1, 4));
        var ids = IDS.withShape(Shape.of(3));
        var model = Model.builder().inputExact(input).named("prefix").maxPool1d(1)
                .input("ids", ids).named("gather").gather("ids", 1).build();
        var original = ModelRevision.open(historicalUnanchored(model, "prefix"));
        var gather = original.definition().children().getLast().useId().orElseThrow();
        var edited = original.withGatherAxis(gather, 0).build(true).artifact();
        var reopened = ModelRevision.open(edited);
        assertEquals(original.definition().children().getFirst().layer(), reopened.definition().children().getFirst().layer());
        assertEquals(Shape.of(3, 1, 4), reopened.definition().layer().outputs().getFirst().shape());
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

    private static GraphRegion whileRegion(List<GraphValue> formals, List<ValueId> inputs, ValueId operand) {
        var values = new ArrayList<>(formals);
        var result = v(values.size());
        values.add(new GraphValue(result, values.get(operand.value()).descriptor()));
        var results = List.of(result);
        var graph = new Graph(values, List.of(new GraphNode(n(0), new GraphOperation.Alias(), List.of(operand), results)),
                inputs, results);
        return new GraphRegion(graph, results, List.of());
    }

    private static ModelStructure use(String name, String kind, List<TensorDescriptor> inputs, ValueId result, List<RegionStep> path) {
        return new ModelStructure(new LayerInfo(name, kind, inputs, List.of(inputs.getFirst()), List.of()), List.of(), Map.of(),
                Optional.of(UUID.randomUUID()), List.of(), Optional.of(new Anchor(path, result)));
    }

    private static ModelStructure childOfKind(ModelStructure parent, String kind) {
        return parent.children().stream().filter(child -> child.layer().kind().equalsIgnoreCase(kind))
                .findFirst().orElseThrow();
    }

    private static void assertPorts(ModelStructure before, ModelStructure after, List<TensorDescriptor> inputs,
                                    List<TensorDescriptor> outputs) {
        assertEquals(before.useId().orElseThrow(), after.useId().orElseThrow());
        assertEquals(inputs, after.layer().inputs());
        assertEquals(outputs, after.layer().outputs());
    }

    private static Model withCarriedIndex(Model model) {
        var source = model.source().orElseThrow();
        var graph = source.graph();
        var outputs = List.of(graph.outputs().getFirst(), dataValue(source, 1));
        var root = source.structure();
        var layer = root.layer();
        var structure = new ModelStructure(new LayerInfo(layer.name(), layer.kind(), layer.inputs(), layer.inputs(), layer.stateNames()),
                root.children(), root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var computation = new StatefulGraph(new CapturedGraph(
                new Graph(graph.values(), graph.nodes(), graph.inputs(), outputs), outputs, List.of()),
                source.computation().schema(), List.of(), 2);
        return Model.fromSource(new Model.Source(computation, structure, source.precision(), source.inputs(),
                List.of("value", "index"), source.modeInputIndex(), source.stateSlots()), model.initialState());
    }

    private static ModelRevision openAuthored(Model model, ModelStructure tree, Graph graph) {
        var source = model.source().orElseThrow();
        var computation = new StatefulGraph(new CapturedGraph(graph, source.computation().graph().forwardOutputs(), List.of()),
                source.computation().schema(), source.computation().bindings(), source.computation().forwardOutputCount());
        var rewritten = Model.fromSource(new Model.Source(computation, tree, source.precision(), source.inputs(),
                source.outputNames(), source.modeInputIndex(), source.stateSlots()), model.initialState());
        return ModelRevision.open(ModelPreparation.inference(rewritten, rewritten.initialState()));
    }

    private static ModelStructure withChildren(ModelStructure use, List<ModelStructure> children) {
        return new ModelStructure(use.layer(), children, use.attributes(), use.useId(), use.stateUses(), use.anchor());
    }

    private static ValueId dataValue(Model.Source source, int index) {
        return source.graph().inputs().get(source.inputs().get(index).graphInputIndex());
    }

    private static GraphNode whileNode(Graph graph) {
        return graph.nodes().stream().filter(node -> node.operation() instanceof GraphOperation.While).findFirst().orElseThrow();
    }

    private static List<TensorDescriptor> descriptors(Graph graph, List<ValueId> values) {
        return values.stream().map(value -> graph.value(value).descriptor()).toList();
    }

    private static List<ValueId> assertScopeAliases(Graph graph, ModelStructure before, ModelStructure after,
                                                    String kind, List<ValueId> operands) {
        var prior = before.children().stream().filter(child -> child.layer().kind().equals(kind)).toList();
        var revised = after.children().stream().filter(child -> child.layer().kind().equals(kind)).toList();
        assertEquals(operands.size(), revised.size());
        var ports = new AuthoredPorts(graph);
        var aliases = new ArrayList<ValueId>(revised.size());
        for (int i = 0; i < operands.size(); i++) {
            var expected = List.of(graph.value(operands.get(i)).descriptor());
            assertPorts(prior.get(i), revised.get(i), expected, expected);
            var anchor = revised.get(i).anchor().orElseThrow();
            assertTrue(anchor.region().isEmpty());
            assertInstanceOf(GraphOperation.Alias.class, ports.producer(anchor.result()).operation());
            assertEquals(List.of(operands.get(i)), ports.inputs(revised.get(i)));
            aliases.add(anchor.result());
        }
        return aliases;
    }

    static ModelArtifact historicalUnanchored(Model model, String name) {
        var source = model.source().orElseThrow();
        var root = source.structure();
        var children = root.children().stream().map(use -> use.layer().name().equals(name)
                ? new ModelStructure(use.layer(), List.of(), Map.of()) : use).toList();
        var tree = new ModelStructure(root.layer(), children, root.attributes(), root.useId(), root.stateUses(), root.anchor());
        var historical = new Model.Source(source.computation(), tree, source.precision(), source.inputs(), source.outputNames(),
                source.modeInputIndex(), source.stateSlots());
        return ModelPreparation.inference(Model.fromSource(historical, model.initialState()), model.initialState());
    }

    private static GraphOperation gather(int axis) { return new GraphOperation.Primitive(new IndexOperation.Gather(axis)); }
    private static ValueId v(int i) { return new ValueId(i); }
    private static NodeId n(int i) { return new NodeId(i); }
}
