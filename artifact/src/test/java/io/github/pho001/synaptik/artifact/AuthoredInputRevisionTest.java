package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.internal.PrimitiveBlockPlan;
import io.github.pho001.synaptik.nn.internal.WiredPlan;
import io.github.pho001.synaptik.nn.layers.control.ControlFlow;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredInputRevisionTest {
    private static final String WEIGHT = "projection/weight";
    private static final String BIAS = "projection/bias";
    private static final long SEED = 41;
    @TempDir Path directory;

    @Test void retypesAnOrderedPublicSignatureAndItsDirectProjection() throws IOException {
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var side = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var model = Model.builder().inputExact(data).input("labels", side).named("project").identity().build();
        var saved = ModelPreparation.inference(model, model.initialState());
        var named = new ModelArtifact(saved.program().withPortNames(List.of("features", "class-ids"), List.of("projected")),
                saved.state());
        var revision = ModelRevision.open(named);
        var before = revision.authoredSource().orElseThrow();
        assertSame(revision, revision.withInputShapes(List.of(data.shape(), side.shape())));
        assertThrows(IllegalArgumentException.class, () -> revision.withInputShapes(List.of(data.shape())));

        var dataShape = Shape.of(4, 6);
        var sideShape = Shape.of(4);
        var edited = roundTrip("projection", revision.withInputShapes(List.of(dataShape, sideShape)).build(true).artifact());
        var source = edited.program().source().orElseThrow();
        assertEquals(before.inputs(), source.inputs());
        assertEquals(before.outputNames(), source.outputNames());
        assertEquals(List.of("features", "class-ids"), edited.program().inputNames());
        assertEquals(List.of("projected"), edited.program().outputNames());
        assertEquals(List.of(new ValueType.Tensor(data.withShape(dataShape)), new ValueType.Tensor(side.withShape(sideShape))),
                edited.program().inputTypes());
        assertEquals(List.of(new ValueType.Tensor(data.withShape(dataShape))), edited.program().outputTypes());

        var projection = source.structure().children().getFirst();
        var original = before.structure().children().getFirst();
        assertEquals(original.useId(), projection.useId());
        assertEquals(original.anchor(), projection.anchor());
        var result = projection.anchor().orElseThrow().result();
        var producer = new AuthoredPorts(source.graph()).producer(result);
        assertInstanceOf(GraphOperation.Alias.class, producer.operation());
        assertEquals(List.of(source.graph().inputs().get(source.inputs().getFirst().graphInputIndex())), producer.inputs());
        assertEquals(result, source.computation().graph().forwardOutputs().getFirst());
    }

    @Test void resizesOnlyTheIncompatibleLinearWeightAndKeepsTheDynamicBatch() throws IOException {
        var model = linear(12);
        var bias = ByteBuffer.allocate(8 * Float.BYTES).order(ByteOrder.nativeOrder());
        for (int i = 0; i < 8; i++) bias.putFloat(i + 1);
        var values = model.initialState(Map.of(BIAS, bias.array()));
        var original = roundTrip("original-linear", ModelPreparation.inference(model, values));
        var revision = ModelRevision.open(original);
        var before = revision.authoredSource().orElseThrow();

        var built = revision.withInputShapes(List.of(batch(16))).build(true);
        assertEquals(List.of(WEIGHT), built.initialized().stream().map(StateEntry::name).toList());
        assertEquals(List.of(BIAS), built.retained().stream().map(StateEntry::name).toList());
        var edited = roundTrip("resized-linear", built.artifact());
        var after = edited.program().source().orElseThrow();
        assertEquals(before.stateSlots(), after.stateSlots());
        assertEquals(before.structure().children().getFirst().useId(), after.structure().children().getFirst().useId());
        assertEquals(List.of(new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, batch(16)))), edited.program().inputTypes());
        assertEquals(original.program().outputTypes(), edited.program().outputTypes());
        var expected = linear(16);
        assertEquals(expected.schema(), edited.state().schema());
        var expectedState = expected.initialState();
        assertEquals(-1L, expectedState.data(WEIGHT).mismatch(edited.state().data(WEIGHT)));
        assertEquals(-1L, values.data(BIAS).mismatch(edited.state().data(BIAS)));
        assertEquals(ModelPreparation.inference(expected, expectedState).program().inference(), edited.program().inference());
    }

    @ParameterizedTest
    @EnumSource(value = PrecisionPolicy.class, names = {"FLOAT32", "MIXED_BFLOAT16"})
    void retypesFullLstmControlsWithoutResettingWeights(PrecisionPolicy policy) throws IOException {
        var model = fullLstm(2, policy);
        var state = model.initialState();
        var saved = roundTrip("full-lstm", ModelPreparation.inference(model, state));

        var resized = ModelRevision.open(saved).withInputShapes(List.of(Shape.of(4, 5, 6))).build(true);
        assertEquals(state.schema().entries(), resized.retained());
        assertTrue(resized.initialized().isEmpty());
        for (var slot : resized.retained())
            assertEquals(-1L, state.data(slot.name()).mismatch(resized.artifact().state().data(slot.name())), slot.name());
        var expected = fullLstm(5, policy);
        assertEquals(ModelPreparation.inference(expected, state).program().inference(), resized.artifact().program().inference());

        var reopened = ModelRevision.open(roundTrip("retyped-full-lstm", resized.artifact()));
        var retyped = reopened.withInputShapes(List.of(Shape.of(4, 3, 6))).build(true).artifact();
        var smaller = fullLstm(3, policy);
        assertEquals(ModelPreparation.inference(smaller, state).program().inference(), retyped.program().inference());
    }

    @ParameterizedTest
    @ValueSource(ints = {1, 2, 3})
    void refusesToReplaceANonDefaultRecurrentControlWhenResizing(int operand) throws IOException {
        var model = fullLstm(2, PrecisionPolicy.FLOAT32);
        var source = model.source().orElseThrow();
        var ports = new AuthoredPorts(source.graph());
        var sequence = source.structure().children().getFirst().anchor().orElseThrow().result();
        var recurrent = ports.producer(sequence);
        var fill = ports.producer(recurrent.inputs().get(operand));
        var old = (Operation.Full) ((GraphOperation.Primitive) fill.operation()).operation();
        var value = operand == 1 ? ScalarValue.int64(3) : ScalarValue.float32(0.5f);
        var replacement = new GraphOperation.Primitive(new Operation.Full(old.shape(), value));
        // Change only the stored control value; the authored declaration and every descriptor still match.
        var graph = GraphEdit.replace(source.graph(), fill.id(), replacement, List.of()).graph();
        var changed = AuthoredHead.revised(source, graph, source.structure(), source.computation().schema().entries(),
                source.stateSlots());
        var state = model.initialState();
        var fixture = Model.fromSource(changed, state);
        var saved = roundTrip("recurrent-control-" + operand, ModelPreparation.inference(fixture, state));

        var revision = ModelRevision.open(saved);
        var failure = assertThrows(IllegalArgumentException.class,
                () -> revision.withInputShapes(List.of(Shape.of(4, 5, 6))));
        var expected = switch (operand) {
            case 1 -> "recurrent validLengths shape mismatch";
            case 2 -> "recurrent hidden batch mismatch";
            case 3 -> "recurrent initialCell shape mismatch";
            default -> throw new AssertionError(operand);
        };
        assertTrue(failure.getMessage().contains(expected), failure::getMessage);
    }

    private static Model fullLstm(long batch, PrecisionPolicy policy) {
        return Model.builder().inputExact(floats(4, batch, 6)).precision(policy).seed(SEED)
                .named("encoder").lstm(3).named("last").finalHidden().build();
    }

    @Test void cannotRecreateAnIncompatibleWeightWithoutItsInitializer() {
        var model = linear(12).withInitialization(WEIGHT, (slot, seed) -> new byte[8 * 12 * Float.BYTES], 0);
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var batched = revision.withInputShapes(List.of(Shape.of(4, 12))).build(true);
        assertEquals(List.of(new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 8)))),
                batched.artifact().program().outputTypes());
        assertTrue(batched.initialized().isEmpty());
        var edited = revision.withInputShapes(List.of(batch(16)));
        assertEquals("No authored initializer for state: " + WEIGHT,
                assertThrows(IllegalArgumentException.class, () -> edited.build(true)).getMessage());
    }

    @ParameterizedTest
    @EnumSource(value = DataType.class, names = {"FLOAT32", "BFLOAT16"})
    void refusesAnOpaqueCallbackThatBakedTheFixedInputWidthIntoAConstant(DataType type) throws IOException {
        var input = new TensorDescriptor(type, Shape.of(2, 12));
        var model = Model.builder().input(input).precision(PrecisionPolicy.FLOAT32).named("baked-width")
                .then(value -> Tensor.scalar(ScalarValue.int64(value.descriptor().shape().dimension(1).staticSize().orElseThrow())))
                .build();
        var saved = roundTrip("opaque-width", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);
        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withInputShapes(List.of(Shape.of(2, 16))));
        assertTrue(failure.getMessage().contains("baked-width"), failure::getMessage);
    }

    @Test void refusesACallbackThatBakesItsInputWidthEvenWhenItMatchesALegacyScaleShift() throws IOException {
        var model = new LayerState(PrecisionPolicy.FLOAT32).authoredModel("baked-scale", "ScaleShift",
                Map.of("scale", "12", "offset", "1", "legacyPrimitive", "true", "primitiveBoundary", "true"),
                List.of(floats(2, 12)), List.of("arg/0"), List.of("output"),
                (inputs, bindings, mode) -> {
                    var value = inputs.getFirst();
                    var width = value.descriptor().shape().dimension(1).staticSize().orElseThrow();
                    return ForwardResult.of(value.mul(ScalarValue.float32(width)).add(ScalarValue.float32(1)));
                });
        var saved = roundTrip("baked-scale", ModelPreparation.inference(model, model.initialState()));
        var failure = assertThrows(IllegalArgumentException.class,
                () -> ModelRevision.open(saved).withInputShapes(List.of(Shape.of(2, 16))));
        assertTrue(failure.getMessage().contains("baked-scale"), failure::getMessage);
    }

    @Test void reconnectsALaterPrimitiveOperandWithoutLooseningItsDescriptor() {
        var input = floats(2, 3);
        var wider = floats(2, 4);
        var signatures = List.of(input, input, input, wider);
        var concat = new LayerState(PrecisionPolicy.FLOAT32).model(signatures.subList(0, 3),
                new PrimitiveBlockPlan("join", "Concat", Map.of("axis", "1"), List.of(new IndexOperation.Concat(1))));
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        state.add(concat);
        var block = new WiredPlan.Block("join", concat, List.of(new WiredPlan.Port(-1, 0),
                new WiredPlan.Port(-1, 1), new WiredPlan.Port(-1, 2)));
        var model = state.model(signatures, new WiredPlan("model", List.of(block), List.of(new WiredPlan.Port(0, 0)), state));
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        var use = revision.definition().children().getFirst().useId().orElseThrow();
        var source = revision.authoredSource().orElseThrow();
        var values = source.graph().inputs();
        var incompatible = new Anchor(List.of(), values.get(source.inputs().get(3).graphInputIndex()));
        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withOperand(use, 2, incompatible));
        assertTrue(failure.getMessage().contains("same logical descriptor"), failure::getMessage);

        var first = new Anchor(List.of(), values.get(source.inputs().getFirst().graphInputIndex()));
        var revised = revision.withOperand(use, 2, first).build(true).artifact();
        var expected = new LayerState(PrecisionPolicy.FLOAT32).model(signatures,
                (inputs, bindings, mode) -> ForwardResult.of(Tensor.concat(1, inputs.get(0), inputs.get(1), inputs.get(0))));
        assertEquals(ModelPreparation.inference(expected, expected.initialState()).program().inference(), revised.program().inference());
    }

    @Test void retypesAnUnrelatedSideInputWithoutChangingThePrimaryOpaqueResult() throws IOException {
        var input = floats(2, 12);
        var side = new TensorDescriptor(DataType.INT64, Shape.of(2, 12));
        var widerSide = side.withShape(Shape.of(2, 16));
        var model = Model.builder().inputExact(input).input("side", side).named("baked-primary-width")
                .then(value -> Tensor.scalar(ScalarValue.int64(value.descriptor().shape().dimension(1).staticSize().orElseThrow())))
                .build();
        var saved = roundTrip("opaque-with-side-port", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);

        var built = revision.withInputShapes(List.of(input.shape(), widerSide.shape())).build(true);
        var revised = built.model().orElseThrow();
        assertEquals(List.of(input, widerSide), revised.inputDescriptors());
        var result = revised.forward(List.of(Tensor.input(input), Tensor.input(widerSide)), ForwardMode.INFERENCE).output();
        var literal = assertInstanceOf(Operation.Full.class, result.provenance().orElseThrow().producer().operation());
        assertEquals(ScalarValue.int64(12), literal.value());

        var failure = assertThrows(IllegalArgumentException.class,
                () -> revision.withInputShapes(List.of(widerSide.shape(), side.shape())));
        assertTrue(failure.getMessage().contains("baked-primary-width"), failure::getMessage);
    }

    @Test void retypesAPositiveRepeatOnlyWhenEachBlockPreservesItsTuple() throws IOException {
        var step = Model.builder().inputExact(floats(2, 2)).named("transpose").permute(1, 0).build();
        var model = ControlFlow.repeat("square", 1, step);
        var saved = roundTrip("square-repeat", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);

        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withInputShapes(List.of(Shape.of(2, 3))));
        assertTrue(failure.getMessage().contains("preserve the Repeat tuple"), failure::getMessage);
        var wider = floats(3, 3);
        var built = revision.withInputShapes(List.of(wider.shape())).build(true);
        var block = built.artifact().program().source().orElseThrow().structure().children().getFirst();
        assertEquals(List.of(wider), block.layer().inputs());
        assertEquals(List.of(wider), block.layer().outputs());
        var result = built.model().orElseThrow().forward(List.of(Tensor.input(wider)), ForwardMode.INFERENCE).output();
        var permute = assertInstanceOf(IndexOperation.Permute.class, result.provenance().orElseThrow().producer().operation());
        assertEquals(List.of(1, 0), permute.axes());
    }

    @Test void changesScanTimeWhenTheStepRepeatsATupleWithScopedPorts() throws IOException {
        var slice = floats(12);
        var sequence = floats(3, 12);
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        var identity = state.model(List.of(slice, slice), new WiredPlan("identity", List.of(),
                List.of(new WiredPlan.Port(-1, 0), new WiredPlan.Port(-1, 1)), state));
        var step = ControlFlow.repeat("keep-tuple", 1, identity);
        var model = ControlFlow.scan("frames", step, 0, List.of(sequence, sequence), 0, false);
        var saved = roundTrip("scan-repeat-tuple", ModelPreparation.inference(model, model.initialState()));

        var longer = floats(4, 12);
        var built = ModelRevision.open(saved).withInputShapes(List.of(longer.shape(), longer.shape())).build(true);
        var edited = roundTrip("longer-scan-repeat-tuple", built.artifact());
        var sequences = List.of(new ValueType.Tensor(longer), new ValueType.Tensor(longer));
        assertEquals(sequences, edited.program().inputTypes());
        assertEquals(sequences, edited.program().outputTypes());
        var repeat = ModelRevision.open(edited).definition().children().getFirst();
        assertEquals(List.of(slice, slice), repeat.layer().inputs());
        assertEquals(List.of(slice, slice), repeat.layer().outputs());
    }

    @Test void refusesAnOpaqueScanStepThatBakedItsOwnSliceWidthIntoAConstant() throws IOException {
        var step = Model.builder().inputExact(floats(12)).named("baked-slice-width")
                .then(value -> Tensor.scalar(ScalarValue.int64(value.descriptor().shape().dimension(0).staticSize().orElseThrow())))
                .build();
        var model = ControlFlow.scan("frames", step, 0, List.of(floats(3, 12)), 0, false);
        var saved = roundTrip("opaque-scan", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);

        assertEquals(List.of(new ValueType.Tensor(new TensorDescriptor(DataType.INT64, Shape.of(4)))),
                revision.withInputShapes(List.of(Shape.of(4, 12))).build(true).artifact().program().outputTypes());
        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withInputShapes(List.of(Shape.of(3, 16))));
        assertTrue(failure.getMessage().contains("baked-slice-width"), failure::getMessage);
    }

    @Test void refusesAnOpaqueScanStepThatBakedTheShapeOfItsPredecessor() throws IOException {
        var step = Model.builder().inputExact(floats(2, 12)).named("transpose").permute(1, 0)
                .named("baked-transposed-width")
                .then(value -> Tensor.scalar(ScalarValue.int64(value.descriptor().shape().dimension(0).staticSize().orElseThrow())))
                .build();
        var model = ControlFlow.scan("frames", step, 0, List.of(floats(3, 2, 12)), 0, false);
        var saved = roundTrip("opaque-after-permute", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);

        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withInputShapes(List.of(Shape.of(3, 2, 16))));
        assertTrue(failure.getMessage().contains("baked-transposed-width"), failure::getMessage);
    }

    @Test void refusesAWiredCallbackWithoutAProvenInletAfterItsInputChanges() throws IOException {
        var input = floats(2, 12);
        var permute = Model.builder().inputExact(input).named("transpose").permute(1, 0).build();
        var callback = Model.builder().inputExact(floats(12, 2)).named("baked-wired-width")
                .then(value -> Tensor.scalar(ScalarValue.int64(value.descriptor().shape().dimension(0).staticSize().orElseThrow())))
                .build();
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        state.add(permute);
        state.add(callback);
        var transform = new WiredPlan.Block("transpose", permute, List.of(new WiredPlan.Port(-1, 0)));
        var opaque = new WiredPlan.Block("baked-wired-width", callback, List.of(new WiredPlan.Port(0, 0)));
        var model = state.model(List.of(input),
                new WiredPlan("wired", List.of(transform, opaque), List.of(new WiredPlan.Port(1, 0)), state));
        var saved = roundTrip("wired-opaque-after-permute", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);

        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withInputShapes(List.of(Shape.of(2, 16))));
        assertTrue(failure.getMessage().contains("baked-wired-width"), failure::getMessage);
    }

    @Test void changesTimeAfterLinearWithoutReinitializingItsState() {
        var step = Model.builder().inputExact(floats(8)).identity().build();
        var model = Model.builder().inputExact(floats(3, 12)).named("projection").linear(8).scan("frames", step).build();
        var saved = ModelPreparation.inference(model, model.initialState());
        var built = ModelRevision.open(saved).withInputShapes(List.of(Shape.of(4, 12))).build(true);

        assertEquals(List.of(new ValueType.Tensor(floats(4, 8))), built.artifact().program().outputTypes());
        assertTrue(built.initialized().isEmpty());
        assertEquals(-1L, saved.state().data(WEIGHT).mismatch(built.artifact().state().data(WEIGHT)));
    }

    @Test void changesCarryShapeAfterLinearWithoutReinitializingItsState() {
        var carry = floats(3, 8);
        var predicate = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        var condition = state.model(List.of(carry, predicate),
                new WiredPlan("condition", List.of(), List.of(new WiredPlan.Port(-1, 1)), state));
        var body = Model.builder().inputExact(carry).input("predicate", predicate).identity().build();
        var model = Model.builder().inputExact(floats(3, 12)).input("predicate", predicate)
                .named("projection").linear(8).whileLoop("loop", 1, condition, body, "predicate").build();
        var saved = ModelPreparation.inference(model, model.initialState());
        var built = ModelRevision.open(saved).withInputShapes(List.of(Shape.of(4, 12), Shape.scalar())).build(true);

        assertEquals(List.of(new ValueType.Tensor(floats(4, 8))), built.artifact().program().outputTypes());
        assertTrue(built.initialized().isEmpty());
    }

    @Test void retypesTheExplicitBoundariesOfAProjectedWhileTuple() throws IOException {
        var carry = new TensorDescriptor(DataType.BOOL, Shape.of(2));
        var wider = carry.withShape(Shape.of(3));
        var index = new TensorDescriptor(DataType.INT64, Shape.scalar());
        var condition = Model.builder().inputExact(carry).input("index", index)
                .named("predicate").gather("index", 0).build();
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        var body = state.model(List.of(carry, index),
                new WiredPlan("carry", List.of(), List.of(new WiredPlan.Port(-1, 0), new WiredPlan.Port(-1, 1)), state));
        var model = Model.builder().inputExact(carry).input("unchanged", wider).input("index", index)
                .named("entry").identity().whileLoop("loop", 2, condition, body, 0, "index").build();
        var saved = roundTrip("tuple-while", ModelPreparation.inference(model, model.initialState()));
        var revision = ModelRevision.open(saved);

        var edited = roundTrip("retyped-tuple-while", revision.withInputShapes(List.of(wider.shape(), wider.shape(), index.shape()))
                .build(true).artifact());
        var reopened = ModelRevision.open(edited);
        var priorLoop = revision.definition().children().getLast().children().stream()
                .filter(use -> use.layer().kind().equals("While")).findFirst().orElseThrow();
        var loop = reopened.definition().children().getLast().children().stream()
                .filter(use -> use.layer().kind().equals("While")).findFirst().orElseThrow();
        assertTrue(loop.anchor().isEmpty());
        assertEquals(priorLoop.useId(), loop.useId());
        var ports = List.of(wider, index);
        assertEquals(ports, loop.layer().inputs());
        assertEquals(ports, loop.layer().outputs());
        assertEquals(List.of(wider, wider, index), reopened.definition().layer().inputs());
        assertEquals(List.of(wider), reopened.definition().layer().outputs());
    }

    @Test void resizesALinearWeightBoundToAScanInvariant() throws IOException {
        var original = scanningLinear(12);
        var saved = roundTrip("scan-linear", ModelPreparation.inference(original, original.initialState()));
        var weight = "frames/step/" + WEIGHT;
        var bias = "frames/step/" + BIAS;
        var built = ModelRevision.open(saved).withInputShapes(List.of(Shape.of(3, 16))).build(true);
        var edited = roundTrip("wider-scan-linear", built.artifact());

        assertEquals(List.of(weight), built.initialized().stream().map(StateEntry::name).toList());
        assertEquals(List.of(bias), built.retained().stream().map(StateEntry::name).toList());
        assertEquals(floats(8, 16), edited.state().schema().entry(weight).descriptor());
        assertEquals(-1L, scanningLinear(16).initialState().data(weight).mismatch(edited.state().data(weight)));
        assertEquals(-1L, saved.state().data(bias).mismatch(edited.state().data(bias)));
        assertEquals(List.of(new ValueType.Tensor(floats(3, 8))), edited.program().outputTypes());
        var before = saved.program().source().orElseThrow();
        var after = edited.program().source().orElseThrow();
        assertEquals(before.stateSlots(), after.stateSlots());
        assertEquals(before.structure().children().getFirst().children().getFirst().useId(),
                after.structure().children().getFirst().children().getFirst().useId());
    }

    @Test void refusesDynamicTimeOnAnUnanchoredMultiOutputScanRoot() {
        var slice = floats(12);
        var projection = Model.builder().inputExact(slice).relu().build();
        var state = new LayerState(PrecisionPolicy.FLOAT32);
        state.add(projection);
        var input = new WiredPlan.Port(-1, 0);
        var block = new WiredPlan.Block("positive", projection, List.of(input));
        var step = state.model(List.of(slice),
                new WiredPlan("emit", List.of(block), List.of(input, new WiredPlan.Port(0, 0)), state));
        var model = ControlFlow.scan("frames", step, 0, List.of(floats(3, 12)), 0, false);
        var revision = ModelRevision.open(ModelPreparation.inference(model, model.initialState()));
        assertEquals(List.of(new ValueType.Tensor(floats(4, 12)), new ValueType.Tensor(floats(4, 12))),
                revision.withInputShapes(List.of(Shape.of(4, 12))).build(true).artifact().program().outputTypes());

        var time = Shape.ofDimensions(new DynamicDimension("time"), new StaticDimension(12));
        var failure = assertThrows(IllegalArgumentException.class, () -> revision.withInputShapes(List.of(time)));
        assertTrue(failure.getMessage().contains("scan requires a static time extent"), failure::getMessage);
    }

    private static Model scanningLinear(int width) {
        var step = Model.builder().inputExact(floats(width)).seed(SEED).named("projection").linear(8).build();
        return ControlFlow.scan("frames", step, 0, List.of(floats(3, width)), 0, false);
    }

    private static TensorDescriptor floats(long... dimensions) {
        return new TensorDescriptor(DataType.FLOAT32, Shape.of(dimensions));
    }

    private static Model linear(int width) {
        return Model.builder().inputExact(new TensorDescriptor(DataType.FLOAT32, batch(width)))
                .seed(SEED).named("projection").linear(8).build();
    }

    private static Shape batch(int width) {
        return Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(width));
    }

    private ModelArtifact roundTrip(String name, ModelArtifact artifact) throws IOException {
        var path = directory.resolve(name + ".synmodel");
        Artifacts.save(path, artifact);
        return Artifacts.load(path);
    }
}
