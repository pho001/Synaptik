package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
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
import io.github.pho001.synaptik.nn.layers.control.Merging;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BiFunction;
import java.util.function.UnaryOperator;

import static org.junit.jupiter.api.Assertions.*;

class ModelSourceTest {
    private static final TensorDescriptor VECTOR = new TensorDescriptor(DataType.FLOAT32, Shape.of(4));
    private static final TensorDescriptor IDS = new TensorDescriptor(DataType.INT64, Shape.of(3));
    private static final TensorDescriptor FLAG = new TensorDescriptor(DataType.BOOL, Shape.scalar());
    private static final TensorDescriptor SCAN_SLICE = VECTOR.withShape(Shape.of(2));
    private static final TensorDescriptor SCAN_SAVED = new TensorDescriptor(NarrowInteger.INT8, Shape.scalar());

    @Test
    void rejectsRawScanWithMismatchedSequenceSlicesOrTimeDimensions() {
        var sequence = SCAN_SLICE.withShape(Shape.of(2, 2));
        var saved = SCAN_SAVED.withShape(Shape.of(2));
        assertThrows(IllegalArgumentException.class, () -> rawScanSource(sequence.withShape(Shape.of(2, 3)),
                saved, sequence, saved));
        assertThrows(IllegalArgumentException.class, () -> rawScanSource(sequence,
                saved.withShape(Shape.of(3)), sequence, saved));
    }

    @Test
    void rejectsRawScanWithMismatchedEmissionOrUnpublishedResidualHistory() {
        var sequence = SCAN_SLICE.withShape(Shape.of(2, 2));
        var saved = SCAN_SAVED.withShape(Shape.of(2));
        assertThrows(IllegalArgumentException.class, () -> rawScanSource(sequence, saved,
                sequence.withShape(Shape.of(2, 3)), saved));
        assertThrows(IllegalArgumentException.class, () -> rawScanSource(sequence, saved,
                sequence, saved.withShape(Shape.of(2, 1))));
        var plain = new TensorDescriptor(saved.dataType(), saved.shape());
        assertThrows(IllegalArgumentException.class, () -> rawScanSource(sequence, saved, sequence, plain));
        assertThrows(IllegalArgumentException.class, () -> rawScanSource(sequence, plain, sequence, saved));
    }

    @Test
    void checksRawScanBatchGeometryBeforeBinding() {
        var time = new StaticDimension(3);
        var batch = new DynamicDimension("B");
        var width = new StaticDimension(2);
        var invalid = SCAN_SLICE.withShape(Shape.ofDimensions(time, batch, batch));
        var saved = SCAN_SAVED.withShape(Shape.of(3));
        assertThrows(IllegalArgumentException.class, () -> rawScanSource(invalid, saved, invalid, saved,
                SCAN_SLICE.withShape(Shape.ofDimensions(batch, batch))));

        var valid = SCAN_SLICE.withShape(Shape.ofDimensions(time, batch, width));
        var source = rawScanSource(valid, saved, valid, saved, SCAN_SLICE.withShape(Shape.ofDimensions(batch, width)));
        var model = Model.fromSource(source, StateSnapshot.of(source.computation().schema(), Map.of()));
        var emitted = model.forward(List.of(Tensor.input(valid), Tensor.input(saved))).getFirst();
        assertEquals(valid, emitted.descriptor());
    }

    @Test
    void checksRawScanHistoryEvenWhenTheOuterGraphDoesNotConsumeIt() {
        var time = new StaticDimension(3);
        var batch = new DynamicDimension("B");
        var slice = SCAN_SLICE.withShape(Shape.ofDimensions(batch));
        var sequence = slice.withShape(Shape.ofDimensions(time, batch));
        var history = slice.withShape(Shape.ofDimensions(time, batch, batch));
        var privateValue = slice.withShape(Shape.ofDimensions(batch, batch));
        var first = new ValueId(0);
        var second = new ValueId(1);
        var residual = new ValueId(2);
        var full = new GraphOperation.Primitive(new Operation.Full(privateValue.shape(), ScalarValue.float32(0)));
        var step = new Graph(List.of(new GraphValue(first, slice), new GraphValue(second, SCAN_SAVED),
                new GraphValue(residual, privateValue)),
                List.of(new GraphNode(new NodeId(0), full, List.of(), List.of(residual))),
                List.of(first, second), List.of(first, residual));
        var body = new GraphRegion(step, List.of(first), List.of(residual));
        assertThrows(IllegalArgumentException.class,
                () -> rawScanSource(sequence, SCAN_SAVED.withShape(Shape.of(3)), sequence, history, body));
    }

    @Test
    void bindsRawScanWithZeroTime() {
        var sequence = SCAN_SLICE.withShape(Shape.of(0, 2));
        var saved = SCAN_SAVED.withShape(Shape.of(0));
        var source = rawScanSource(sequence, saved, sequence, saved);
        var model = Model.fromSource(source, StateSnapshot.of(source.computation().schema(), Map.of()));
        var emitted = model.forward(List.of(Tensor.input(sequence), Tensor.input(saved))).getFirst();
        assertEquals(sequence, emitted.descriptor());
    }

    @ParameterizedTest
    @ValueSource(strings = {"RNN", "GRU", "LSTM"})
    void recurrenceSeparatesLogicalInputRolesAndItsNamedResults(String family) {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2, 4));
        var state = input.withShape(Shape.of(2, 5));
        var lengthsPort = new TensorDescriptor(DataType.INT64, Shape.of(2));
        for (var lengths : SequenceLengths.values()) {
            for (var initial : RecurrentInitialState.values()) {
                var options = new RecurrentOptions(5, RecurrentDirection.REVERSE, initial, lengths);
                var builder = Model.builder().inputExact(input).named("encoder");
                switch (family) {
                    case "RNN" -> builder.rnn(options);
                    case "GRU" -> builder.gru(options);
                    case "LSTM" -> builder.lstm(options);
                    default -> throw new AssertionError(family);
                }
                var model = builder.finalHidden().build();
                var source = model.source().orElseThrow();
                var use = use(source, "encoder");
                var names = new ArrayList<>(List.of("input"));
                var inputs = new ArrayList<>(List.of(input));
                var roles = new ArrayList<>(List.of("data"));
                if (lengths == SequenceLengths.SHARED_INPUT) {
                    names.add("lengths");
                    inputs.add(lengthsPort);
                    roles.add("lengths");
                }
                if (initial == RecurrentInitialState.INPUT) {
                    names.add("encoder/initialHidden");
                    inputs.add(state);
                    roles.add("initialHidden");
                    if (family.equals("LSTM")) {
                        names.add("encoder/initialCell");
                        inputs.add(state);
                        roles.add("initialCell");
                    }
                }
                assertEquals(inputs, model.inputDescriptors());
                assertEquals(names, source.inputs().stream().map(Model.DataInput::name).toList());
                assertEquals(inputs, use.layer().inputs());

                var ports = new AuthoredPorts(source.graph());
                assertEquals(names.stream().map(name -> dataPort(source, name)).toList(), ports.inputs(use));
                for (int i = 0; i < roles.size(); i++) assertEquals(roles.get(i), AuthoredPorts.inputRole(use, i));
                assertEquals("sequence", use.attributes().get("outputRole"));
                assertEquals("REVERSE", use.attributes().get("direction"));
                assertEquals(List.of("inputWeight", "hiddenWeight", "bias"),
                        use.stateUses().stream().map(ModelStructure.StateUse::role).toList());
                assertEquals(1L, use.stateUses().stream().map(slot -> source.stateSlots().get(slot.slot()).ownerId()).distinct().count());
                assertEquals(family.equals("LSTM") ? List.of("finalHidden", "finalCell") : List.of("finalHidden"),
                        use.children().stream().map(child -> child.attributes().get("outputRole")).toList());
                var recurrence = ports.producer(use.anchor().orElseThrow().result());
                for (int i = 0; i < use.children().size(); i++) {
                    var terminal = use.children().get(i);
                    assertEquals(List.of(state), terminal.layer().outputs());
                    assertEquals(recurrence.outputs().get(i + 1), terminal.anchor().orElseThrow().result());
                    assertTrue(ports.inputs(terminal).isEmpty());
                }
                var selection = source.structure().children().getLast();
                assertEquals(List.of(recurrence.outputs().get(1)), ports.inputs(selection));
                assertEquals(List.of(selection.anchor().orElseThrow().result()), source.computation().graph().forwardOutputs());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(value = PrecisionPolicy.class, names = {"MIXED_FLOAT16", "MIXED_BFLOAT16"})
    void recurrentPortsDescribeExternalOperandsBeforeAutocast(PrecisionPolicy precision) {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2, 4));
        var state = input.withShape(Shape.of(2, 5));
        var options = new RecurrentOptions(5, RecurrentDirection.FORWARD, RecurrentInitialState.INPUT, SequenceLengths.FULL);
        var model = Model.builder().inputExact(input).precision(precision).named("encoder").lstm(options).finalHidden().build();
        var source = model.source().orElseThrow();
        var encoder = use(source, "encoder");
        var ports = new AuthoredPorts(source.graph());
        assertEquals(List.of(dataPort(source, "input"), dataPort(source, "encoder/initialHidden"),
                dataPort(source, "encoder/initialCell")), ports.inputs(encoder));
        assertEquals(List.of(input, state, state), encoder.layer().inputs());
        assertEquals(List.of(new TensorDescriptor(precision.computeType(), state.shape())), model.outputDescriptors());
    }

    @Test
    void mixedStackUsesOneLengthsInputBeforeAuxiliariesAndNamedInitialStates() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2, 4));
        var full = new RecurrentOptions(5, RecurrentDirection.FORWARD, RecurrentInitialState.INPUT, SequenceLengths.FULL);
        var shared = new RecurrentOptions(5, RecurrentDirection.FORWARD, RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT);
        var model = Model.builder().inputExact(input).input("mask", FLAG).input("score/initialHidden", FLAG)
                .named("encoder").rnn(shared).named("middle").gru(full).named("score").lstm(shared).build();
        var source = model.source().orElseThrow();
        assertEquals(List.of("input", "lengths", "mask", "score/initialHidden", "encoder/initialHidden",
                        "middle/initialHidden", "score/initialHidden/1", "score/initialCell"),
                source.inputs().stream().map(Model.DataInput::name).toList());
        var ports = new AuthoredPorts(source.graph());
        var encoder = use(source, "encoder");
        var middle = use(source, "middle");
        var score = use(source, "score");
        var lengths = dataPort(source, "lengths");
        assertEquals(List.of(dataPort(source, "input"), lengths, dataPort(source, "encoder/initialHidden")), ports.inputs(encoder));
        assertEquals(List.of(encoder.anchor().orElseThrow().result(), dataPort(source, "middle/initialHidden")), ports.inputs(middle));
        assertEquals(List.of(middle.anchor().orElseThrow().result(), lengths,
                dataPort(source, "score/initialHidden/1"), dataPort(source, "score/initialCell")), ports.inputs(score));
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void concatUsesAuthoredOperandsInOrderBeforeDropoutModeIsSelected(boolean dropoutFirst) {
        var builder = Model.builder().input(VECTOR).named("selected").gather("ids", 0)
                .input("ids", IDS).input("flag", FLAG);
        var fork = builder.fork("features");
        if (dropoutFirst) fork.branch("regularized", b -> b.named("drop").dropout(0));
        fork.branch("plain", ModelBuilder::identity);
        if (!dropoutFirst) fork.branch("regularized", b -> b.named("drop").dropout(0));
        var model = fork.concat(0).build();
        var source = model.source().orElseThrow();
        var plain = producer(source, "features/plain");
        var selected = producer(source, "selected");
        var regularized = producer(source, "features/regularized/drop");
        var concat = producer(source, "features/merge");
        assertInstanceOf(GraphOperation.Alias.class, plain.operation());
        assertEquals(selected.outputs(), plain.inputs());
        var conditional = assertInstanceOf(GraphOperation.If.class, regularized.operation());
        var fixed = conditional.whenTrue().graph().nodes().stream()
                .map(GraphNode::operation).filter(GraphOperation.Primitive.class::isInstance)
                .map(GraphOperation.Primitive.class::cast).map(GraphOperation.Primitive::operation)
                .filter(StructuredOperation.Dropout.class::isInstance).findFirst().orElseThrow();
        assertEquals(new StructuredOperation.Dropout(0), fixed);
        var mode = source.graph().inputs().get(source.modeInputIndex().orElseThrow());
        var flag = dataPort(source, "flag");
        assertNotEquals(flag, mode);
        assertEquals(FLAG, source.graph().value(flag).descriptor());
        assertEquals(mode, regularized.inputs().getFirst());
        assertEquals(selected.outputs().getFirst(), regularized.inputs().get(1));
        ValueId a = plain.outputs().getFirst(), b = regularized.outputs().getFirst();
        assertEquals(dropoutFirst ? List.of(b, a) : List.of(a, b), concat.inputs());

        String slot = "features/regularized/drop/rng";
        assertEquals(List.of(new ModelStructure.StateUse("rng", slot)), use(source, "features/regularized/drop").stateUses());
        var actual = List.of(Tensor.input(VECTOR), Tensor.input(IDS), Tensor.input(FLAG));
        var inference = model.forward(actual, ForwardMode.INFERENCE);
        var operands = inference.output().provenance().orElseThrow().producer().inputs();
        assertSame(operands.getFirst(), operands.getLast());
        assertTrue(inference.updates().isEmpty());
        var gathered = operands.getFirst().provenance().orElseThrow().producer();
        assertSame(actual.getFirst(), gathered.inputs().getFirst());
        assertSame(actual.get(1), gathered.inputs().get(1));
        var training = model.forward(actual, ForwardMode.TRAINING);
        var successor = training.updates().get(slot).provenance().orElseThrow();
        assertInstanceOf(StructuredOperation.Dropout.class, successor.producer().operation());
        assertSame(model.stateInputs().get(slot), successor.producer().inputs().getLast());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void identicalBranchValuesKeepIndependentUsesAndOrderedEdges(boolean reverse) {
        var fork = Model.builder().inputExact(VECTOR).fork("fork");
        fork.branch(reverse ? "b" : "a", ModelBuilder::identity)
                .branch(reverse ? "a" : "b", ModelBuilder::identity);
        var source = fork.concat(0).build().source().orElseThrow();
        var a = use(source, "fork/a");
        var b = use(source, "fork/b");
        assertNotEquals(a.useId().orElseThrow(), b.useId().orElseThrow());
        var first = producer(source, "fork/a");
        var second = producer(source, "fork/b");
        assertInstanceOf(GraphOperation.Alias.class, first.operation());
        assertInstanceOf(GraphOperation.Alias.class, second.operation());
        assertEquals(List.of(dataPort(source, "input")), first.inputs());
        assertEquals(first.inputs(), second.inputs());
        ValueId av = first.outputs().getFirst(), bv = second.outputs().getFirst();
        assertNotEquals(av, bv);
        assertEquals(reverse ? List.of(bv, av) : List.of(av, bv), producer(source, "fork/merge").inputs());
    }

    @Test
    void sequentialAliasesBindToTheExactCallerTensorAndDisconnectedUseIsNotDiscarded() {
        var model = Model.builder().inputExact(VECTOR).named("a").identity().named("b").identity().build();
        var input = Tensor.input(VECTOR).neg();
        assertSame(input, model.forward(input));
        assertSame(input, model.forward(List.of(input), Map.of(), ForwardMode.TRAINING).output());
        var source = model.source().orElseThrow();
        assertEquals(producer(source, "a").outputs(), producer(source, "b").inputs());

        var disconnected = Model.builder().inputExact(VECTOR).named("kept").identity()
                .named("constant").then(value -> Tensor.full(value.descriptor().shape(), ScalarValue.float32(0))).build();
        var graph = disconnected.source().orElseThrow();
        var kept = producer(graph, "kept");
        assertInstanceOf(GraphOperation.Alias.class, kept.operation());
        assertFalse(graph.graph().outputs().contains(kept.outputs().getFirst()));
        assertTrue(graph.graph().nodes().stream().noneMatch(node -> node.inputs().contains(kept.outputs().getFirst())));
    }

    @Test
    void lateExactIdsAndPrimaryPolicySurviveBuilderReuse() {
        var builder = Model.builder().input(VECTOR).named("pick").gather("ids", -1);
        var missing = assertThrows(IllegalArgumentException.class, builder::build);
        assertTrue(missing.getMessage().contains("ids"));
        var original = builder.input("ids", IDS).build();
        var source = original.source().orElseThrow();
        var firstUse = use(source, "pick").useId().orElseThrow();
        var gather = producer(source, "pick");
        assertEquals(new IndexOperation.Gather(-1), ((GraphOperation.Primitive) gather.operation()).operation());
        assertEquals(List.of(dataPort(source, "input"), dataPort(source, "ids")), gather.inputs());
        assertEquals(List.of(new Model.DataInput("input", 0, Model.InputPolicy.MODEL_PRECISION),
                new Model.DataInput("ids", 1, Model.InputPolicy.EXACT)), source.inputs());

        var widened = builder.precision(PrecisionPolicy.FLOAT64).input("unused", FLAG).identity().build();
        var wide = widened.source().orElseThrow();
        assertEquals(DataType.FLOAT64, wide.graph().value(producer(wide, "pick").inputs().getFirst()).descriptor().dataType());
        assertEquals(IDS, wide.graph().value(producer(wide, "pick").inputs().getLast()).descriptor());
        assertSame(source, original.source().orElseThrow());
        assertEquals(firstUse, use(source, "pick").useId().orElseThrow());
        assertEquals(PrecisionPolicy.FLOAT32, source.precision());
        assertEquals(DataType.FLOAT32, original.outputDescriptor().dataType());

        var exact = Model.builder().inputExact(VECTOR).precision(PrecisionPolicy.FLOAT64)
                .input("ids", IDS).named("pick").gather("ids", -1).build();
        var exactSource = exact.source().orElseThrow();
        assertEquals(Model.InputPolicy.EXACT, exactSource.inputs().getFirst().policy());
        assertEquals(dataPort(exactSource, "input"), producer(exactSource, "pick").inputs().getFirst());
        assertEquals(DataType.FLOAT32, exact.outputDescriptor().dataType());
    }

    @Test
    void gatherKeepsNamedIndicesWhenItsInferenceActivationAliasesThatPort() {
        var pair = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var phaseOutput = Model.define(PrecisionPolicy.FLOAT32, List.of(pair, pair), new StateSchema(List.of()),
                Map.of(), (inputs, state, mode) -> ForwardResult.of(
                        List.of(mode == ForwardMode.TRAINING ? inputs.getFirst() : inputs.getLast())));
        var model = Model.builder().inputExact(pair).then("phase", phaseOutput, "ids")
                .named("select").gather("ids", 0).input("ids", pair).build();
        var source = model.source().orElseThrow();
        var gather = producer(source, "select");
        assertEquals(use(source, "phase").anchor().orElseThrow().result(), gather.inputs().getFirst());
        assertEquals(dataPort(source, "ids"), gather.inputs().getLast());

        var x = Tensor.input(pair);
        var ids = Tensor.input(pair);
        var data = List.of(x, ids);
        var training = model.forward(data, ForwardMode.TRAINING).output().provenance().orElseThrow().producer();
        var inference = model.forward(data, ForwardMode.INFERENCE).output().provenance().orElseThrow().producer();
        assertSame(x, training.inputs().getFirst());
        assertSame(ids, training.inputs().getLast());
        assertSame(ids, inference.inputs().getFirst());
        assertSame(ids, inference.inputs().getLast());
    }

    @Test
    void authoredAffineKeepsAnExplicitWeightIndependentOfTheModeSelectedActivation() {
        var matrix = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
        var weight = Tensor.input(matrix);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, matrix)));
        var phaseOutput = Model.define(PrecisionPolicy.FLOAT32, List.of(matrix), schema, Map.of("weight", weight),
                (inputs, state, mode) -> ForwardResult.of(
                        List.of(mode == ForwardMode.TRAINING ? inputs.getFirst() : state.get("weight"))));
        var model = Model.builder().inputExact(matrix).then("phase", phaseOutput).named("projection").linear(weight).build();
        assertEquals(List.of(new ModelStructure.StateUse("weight", "phase/weight")),
                use(model.source().orElseThrow(), "projection").stateUses());

        var x = Tensor.input(matrix);
        var suppliedWeight = Tensor.input(matrix);
        var state = Map.of("phase/weight", suppliedWeight);
        var training = model.forward(List.of(x), state, ForwardMode.TRAINING).output().provenance().orElseThrow().producer();
        var inference = model.forward(List.of(x), state, ForwardMode.INFERENCE).output().provenance().orElseThrow().producer();
        assertSame(x, training.inputs().getFirst());
        assertSame(suppliedWeight, training.inputs().getLast().provenance().orElseThrow().producer().inputs().getFirst());
        assertSame(suppliedWeight, inference.inputs().getFirst());
    }

    @Test
    void suppliedLinearWeightCannotShareABufferInEitherDeclarationOrder() {
        var matrix = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
        var leaf = Tensor.input(matrix);
        var buffer = Model.define(PrecisionPolicy.FLOAT32, List.of(matrix),
                new StateSchema(List.of(new StateEntry("running", StateRole.BUFFER, matrix))),
                Map.of("running", leaf), (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().add(state.get("running"))));

        assertThrows(IllegalArgumentException.class, () ->
                Model.builder().inputExact(matrix).then("buffer", buffer).linear(leaf).build());
        assertThrows(IllegalArgumentException.class, () ->
                Model.builder().inputExact(matrix).linear(leaf).then("buffer", buffer).build());
    }

    @Test
    void portableOpaqueCallbackIsFrozenAndDoesNotHideEditableNeighbors() {
        var closed = new AtomicBoolean();
        var builder = Model.builder().input(DataType.FLOAT32, 2, 4).named("projection").linear(4)
                .named("activation").gelu().named("custom").then(value -> {
                    if (closed.get()) throw new AssertionError("must use the authored computation");
                    return value.neg();
                }).named("pick").gather("ids", 1).input("ids", IDS);
        var model = builder.fork("features").branch("a", ModelBuilder::identity)
                .branch("b", ModelBuilder::identity).concat(1).build();
        closed.set(true);
        var source = model.source().orElseThrow();
        var custom = use(source, "custom");
        assertEquals("Opaque", custom.layer().kind());
        assertTrue(custom.children().isEmpty());
        assertEquals(custom.anchor().orElseThrow().result(), producer(source, "pick").inputs().getFirst());
        var projection = use(source, "projection");
        assertEquals(List.of(new ModelStructure.StateUse("weight", "projection/weight"),
                new ModelStructure.StateUse("bias", "projection/bias")), projection.stateUses());
        assertEquals(source.stateSlots().get("projection/weight").ownerId(), source.stateSlots().get("projection/bias").ownerId());
        var activation = producer(source, "activation");
        assertEquals(new GraphOperation.Primitive(new ElementwiseOperation.Gelu()), activation.operation());
        assertEquals(List.of(projection.anchor().orElseThrow().result()), activation.inputs());
        assertInstanceOf(GraphOperation.Alias.class, producer(source, "features/a").operation());
        assertInstanceOf(IndexOperation.Concat.class,
                ((GraphOperation.Primitive) producer(source, "features/merge").operation()).operation());
        var data = Tensor.input(model.inputDescriptors().getFirst());
        var ids = Tensor.input(IDS);
        var inference = model.forward(List.of(data, ids)).getFirst();
        var concat = inference.provenance().orElseThrow().producer();
        var gather = concat.inputs().getFirst().provenance().orElseThrow().producer();
        assertSame(ids, gather.inputs().getLast());
        assertEquals(inference.descriptor(), model.forward(List.of(data, ids), ForwardMode.TRAINING).output().descriptor());
    }

    @Test
    void embeddingSharesOnlyTheSuppliedWeightAndKeepsEachBiasWithItsRealOwner() {
        var matrix = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
        var weight = Tensor.input(matrix);
        var firstBias = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var secondBias = Tensor.input(firstBias.descriptor());
        var first = Model.builder().inputExact(matrix).named("projection").linear(weight, firstBias).build();
        var second = Model.builder().inputExact(matrix).named("projection").linear(weight, secondBias).build();
        var model = Model.builder().inputExact(matrix).then("first", first).then("second", second)
                .named("no-bias").linear(2, false).build();
        var source = model.source().orElseThrow();
        String shared = "first/projection/weight";
        String biasA = "first/projection/bias";
        String biasB = "second/projection/bias";
        assertEquals(Set.of(shared, biasA, biasB, "no-bias/weight"), Set.copyOf(model.parameters()));
        assertEquals(List.of(new ModelStructure.StateUse("weight", shared), new ModelStructure.StateUse("bias", biasA)),
                use(source, "first/projection").stateUses());
        assertEquals(List.of(new ModelStructure.StateUse("weight", shared), new ModelStructure.StateUse("bias", biasB)),
                use(source, "second/projection").stateUses());
        assertEquals(List.of(new ModelStructure.StateUse("weight", "no-bias/weight")), use(source, "no-bias").stateUses());
        var slots = source.stateSlots();
        assertEquals("weight", slots.get(shared).localName());
        assertEquals("bias", slots.get(biasA).localName());
        assertEquals("bias", slots.get(biasB).localName());
        assertEquals(slots.get(shared).ownerId(), slots.get(biasA).ownerId());
        assertNotEquals(slots.get(shared).ownerId(), slots.get(biasB).ownerId());
        assertNotEquals(slots.get(shared).ownerId(), slots.get("no-bias/weight").ownerId());
        var data = Tensor.input(matrix);
        var forward = model.forward(data);
        var tail = forward.provenance().orElseThrow().producer().inputs().getFirst().provenance().orElseThrow().producer();
        var firstAdd = tail.inputs().getFirst().provenance().orElseThrow().producer()
                .inputs().getFirst().provenance().orElseThrow().producer();
        assertSame(model.stateInputs().get(biasA), firstAdd.inputs().getLast());
        assertSame(model.stateInputs().get(biasB), tail.inputs().getLast());
    }

    @Test
    void dropoutOwnersAreIndependentAndAnInitializerOverrideDoesNotChangeTheComputation() {
        var model = Model.builder().input(VECTOR).seed(41).named("one").dropout(.5)
                .named("two").dropout(0).build();
        var source = model.source().orElseThrow();
        var one = source.stateSlots().get("one/rng");
        var two = source.stateSlots().get("two/rng");
        assertNotEquals(one.ownerId(), two.ownerId());
        assertEquals("rng", one.localName());
        assertEquals("rng", two.localName());
        assertNotEquals(one.initialization().orElseThrow().seed(), two.initialization().orElseThrow().seed());
        var overridden = model.withInitialization("one/rng", model.initializations().get("one/rng").initializer(), 9)
                .source().orElseThrow();
        assertSame(source.computation(), overridden.computation());
        assertEquals(one.ownerId(), overridden.stateSlots().get("one/rng").ownerId());
        assertTrue(overridden.stateSlots().get("one/rng").initialization().isEmpty());
        assertEquals(two, overridden.stateSlots().get("two/rng"));
    }

    @Test
    void inspectionFollowsSourceWhenInitializersAndOptimizerOrderChange() {
        var matrix = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
        var model = Model.builder().inputExact(matrix).named("projection").linear(2).build();
        var original = model.source().orElseThrow();
        var order = model.trainableParameters().reversed();
        var revised = model.withInitialization("projection/weight", (entry, seed) -> {
            throw new AssertionError("Inspection must not initialize a revised slot");
        }, 42).withTrainableParameters(order);
        var source = revised.source().orElseThrow();

        assertSame(original.structure(), model.structure());
        assertSame(source.structure(), revised.structure());
        assertSame(source.structure(), revised.summary().structure());
        assertNotEquals(use(original, "projection").attributes(), use(source, "projection").attributes());
        assertEquals(order, source.trainableParameters());
        assertEquals(model.layers(), revised.layers());
        assertSame(original.computation(), source.computation());

        var reopened = Model.fromSource(source, model.initialState());
        assertSame(source.structure(), reopened.structure());
        assertEquals(order, reopened.trainableParameters());
        assertEquals(revised.layers(), reopened.layers());
    }

    @Test
    void reopeningNativeMergeAndRepeatRetainsFlatSummarySemantics() {
        var matrix = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2));
        var projection = Model.builder().inputExact(matrix).named("projection").linear(2).build();
        var merged = Merging.add("sum", List.of(new Merging.Branch("left", projection),
                new Merging.Branch("right", projection)));
        var reopened = Model.fromSource(merged.source().orElseThrow(), merged.initialState());
        assertEquals(List.of("sum/left/projection", "sum/right/projection", "sum/merge"),
                reopened.layers().stream().map(LayerInfo::name).toList());
        assertEquals(merged.layers(), reopened.layers());
        assertEquals(List.of(6L, 0L, 0L),
                reopened.summary().rows().stream().map(ModelSummary.Row::parameterCount).toList());

        var repeated = ControlFlow.repeat("repeat", 2, merged);
        var reopenedRepeat = Model.fromSource(repeated.source().orElseThrow(), repeated.initialState());
        assertEquals(repeated.layers(), reopenedRepeat.layers());
        assertEquals(List.of(reopenedRepeat.structure().layer()), reopenedRepeat.layers());
        assertEquals(List.of(6L), reopenedRepeat.summary().rows().stream().map(ModelSummary.Row::parameterCount).toList());
    }

    @Test
    void anEarlierOpaqueReferenceDoesNotOwnAnImportedDropoutSlot() {
        var dropout = Model.builder().inputExact(VECTOR).seed(41).named("drop").dropout(0).build();
        var rng = dropout.stateInputs().get("drop/rng");
        String name = "foreign/random";
        var schema = new StateSchema(List.of(new StateEntry(name, StateRole.RNG, rng.descriptor())));
        var model = Model.builder().inputExact(VECTOR)
                .named("observer").then(schema, Map.of(name, rng), (data, state) -> data)
                .then("first", dropout).then("second", dropout).build();
        var source = model.source().orElseThrow();
        assertEquals(schema, source.computation().schema());
        var slot = source.stateSlots().get(name);
        assertEquals("rng", slot.localName());
        assertEquals(new Model.InitializationRecipe.Rng(dropout.initializations().get("drop/rng").seed()),
                slot.initialization().orElseThrow());
        assertEquals(List.of(new ModelStructure.StateUse(name, name)), use(source, "observer").stateUses());
        for (String child : List.of("first", "second"))
            assertEquals(List.of(new ModelStructure.StateUse("rng", name)), use(source, child + "/drop").stateUses());

        var result = model.forward(Tensor.input(VECTOR), ForwardMode.TRAINING);
        var lastDraw = result.updates().get(name).provenance().orElseThrow().producer();
        var previousDraw = lastDraw.inputs().getLast().provenance().orElseThrow().producer();
        assertInstanceOf(StructuredOperation.Dropout.class, previousDraw.operation());
        assertSame(rng, previousDraw.inputs().getLast());
    }

    @Test
    void nestedOpaqueReferencesDoNotMaskAnOwnerWithoutAPortableInitializer() {
        var rngOwner = Model.builder().inputExact(VECTOR).named("drop").dropout(0).build();
        var rng = rngOwner.stateInputs().get("drop/rng");
        String reference = "foreign/random";
        var schema = new StateSchema(List.of(new StateEntry(reference, StateRole.RNG, rng.descriptor())));
        var observer = Model.builder().inputExact(VECTOR).named("observe")
                .then(schema, Map.of(reference, rng), (data, state) -> data).build();
        var nestedObserver = Model.builder().inputExact(VECTOR).then("inner", observer).build();
        var overriddenOwner = rngOwner.withInitialization("drop/rng", rngOwner.initializations().get("drop/rng").initializer(), 99);
        var nestedOwner = Model.builder().inputExact(VECTOR).then("inner", overriddenOwner).build();

        var model = Model.builder().inputExact(VECTOR).then("reference", nestedObserver)
                .then("owner", nestedOwner).build();
        var source = model.source().orElseThrow();
        String canonical = "reference/inner/" + reference;
        assertEquals(List.of(canonical), source.computation().schema().entries().stream().map(StateEntry::name).toList());
        var slot = source.stateSlots().get(canonical);
        assertEquals("rng", slot.localName());
        assertTrue(slot.initialization().isEmpty());
        assertEquals(99, model.initializations().get(canonical).seed());
        assertEquals(List.of(new ModelStructure.StateUse("rng", canonical)), use(source, "owner/inner/drop").stateUses());
        assertEquals(List.of(new ModelStructure.StateUse(reference, canonical)),
                use(source, "reference/inner/observe").stateUses());
    }

    @Test
    void anOpaqueChildCanCloseOverOneConstantInBothModes() {
        var constant = Tensor.scalar(ScalarValue.float32(3));
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), new StateSchema(List.of()), Map.of(),
                (inputs, state, mode) -> ForwardResult.of(List.of(inputs.getFirst().add(constant))));
        var model = Model.builder().inputExact(VECTOR).then("offset", child).named("select").gather("ids", 0)
                .input("ids", IDS).build();
        var source = model.source().orElseThrow();
        assertEquals(use(source, "offset").anchor().orElseThrow().result(), producer(source, "select").inputs().getFirst());
        var x = Tensor.input(VECTOR);
        for (var mode : ForwardMode.values()) {
            var output = model.forward(List.of(x, Tensor.input(IDS)), mode).output();
            var add = output.provenance().orElseThrow().producer().inputs().getFirst().provenance().orElseThrow().producer();
            assertSame(x, add.inputs().getFirst());
            assertEquals(constant.provenance().orElseThrow().producer().operation(),
                    add.inputs().getLast().provenance().orElseThrow().producer().operation());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void callerIdentityCanMatchAClosedLiteralOrIntermediate(boolean intermediate) {
        var constant = closedScalar(intermediate);
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(constant.descriptor()), new StateSchema(List.of()),
                Map.of(), (inputs, state, mode) -> {
                    var x = inputs.getFirst();
                    return ForwardResult.of(List.of(x == constant ? x.neg() : x.add(constant)));
                });
        var model = Model.builder().inputExact(constant.descriptor()).then("custom", child).build();
        assertTrue(model.source().isEmpty());

        var negation = model.forward(constant).provenance().orElseThrow().producer();
        assertSame(constant, negation.inputs().getFirst());
        assertEquals(constant.neg().provenance().orElseThrow().producer().operation(), negation.operation());
        var copy = closedScalar(intermediate);
        var addition = model.forward(copy).provenance().orElseThrow().producer();
        assertEquals(List.of(copy, constant), addition.inputs());
        assertEquals(copy.add(constant).provenance().orElseThrow().producer().operation(), addition.operation());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void javaFallbackKeepsBothEdgesWhenACallerPassesTheCapturedTensor(boolean intermediate) {
        var constant = closedScalar(intermediate);
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(constant.descriptor()), new StateSchema(List.of()),
                Map.of(), (inputs, state, mode) -> ForwardResult.of(List.of(inputs.getFirst().add(constant))));
        var model = Model.builder().inputExact(constant.descriptor()).then("custom", child).build();
        assertTrue(model.source().isEmpty());
        var shared = model.forward(constant).provenance().orElseThrow().producer();
        assertEquals(List.of(constant, constant), shared.inputs());
        var copy = closedScalar(intermediate);
        var separate = model.forward(copy).provenance().orElseThrow().producer();
        assertEquals(List.of(copy, constant), separate.inputs());
    }

    private static Tensor closedScalar(boolean intermediate) {
        var scalar = Tensor.scalar(ScalarValue.float32(3));
        return intermediate ? scalar.add(Tensor.scalar(ScalarValue.float32(1))) : scalar;
    }

    @Test
    void transformedExplicitChildKeepsTheParentsGatherEditable() {
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), new StateSchema(List.of()), Map.of(),
                (inputs, state, mode) -> ForwardResult.of(inputs)).then(Tensor::neg);
        var model = Model.builder().inputExact(VECTOR).then("custom", child).named("take").gather("ids", 0)
                .input("ids", IDS).build();
        var source = model.source().orElseThrow();
        var opaque = use(source, "custom");
        assertEquals("Opaque", opaque.layer().kind());
        assertEquals(opaque.anchor().orElseThrow().result(), producer(source, "take").inputs().getFirst());
        var input = Tensor.input(VECTOR);
        var ids = Tensor.input(IDS);
        var gather = model.forward(List.of(input, ids)).getFirst().provenance().orElseThrow().producer();
        var negation = gather.inputs().getFirst().provenance().orElseThrow().producer();
        assertSame(input, negation.inputs().getFirst());
        assertEquals(input.neg().provenance().orElseThrow().producer().operation(), negation.operation());
        assertSame(ids, gather.inputs().getLast());
    }

    @Test
    void detachedDeclarationLabelsDoNotAffectOpaqueCapture() {
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), new StateSchema(List.of()), Map.of(), Map.of(),
                (inputs, state, mode) -> ForwardResult.of(List.of(inputs.getFirst().neg())), boundary ->
                        new ModelStructure(new LayerInfo("labeled", "Negate", boundary.inputs(), boundary.outputs(),
                                boundary.stateNames()), List.of(), Map.of()));
        var model = Model.builder().inputExact(VECTOR).then("custom", child).named("skip").identity().build();
        var source = model.source().orElseThrow();
        assertEquals("Opaque", use(source, "custom").layer().kind());
        assertSame(source.structure(), model.structure());
        assertEquals(List.of(use(source, "custom").anchor().orElseThrow().result()), producer(source, "skip").inputs());
        var input = Tensor.input(VECTOR);
        var output = model.forward(input).provenance().orElseThrow().producer();
        assertSame(input, output.inputs().getFirst());
        assertEquals(input.neg().provenance().orElseThrow().producer().operation(), output.operation());
    }

    @Test
    void opaqueDeclaredStateTracksActualUpdatesAndTrainableSelection() {
        var buffer = Tensor.input(VECTOR);
        var gain = Tensor.input(VECTOR);
        var schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, VECTOR),
                new StateEntry("gain", StateRole.PARAMETER, VECTOR)));
        var closed = new AtomicBoolean();
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR, FLAG), schema,
                Map.of("buffer", buffer, "gain", gain),
                (inputs, state, mode) -> {
                    if (closed.get()) throw new AssertionError("closed Java definition");
                    var data = inputs.getFirst();
                    var output = Tensor.where(inputs.getLast(), state.get("buffer").mul(state.get("gain")), data);
                    return new ForwardResult(List.of(output),
                            mode == ForwardMode.TRAINING ? Map.of("buffer", data) : Map.of());
                });
        var model = Model.builder().inputExact(VECTOR).then("custom", child, "flag").input("flag", FLAG)
                .named("kept").identity().build();
        closed.set(true);
        var source = model.source().orElseThrow();
        var use = use(source, "custom");
        assertEquals("Opaque", use.layer().kind());
        assertTrue(use.stateUses().contains(new ModelStructure.StateUse("buffer", "custom/buffer")));
        assertTrue(use.stateUses().contains(new ModelStructure.StateUse("gain", "custom/gain")));
        assertTrue(source.stateSlots().get("custom/gain").trainable());
        var frozen = model.withTrainableParameters(List.of()).source().orElseThrow();
        assertFalse(frozen.stateSlots().get("custom/gain").trainable());
        assertEquals(source.stateSlots().get("custom/gain").ownerId(), frozen.stateSlots().get("custom/gain").ownerId());
        var input = Tensor.full(VECTOR.shape(), ScalarValue.float32(3));
        var actualBuffer = Tensor.full(VECTOR.shape(), ScalarValue.float32(5));
        var actualGain = Tensor.full(VECTOR.shape(), ScalarValue.float32(2));
        var state = Map.of("custom/buffer", actualBuffer, "custom/gain", actualGain);
        var flag = Tensor.input(FLAG);
        var data = List.of(input, flag);
        var training = model.forward(data, state, ForwardMode.TRAINING);
        assertSame(input, training.updates().get("custom/buffer"));
        var select = training.output().provenance().orElseThrow().producer().inputs();
        assertSame(flag, select.getFirst());
        assertSame(input, select.getLast());
        var scaled = select.get(1).provenance().orElseThrow().producer().inputs();
        assertEquals(List.of(actualBuffer, actualGain), scaled);
        assertTrue(model.forward(data, state, ForwardMode.INFERENCE).updates().isEmpty());
    }

    @Test
    void callbackThatBypassesItsActivationStillRunsThroughItsOriginalJavaDefinition() {
        var calls = new AtomicInteger();
        var model = Model.builder().inputExact(VECTOR).relu().named("needsJava").then(value -> {
            calls.incrementAndGet();
            // Inspects the immediately enclosing author's Java expression, not a declared data argument.
            return value.provenance().map(p -> p.producer().inputs().getFirst()).orElse(value);
        }).build();
        assertTrue(model.source().isEmpty());
        int afterBuild = calls.get();
        var input = Tensor.input(VECTOR);
        assertSame(input, model.forward(input));
        assertEquals(afterBuild + 1, calls.get());
    }

    @ParameterizedTest
    @ValueSource(strings = {"stateless", "stateful", "child"})
    void callbackTracesMustMatchTheOriginalComputationAtTheDeclaredBoundary(String form) {
        UnaryOperator<Tensor> callback = value -> value.provenance().isPresent() ? value.neg() : value;
        var empty = new StateSchema(List.of());
        var builder = Model.builder().inputExact(VECTOR).relu();
        var model = switch (form) {
            case "stateless" -> builder.then(callback).build();
            case "stateful" -> builder.then(empty, Map.of(), (value, state) -> callback.apply(value)).build();
            case "child" -> builder.then("custom", Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), empty, Map.of(),
                    (input, state, mode) -> ForwardResult.of(List.of(callback.apply(input.getFirst()))))).build();
            default -> throw new AssertionError(form);
        };
        assertTrue(model.source().isEmpty());
        var input = Tensor.input(VECTOR);
        var output = model.forward(input).provenance().orElseThrow().producer();
        assertEquals(input.neg().provenance().orElseThrow().producer().operation(), output.operation());
        var relu = output.inputs().getFirst().provenance().orElseThrow().producer();
        assertSame(input, relu.inputs().getFirst());
    }

    @Test
    void callbackProvenanceReadsOnAnExistingWorkerPreventCapture() throws Exception {
        try (var worker = Executors.newSingleThreadExecutor()) {
            worker.submit(() -> {}).get(5, TimeUnit.SECONDS);
            var model = Model.builder().inputExact(VECTOR).then(value -> {
                try {
                    return worker.submit(() -> value.provenance().isPresent()).get(5, TimeUnit.SECONDS)
                            ? value.neg() : value;
                } catch (InterruptedException interrupted) {
                    Thread.currentThread().interrupt();
                    throw new AssertionError(interrupted);
                } catch (ExecutionException | TimeoutException failure) {
                    throw new AssertionError(failure);
                }
            }).build();
            assertTrue(model.source().isEmpty());
            var x = Tensor.input(VECTOR);
            assertSame(x, model.forward(x));
            var expression = x.relu();
            var negation = model.forward(expression).provenance().orElseThrow().producer();
            assertSame(expression, negation.inputs().getFirst());
            assertEquals(x.neg().provenance().orElseThrow().producer().operation(), negation.operation());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void concurrentInspectionOfTheSharedStateDoesNotTaintPrivateCallbackCapture(boolean explicitChild) throws Exception {
        var weight = Tensor.input(VECTOR);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, VECTOR)));
        var tracing = new CountDownLatch(1);
        var read = new CountDownLatch(1);
        BiFunction<Tensor, Map<String, Tensor>, Tensor> callback = (value, state) -> {
            var active = state.get("weight");
            if (active != weight) {
                tracing.countDown();
                await(read);
            }
            return value.add(active);
        };
        try (var worker = Executors.newSingleThreadExecutor()) {
            var inspection = worker.submit(() -> {
                await(tracing);
                try {
                    assertTrue(weight.provenance().isEmpty());
                } finally {
                    read.countDown();
                }
            });
            var builder = Model.builder().inputExact(VECTOR);
            if (explicitChild) {
                var child = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), schema, Map.of("weight", weight),
                        (inputs, state, mode) -> ForwardResult.of(List.of(callback.apply(inputs.getFirst(), state))));
                builder.then("custom", child);
            } else {
                builder.named("custom").then(schema, Map.of("weight", weight), callback);
            }
            var model = builder.named("take").gather("ids", 0).input("ids", IDS).build();
            inspection.get(5, TimeUnit.SECONDS);
            var source = model.source().orElseThrow();
            assertEquals(use(source, "custom").anchor().orElseThrow().result(), producer(source, "take").inputs().getFirst());
        }
    }

    @Test
    void opaqueChildWorkersStillCannotInspectPrivateStateFormals() throws Exception {
        var weight = Tensor.input(VECTOR);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, VECTOR)));
        try (var worker = Executors.newSingleThreadExecutor()) {
            worker.submit(() -> {}).get(5, TimeUnit.SECONDS);
            var child = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), schema, Map.of("weight", weight),
                    (inputs, state, mode) -> {
                        try {
                            var value = inputs.getFirst();
                            boolean produced = worker.submit(() -> state.get("weight").provenance().isPresent())
                                    .get(5, TimeUnit.SECONDS);
                            return ForwardResult.of(List.of(produced ? value.neg() : value));
                        } catch (InterruptedException interrupted) {
                            Thread.currentThread().interrupt();
                            throw new AssertionError(interrupted);
                        } catch (ExecutionException | TimeoutException failure) {
                            throw new AssertionError(failure);
                        }
                    });
            var model = Model.builder().inputExact(VECTOR).then("custom", child).build();
            assertTrue(model.source().isEmpty());
            var input = Tensor.input(VECTOR);
            assertSame(input, model.forward(input));
        }
    }

    private static void await(CountDownLatch latch) {
        try {
            assertTrue(latch.await(5, TimeUnit.SECONDS), "timed out waiting for the concurrent capture fixture");
        } catch (InterruptedException interrupted) {
            Thread.currentThread().interrupt();
            throw new AssertionError(interrupted);
        }
    }

    @Test
    void callerAliasingAnOpaqueChildsPublicInputsPreservesJavaBehavior() {
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR, VECTOR), new StateSchema(List.of()), Map.of(),
                (inputs, state, mode) -> {
                    var first = inputs.getFirst();
                    return ForwardResult.of(List.of(first == inputs.getLast() ? first.neg() : first));
                });
        var model = Model.builder().inputExact(VECTOR).input("other", VECTOR).then("aliasSensitive", child, "other")
                .identity().build();
        assertTrue(model.source().isEmpty());
        var x = Tensor.input(VECTOR);
        var y = Tensor.input(VECTOR);
        assertSame(x, model.forward(List.of(x, y)).getFirst());
        var aliased = model.forward(List.of(x, x)).getFirst().provenance().orElseThrow().producer();
        assertSame(x, aliased.inputs().getFirst());
        assertEquals(x.neg().provenance().orElseThrow().producer().operation(), aliased.operation());
    }

    @Test
    void aCallbackCanObserveProvenanceOnlyForAnAliasedCaller() {
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR, VECTOR), new StateSchema(List.of()), Map.of(),
                (inputs, state, mode) -> {
                    var first = inputs.getFirst();
                    return ForwardResult.of(List.of(first == inputs.getLast() && first.provenance().isPresent()
                            ? first.neg() : first));
                });
        var model = Model.builder().inputExact(VECTOR).input("other", VECTOR)
                .then("aliasSensitive", child, "other").build();
        assertTrue(model.source().isEmpty());
        var x = Tensor.input(VECTOR);
        assertSame(x, model.forward(List.of(x, x)).getFirst());
        var produced = x.relu();
        var negation = model.forward(List.of(produced, produced)).getFirst().provenance().orElseThrow().producer();
        assertSame(produced, negation.inputs().getFirst());
        assertEquals(x.neg().provenance().orElseThrow().producer().operation(), negation.operation());
    }

    @Test
    void callerAliasChecksCoverMixedPartitionsAndAllowInsensitiveCallbacks() {
        var empty = new StateSchema(List.of());
        var signature = List.of(VECTOR, VECTOR, VECTOR);
        var sensitive = Model.define(PrecisionPolicy.FLOAT32, signature, empty, Map.of(), (inputs, state, mode) -> {
            var first = inputs.getFirst();
            return ForwardResult.of(List.of(first == inputs.getLast() && first != inputs.get(1) ? first.neg() : first));
        });
        var insensitive = Model.define(PrecisionPolicy.FLOAT32, signature, empty, Map.of(), (inputs, state, mode) ->
                ForwardResult.of(List.of(inputs.getFirst().add(inputs.get(1)).mul(inputs.getLast()))));
        var builder = Model.builder().inputExact(VECTOR).input("b", VECTOR).input("c", VECTOR);
        var fallback = builder.then("sensitive", sensitive, "b", "c").build();
        var portable = Model.builder().inputExact(VECTOR).input("b", VECTOR).input("c", VECTOR)
                .then("insensitive", insensitive, "b", "c").build();
        var x = Tensor.input(VECTOR);
        var y = Tensor.input(VECTOR);
        assertTrue(fallback.source().isEmpty());
        assertSame(x, fallback.forward(List.of(x, x, x)).getFirst());
        var aliased = fallback.forward(List.of(x, y, x)).getFirst().provenance().orElseThrow().producer();
        assertSame(x, aliased.inputs().getFirst());
        assertEquals(x.neg().provenance().orElseThrow().producer().operation(), aliased.operation());
        assertTrue(portable.source().isPresent());
        var multiplication = portable.forward(List.of(x, y, x)).getFirst().provenance().orElseThrow().producer();
        assertSame(x, multiplication.inputs().getLast());
        assertEquals(List.of(x, y), multiplication.inputs().getFirst().provenance().orElseThrow().producer().inputs());
    }

    @Test
    void aPublicCallerArgumentCanAliasACanonicalStateLeaf() {
        var buffer = Tensor.input(VECTOR);
        var schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, VECTOR)));
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), schema, Map.of("buffer", buffer),
                (inputs, state, mode) -> {
                    var value = inputs.getFirst();
                    return ForwardResult.of(List.of(value == state.get("buffer") ? value.neg() : value));
                });
        var model = Model.builder().inputExact(VECTOR).then("child", child).build();
        assertTrue(model.source().isEmpty());
        var x = Tensor.input(VECTOR);
        assertSame(x, model.forward(x));
        var negation = model.forward(buffer).provenance().orElseThrow().producer();
        assertSame(buffer, negation.inputs().getFirst());
        assertEquals(x.neg().provenance().orElseThrow().producer().operation(), negation.operation());
        assertSame(x, model.forward(List.of(x), Map.of("child/buffer", x), ForwardMode.INFERENCE).output());
    }

    @Test
    void tooManyCallerAliasPartitionsRetainJavaForward() {
        var signature = Collections.nCopies(6, VECTOR);
        var child = Model.define(PrecisionPolicy.FLOAT32, signature, new StateSchema(List.of()), Map.of(),
                (inputs, state, mode) -> ForwardResult.of(List.of(inputs.getFirst())));
        var builder = Model.builder().inputExact(VECTOR);
        var names = new String[]{"b", "c", "d", "e", "f"};
        for (String name : names) builder.input(name, VECTOR);
        var model = builder.then("wide", child, names).build();
        assertTrue(model.source().isEmpty());
        var input = Tensor.input(VECTOR);
        assertSame(input, model.forward(Collections.nCopies(6, input)).getFirst());
    }

    @ParameterizedTest
    @ValueSource(strings = {"stateless", "stateful", "child"})
    void firstCallbackCanObserveAProducedCallerArgument(String form) {
        UnaryOperator<Tensor> callback = value -> value.provenance().isPresent() ? value.neg() : value;
        var empty = new StateSchema(List.of());
        var builder = Model.builder().inputExact(VECTOR);
        var model = switch (form) {
            case "stateless" -> builder.then(callback).build();
            case "stateful" -> builder.then(empty, Map.of(), (value, state) -> callback.apply(value)).build();
            case "child" -> builder.then("custom", Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), empty, Map.of(),
                    (input, state, mode) -> ForwardResult.of(List.of(callback.apply(input.getFirst()))))).build();
            default -> throw new AssertionError(form);
        };
        assertTrue(model.source().isEmpty());
        var leaf = Tensor.input(VECTOR);
        assertSame(leaf, model.forward(leaf));
        var expression = leaf.relu();
        var negation = model.forward(expression).provenance().orElseThrow().producer();
        assertSame(expression, negation.inputs().getFirst());
        assertEquals(leaf.neg().provenance().orElseThrow().producer().operation(), negation.operation());
    }

    @ParameterizedTest
    @ValueSource(strings = {"stateless", "stateful", "child"})
    void callbackRecognizingOnlyNegationCannotAdvertiseSource(String form) {
        var input = Tensor.input(VECTOR);
        var negation = input.neg();
        var neg = negation.provenance().orElseThrow().producer().operation();
        UnaryOperator<Tensor> callback = value -> {
            try {
                if (value.provenance().filter(p -> p.producer().operation().equals(neg)).isPresent()) return value.neg();
            } catch (UnsupportedOperationException ignored) {
                // Capture must remain unavailable even if the callback handles a diagnostic.
            }
            return value;
        };
        var empty = new StateSchema(List.of());
        var builder = Model.builder().inputExact(VECTOR);
        var model = switch (form) {
            case "stateless" -> builder.then(callback).build();
            case "stateful" -> builder.then(empty, Map.of(), (value, state) -> callback.apply(value)).build();
            case "child" -> builder.then("custom", Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), empty, Map.of(),
                    (ports, state, mode) -> ForwardResult.of(List.of(callback.apply(ports.getFirst()))))).build();
            default -> throw new AssertionError(form);
        };
        assertTrue(model.source().isEmpty());
        assertSame(input, model.forward(input));
        var result = model.forward(negation).provenance().orElseThrow().producer();
        assertSame(negation, result.inputs().getFirst());
        assertEquals(neg, result.operation());
    }

    @Test
    void lexicalGraphValidationDoesNotCountAsCallbackProvenanceObservation() {
        var model = Model.builder().inputExact(VECTOR).then(value -> {
            var yes = Tensor.input(VECTOR);
            var no = Tensor.input(VECTOR);
            return If.apply(Tensor.scalar(ScalarValue.bool(true)), List.of(value),
                    FunctionBody.recomputing(List.of(yes), List.of(yes.neg())),
                    FunctionBody.recomputing(List.of(no), List.of(no))).getFirst();
        }).build();
        assertTrue(model.source().isPresent());
        var input = Tensor.input(VECTOR);
        var result = model.forward(input).provenance().orElseThrow().producer();
        assertSame(input, result.inputs().getFirst());
        assertEquals(input.neg().provenance().orElseThrow().producer().operation(), result.operation());
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void callbackCanObserveTheActualTrainingProducer(boolean stateful) {
        UnaryOperator<Tensor> callback = value -> value.provenance()
                .filter(p -> p.producer().operation() instanceof StructuredOperation.Dropout).isPresent()
                        ? value.neg() : value;
        var builder = Model.builder().inputExact(VECTOR).dropout(.5);
        var model = (stateful ? builder.then(new StateSchema(List.of()), Map.of(), (value, state) -> callback.apply(value))
                : builder.then(callback)).build();
        assertTrue(model.source().isEmpty());
        var input = Tensor.input(VECTOR);
        assertSame(input, model.forward(input));
        var negation = model.forward(input, ForwardMode.TRAINING).output().provenance().orElseThrow().producer();
        assertEquals(input.neg().provenance().orElseThrow().producer().operation(), negation.operation());
        assertInstanceOf(StructuredOperation.Dropout.class,
                negation.inputs().getFirst().provenance().orElseThrow().producer().operation());
    }

    @Test
    void callbackCanObserveTheProducerOfOnlyTheTrainingStateUpdate() {
        var dropout = Model.builder().inputExact(VECTOR).named("draw").dropout(.5).build();
        String name = "writer/draw/rng";
        var rng = dropout.stateInputs().get("draw/rng");
        var schema = new StateSchema(List.of(new StateEntry(name, StateRole.RNG, rng.descriptor())));
        var model = Model.builder().inputExact(VECTOR).then("writer", dropout)
                .then(schema, Map.of(name, rng), (data, state) -> state.get(name).provenance()
                        .filter(p -> p.producer().operation() instanceof StructuredOperation.Dropout).isPresent()
                                ? data.neg() : data).build();
        assertTrue(model.source().isEmpty());
        var input = Tensor.input(VECTOR);
        assertSame(input, model.forward(input));
        var training = model.forward(input, ForwardMode.TRAINING);
        var negation = training.output().provenance().orElseThrow().producer();
        assertEquals(input.neg().provenance().orElseThrow().producer().operation(), negation.operation());
        var stateUpdate = training.updates().get(name).provenance().orElseThrow().producer();
        assertSame(stateUpdate, negation.inputs().getFirst().provenance().orElseThrow().producer());
    }

    @Test
    void wholeTrainingForwardChecksAliasesEvenWithoutProvenanceObservation() {
        var buffer = Tensor.input(VECTOR);
        var schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, VECTOR)));
        var writer = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), schema, Map.of("buffer", buffer),
                (inputs, state, phase) -> new ForwardResult(inputs,
                        phase == ForwardMode.TRAINING ? Map.of("buffer", inputs.getFirst()) : Map.of()));
        var name = "writer/buffer";
        var parentSchema = new StateSchema(List.of(new StateEntry(name, StateRole.BUFFER, VECTOR)));
        var model = Model.builder().inputExact(VECTOR).then("writer", writer)
                .then(parentSchema, Map.of(name, buffer), (value, state) -> value == state.get(name) ? value.neg() : value)
                .build();
        assertTrue(model.source().isEmpty());
        var input = Tensor.input(VECTOR);
        assertSame(input, model.forward(input));
        var training = model.forward(input, ForwardMode.TRAINING);
        var negation = training.output().provenance().orElseThrow().producer();
        assertSame(input, training.updates().get(name));
        assertSame(input, negation.inputs().getFirst());
        assertEquals(input.neg().provenance().orElseThrow().producer().operation(), negation.operation());
    }

    @Test
    void opaqueStateCanBeAnInferenceAliasWithoutLosingAnIndependentTrainingArgument() {
        var buffer = Tensor.input(VECTOR);
        var schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, VECTOR)));
        var child = Model.define(PrecisionPolicy.FLOAT32, List.of(VECTOR), schema, Map.of("buffer", buffer),
                (inputs, state, mode) -> new ForwardResult(List.of(state.get("buffer")),
                        mode == ForwardMode.TRAINING ? Map.of("buffer", inputs.getFirst()) : Map.of()));
        var name = "writer/buffer";
        var parentSchema = new StateSchema(List.of(new StateEntry(name, StateRole.BUFFER, VECTOR)));
        var model = Model.builder().inputExact(VECTOR).then("writer", child)
                .then(parentSchema, Map.of(name, buffer), (value, state) -> value.sub(state.get(name))).build();
        assertTrue(model.source().isPresent());
        var x = Tensor.input(VECTOR);
        var old = Tensor.input(VECTOR);
        var training = model.forward(List.of(x), Map.of(name, old), ForwardMode.TRAINING);
        var operands = training.output().provenance().orElseThrow().producer().inputs();
        assertSame(old, operands.getFirst());
        assertSame(x, operands.getLast());
        assertSame(x, training.updates().get(name));
    }

    @Test
    void replaysACapturedDynamicIfWithoutCallingItsJavaDefinitionAgain() {
        var retired = new AtomicBoolean();
        var model = Model.builder().inputExact(VECTOR).named("runtimeBranch").then(x -> {
            assertFalse(retired.get(), "the authored forward must not re-enter Java construction");
            var yes = Tensor.input(VECTOR);
            var no = Tensor.input(VECTOR);
            return If.apply(x.sum().greaterThan(Tensor.scalar(ScalarValue.float32(0))), List.of(x),
                    FunctionBody.recomputing(List.of(yes), List.of(yes.neg())),
                    FunctionBody.recomputing(List.of(no), List.of(no))).getFirst();
        }).build();
        assertTrue(model.source().isPresent());
        retired.set(true);
        assertInstanceOf(StructuredOperation.If.class,
                model.forward(Tensor.input(VECTOR)).provenance().orElseThrow().producer().operation());
    }

    @Test
    void aCallbackCannotClaimAnotherUsesStateAsAnUndeclaredOpaqueCapture() {
        var weight = Tensor.input(VECTOR);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, VECTOR)));
        var model = Model.builder().inputExact(VECTOR)
                .named("owner").then(schema, Map.of("weight", weight), (value, state) -> value.add(state.get("weight")))
                .named("unbound").then(value -> value.mul(weight)).build();
        assertTrue(model.source().isEmpty());
        assertSame(weight, model.forward(Tensor.input(VECTOR)).provenance().orElseThrow().producer().inputs().getLast());
    }

    private static Model.Source rawScanSource(TensorDescriptor sequence, TensorDescriptor savedSequence,
                                              TensorDescriptor emission, TensorDescriptor history) {
        return rawScanSource(sequence, savedSequence, emission, history, SCAN_SLICE);
    }

    private static Model.Source rawScanSource(TensorDescriptor sequence, TensorDescriptor savedSequence,
                                              TensorDescriptor emission, TensorDescriptor history, TensorDescriptor slice) {
        var first = new ValueId(0);
        var second = new ValueId(1);
        var inputs = List.of(first, second);
        var step = new Graph(List.of(new GraphValue(first, slice), new GraphValue(second, SCAN_SAVED)),
                List.of(), inputs, inputs);
        var body = new GraphRegion(step, List.of(first), List.of(second));
        return rawScanSource(sequence, savedSequence, emission, history, body);
    }

    private static Model.Source rawScanSource(TensorDescriptor sequence, TensorDescriptor savedSequence,
                                              TensorDescriptor emission, TensorDescriptor history, GraphRegion body) {
        var first = new ValueId(0);
        var second = new ValueId(1);
        var inputs = List.of(first, second);
        var scan = new GraphOperation.Scan(body, 0, 2, 0, 1, false, false, 0, List.of(), Optional.empty());
        var emitted = new ValueId(2);
        var retained = new ValueId(3);
        var graph = new Graph(List.of(new GraphValue(first, sequence), new GraphValue(second, savedSequence),
                new GraphValue(emitted, emission), new GraphValue(retained, history)),
                List.of(new GraphNode(new NodeId(0), scan, inputs, List.of(emitted, retained))),
                inputs, List.of(emitted));
        var captured = new CapturedGraph(graph, List.of(emitted), List.of());
        var computation = new StatefulGraph(captured, new StateSchema(List.of()), List.of(), 1);
        var layer = new LayerInfo("scan", "Scan", List.of(sequence, savedSequence), List.of(emission), List.of());
        var structure = new ModelStructure(layer, List.of(), Map.of());
        return new Model.Source(computation, structure, PrecisionPolicy.FLOAT32,
                List.of(new Model.DataInput("sequence", 0, Model.InputPolicy.EXACT),
                        new Model.DataInput("saved", 1, Model.InputPolicy.EXACT)),
                List.of("emitted"), OptionalInt.empty(), Map.of());
    }

    private static ValueId dataPort(Model.Source source, String name) {
        int index = source.inputs().stream().filter(input -> input.name().equals(name)).findFirst().orElseThrow().graphInputIndex();
        return source.graph().inputs().get(index);
    }

    private static ModelStructure use(Model.Source source, String name) {
        var pending = new ArrayList<>(List.of(source.structure()));
        while (!pending.isEmpty()) {
            var next = pending.removeLast();
            if (next.layer().name().equals(name)) return next;
            pending.addAll(next.children());
        }
        throw new AssertionError("Missing authored use: " + name);
    }

    private static GraphNode producer(Model.Source source, String name) {
        var result = use(source, name).anchor().orElseThrow().result();
        return source.graph().nodes().stream().filter(node -> node.outputs().contains(result)).findFirst().orElseThrow();
    }
}
