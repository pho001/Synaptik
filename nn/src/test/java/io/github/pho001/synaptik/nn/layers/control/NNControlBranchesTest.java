package io.github.pho001.synaptik.nn.layers.control;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.UUID;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class NNControlBranchesTest {
    private static final TensorDescriptor VALUE = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());

    @Test void conditionalKeepsBothParameterSchemasAndModeUpdateBoundaries() {
        Tensor enabled = Tensor.input(BOOL);
        Model predicate = Model.define(PrecisionPolicy.FLOAT32, List.of(VALUE),
                new StateSchema(List.of(new StateEntry("enabled", StateRole.BUFFER, BOOL))),
                Map.of("enabled", enabled), (inputs, state, mode) -> ForwardResult.of(state.get("enabled")));
        Model model = ControlFlow.conditional("choice", predicate, accumulatingBlock(), accumulatingBlock());
        assertEquals(Set.of("choice/true/weight", "choice/false/weight"), Set.copyOf(model.parameters()));
        assertEquals(5, model.schema().entries().size());
        Tensor input = Tensor.input(VALUE);
        ForwardResult inference = model.forward(input, ForwardMode.INFERENCE);
        assertTrue(inference.updates().isEmpty());

        ForwardResult training = model.forward(input, ForwardMode.TRAINING);
        assertEquals(Set.of("choice/true/buffer", "choice/false/buffer"), training.updates().keySet());
    }

    @Test void conditionalTiesTheSameModelIdentityAcrossBranches() {
        Model block = accumulatingBlock();
        Model model = ControlFlow.conditional("choice", predicate(), block, block);
        assertEquals(2, model.schema().entries().size());
        assertEquals(1, model.parameters().size());
        assertSame(block.stateInputs().get("weight"), model.stateInputs().get("choice/true/weight"));
        assertEquals(Set.of("choice/true/buffer"),
                model.forward(Tensor.input(VALUE), ForwardMode.TRAINING).updates().keySet());
    }

    @Test void conditionalIsolatesCapturedConstantsAndBindsBothBranchesToTheSuppliedState() {
        Tensor constant = Tensor.full(VALUE.shape(), ScalarValue.float32(2));
        var buffer = new StateEntry("buffer", StateRole.BUFFER, VALUE);
        Model branch = Model.define(PrecisionPolicy.FLOAT32, List.of(VALUE), new StateSchema(List.of(buffer)),
                Map.of("buffer", Tensor.input(VALUE)), (inputs, state, mode) ->
                        ForwardResult.of(List.of(state.get("buffer").add(constant), constant)));
        Model choice = ControlFlow.conditional("choice", predicate(), branch, branch);

        // Supply the captured constant as state too: only its occurrence inside each body is copied.
        var result = choice.forward(List.of(Tensor.input(VALUE)),
                Map.of("choice/true/buffer", constant), ForwardMode.INFERENCE);
        var producer = result.outputs().getFirst().provenance().orElseThrow().producer();
        var conditional = assertInstanceOf(StructuredOperation.If.class, producer.operation());
        assertEquals(3, producer.inputs().size()); // predicate, model input, shared buffer
        assertSame(constant, producer.inputs().get(2));
        assertNotSame(conditional.whenTrue().outputs().get(1), conditional.whenFalse().outputs().get(1));
        for (var body : List.of(conditional.whenTrue(), conditional.whenFalse())) {
            var local = body.outputs().get(1);
            assertNotSame(constant, local);
            assertEquals(constant.provenance().orElseThrow().producer().operation(),
                    local.provenance().orElseThrow().producer().operation());
            var sum = body.outputs().getFirst().provenance().orElseThrow().producer();
            assertSame(body.formals().get(1), sum.inputs().getFirst());
            assertSame(local, sum.inputs().get(1));
        }
    }

    @Test void predicatesAreScalarBooleanAndReadOnlyInBothModes() {
        Model block = accumulatingBlock();
        Tensor buffer = Tensor.input(VALUE);
        Model impure = Model.define(PrecisionPolicy.FLOAT32, List.of(VALUE),
                new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, VALUE))),
                Map.of("buffer", buffer), (inputs, state, mode) -> new ForwardResult(
                        List.of(Tensor.scalar(ScalarValue.bool(true))), mode == ForwardMode.TRAINING
                        ? Map.of("buffer", state.get("buffer").neg()) : Map.of()));
        assertThrows(IllegalArgumentException.class, () -> training(ControlFlow.conditional("choice", impure, block, block)));
        for (Tensor invalid : List.of(Tensor.scalar(ScalarValue.float32(1)),
                Tensor.scalar(ScalarValue.bool(true)).reshape(1))) {
            Model wrongType = stateless(List.of(VALUE), (inputs, state, mode) -> ForwardResult.of(invalid));
            assertThrows(IllegalArgumentException.class,
                    () -> ControlFlow.conditional("choice", wrongType, block, block));
        }
        Model multiple = stateless(List.of(VALUE), (inputs, state, mode) -> ForwardResult.of(
                List.of(Tensor.scalar(ScalarValue.bool(true)), Tensor.scalar(ScalarValue.bool(false)))));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.conditional("choice", multiple, block, block));
    }

    @Test void incompatibleBranchAndRepeatContractsFailAtConstruction() {
        Model block = accumulatingBlock();
        Model scalar = stateless(List.of(VALUE), (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().sum()));
        assertThrows(IllegalArgumentException.class, () -> ControlFlow.conditional("choice", predicate(), block, scalar));
        assertThrows(IllegalArgumentException.class, () -> ControlFlow.repeat("repeat", 1, scalar));
        assertThrows(IllegalArgumentException.class, () -> ControlFlow.repeat("repeat", -1, block));
        assertThrows(IllegalArgumentException.class, () -> ControlFlow.repeat("repeat", 0, i -> block));
        assertThrows(IllegalArgumentException.class, () -> ControlFlow.repeat("", 1, block));
        Model wrongPrecision = Model.define(PrecisionPolicy.FLOAT64, List.of(VALUE),
                new StateSchema(List.of()), Map.of(), (inputs, state, mode) -> ForwardResult.of(inputs));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.repeat("repeat", 2, i -> i == 0 ? block : wrongPrecision));
        Model wrongInputs = stateless(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(3))),
                (inputs, state, mode) -> ForwardResult.of(inputs));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.repeat("repeat", 2, i -> i == 0 ? block : wrongInputs));
    }


    @Test void repeatFactoriesRunExactlyOncePerIndexAndSeparateFreshModelState() {
        var indices = new ArrayList<Integer>();
        Model model = ControlFlow.repeat("repeat", 3, i -> {
            indices.add(i);
            return accumulatingBlock();
        });
        assertEquals(List.of(0, 1, 2), indices);
        assertEquals(List.of("repeat/0/weight", "repeat/1/weight", "repeat/2/weight"), model.parameters());
        assertEquals(6, model.schema().entries().size());
        assertNotSame(model.stateInputs().get("repeat/0/weight"), model.stateInputs().get("repeat/1/weight"));
        Tensor input = Tensor.input(VALUE);
        model.forward(input, ForwardMode.INFERENCE);
        assertEquals(3, model.forward(input, ForwardMode.TRAINING).updates().size());
        assertEquals(List.of(0, 1, 2), indices);
        Model shared = accumulatingBlock();
        Model explicitlyTied = ControlFlow.repeat("repeat", 3, i -> shared);
        assertEquals(2, explicitlyTied.schema().entries().size());
    }

    @Test void zeroRepeatIsAnEmptyStateIdentityAndTupleRepeatKeepsEveryPort() {
        Model zero = ControlFlow.repeat("zero", 0, accumulatingBlock());
        Tensor input = Tensor.input(VALUE);
        assertTrue(zero.schema().entries().isEmpty());
        assertTrue(zero.structure().children().isEmpty());
        for (ForwardMode mode : ForwardMode.values()) {
            assertSame(input, zero.forward(input, mode).output());
            assertTrue(zero.forward(input, mode).updates().isEmpty());
        }
        Model swap = stateless(List.of(VALUE, VALUE), (inputs, state, mode) ->
                ForwardResult.of(List.of(inputs.get(1), inputs.getFirst())));
        Tensor other = Tensor.input(VALUE);
        Model tuple = ControlFlow.repeat("tuple", 3, swap);
        assertEquals(List.of(other, input), tuple.forward(List.of(input, other), ForwardMode.TRAINING).outputs());
    }

    @Test void zeroSharedRepeatSelectsAnInputWithoutCallingTheGeometryAwareFactory() {
        var inputs = List.of(Tensor.input(VALUE), Tensor.input(VALUE));
        for (int selected : List.of(0, 1)) {
            var model = tupleBuilder().repeat("r", 0, true, (descriptors, index) -> {
                throw new AssertionError("zero shared repeat must not construct a block");
            }, selected, "side").build();
            assertTrue(model.schema().entries().isEmpty());
            assertSame(inputs.get(selected), model.forward(inputs, ForwardMode.TRAINING).output());
            var projection = model.source().orElseThrow().structure().children().getFirst();
            assertEquals(Integer.toString(selected), projection.attributes().get("outputIndex"));
            assertEquals(List.of("r/output/0", "r/output/1"), projection.children().getFirst().children().stream()
                    .map(port -> port.layer().name()).toList());
        }
    }

    @Test void fluentRepeatSelectsAfterTheLastIterationAndKeepsTheBufferUpdate() {
        var buffer = new StateEntry("seen", StateRole.BUFFER, VALUE);
        var swap = Model.define(PrecisionPolicy.FLOAT32, List.of(VALUE, VALUE), new StateSchema(List.of(buffer)),
                Map.of("seen", Tensor.input(VALUE)), (values, state, mode) -> new ForwardResult(
                        List.of(values.getLast(), values.getFirst()),
                        mode == ForwardMode.TRAINING ? Map.of("seen", values.getLast()) : Map.of()));
        var inputs = List.of(Tensor.input(VALUE), Tensor.input(VALUE));
        for (int count : List.of(1, 2)) {
            for (int port : List.of(0, 1)) {
                var models = List.of(
                        tupleBuilder().repeat("r", count, swap, port, "side").build(),
                        tupleBuilder().repeat("r", count, i -> swap, port, "side").build(),
                        tupleBuilder().repeat("r", count, true, (ports, i) -> swap, port, "side").build(),
                        tupleBuilder().repeat("r", count, false, (ports, i) -> swap, port, "side").build());
                for (Model model : models) {
                    var result = model.forward(inputs, ForwardMode.TRAINING);
                    assertSame(inputs.get(count == 1 ? 1 - port : port), result.output());
                    assertEquals(Map.of("r/0/seen", count == 1 ? inputs.getLast() : inputs.getFirst()), result.updates());
                }
            }
        }
    }

    @Test void fluentRepeatRequiresAValidExplicitPortForTupleOutputs() {
        var tuple = stateless(List.of(VALUE, VALUE), (values, state, mode) -> ForwardResult.of(values));
        assertThrows(IllegalArgumentException.class, () -> tupleBuilder().repeat("r", 1, tuple, "side").build());
        assertThrows(IllegalArgumentException.class, () -> tupleBuilder().repeat("r", 1, i -> tuple, "side").build());
        assertThrows(IllegalArgumentException.class, () -> tupleBuilder().repeat("r", 1, true, (ds, i) -> tuple, "side").build());
        for (int invalid : List.of(-1, 2)) {
            assertThrows(IllegalArgumentException.class, () -> tupleBuilder().repeat("r", 1, tuple, invalid, "side").build());
            assertThrows(IllegalArgumentException.class, () -> tupleBuilder().repeat("r", 1, i -> tuple, invalid, "side").build());
            assertThrows(IllegalArgumentException.class,
                    () -> tupleBuilder().repeat("r", 1, true, (ds, i) -> tuple, invalid, "side").build());
        }
    }

    private static ModelBuilder tupleBuilder() {
        return Model.builder().input(VALUE).input("side", VALUE);
    }

    @Test void parameterWritesAreRejectedEvenWhenOnlyPublishedDuringTraining() {
        Tensor weight = Tensor.input(VALUE);
        Model invalid = Model.define(PrecisionPolicy.FLOAT32, List.of(VALUE),
                new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, VALUE))),
                Map.of("weight", weight), (inputs, state, mode) -> new ForwardResult(inputs,
                        mode == ForwardMode.TRAINING ? Map.of("weight", state.get("weight").neg()) : Map.of()));
        assertThrows(IllegalArgumentException.class, () -> training(ControlFlow.repeat("repeat", 1, invalid)));
        var authored = Model.builder().inputExact(VALUE).then("writer", invalid).build();
        assertTrue(authored.source().isPresent());
        var repeated = ControlFlow.repeat("authored", 2, authored);
        var value = Tensor.input(VALUE);
        assertSame(value, repeated.forward(value));
        assertThrows(IllegalArgumentException.class, () -> training(repeated));
        assertThrows(IllegalArgumentException.class,
                () -> training(ControlFlow.conditional("choice", predicate(), invalid, accumulatingBlock())));
    }


    @Test void infersThroughARepeatWithASymbolicallyShapedUnusedStatePublication() {
        var data = VALUE.withShape(Shape.ofDimensions(new DynamicDimension("extent")));
        var value = Tensor.input(data);
        var buffer = Tensor.input(VALUE);
        var schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, VALUE)));
        var capture = GraphCapture.capture(CaptureRequest.forward(List.of(value, value)).withInputs(List.of(value, buffer)));
        var graph = new StatefulGraph(capture, schema, List.of(new StateBinding(1, OptionalInt.of(1))), 1);
        var layer = new LayerInfo("body", "Sequential", List.of(data), List.of(data), List.of("buffer"));
        var source = new Model.Source(graph, new ModelStructure(layer, List.of(), Map.of()), PrecisionPolicy.FLOAT32,
                List.of(new Model.DataInput("data", 0, Model.InputPolicy.EXACT)), List.of("output"), OptionalInt.empty(),
                Map.of("buffer", new Model.StateSlot(UUID.randomUUID(), "buffer", false, Optional.empty())));
        var block = Model.fromSource(source, StateSnapshot.of(schema, Map.of("buffer", new byte[2 * Float.BYTES])));
        var repeat = ControlFlow.repeat("repeat", 2, block);
        assertSame(value, repeat.forward(value));
    }

    @Test void transformsAnAuthoredStatefulRepeatWithTheEnclosingStateBindings() {
        var repeated = ControlFlow.repeat("repeat", 2, accumulatingBlock());
        assertTrue(repeated.source().isPresent());
        var transformed = repeated.then(Tensor::neg);
        var parent = Model.builder().inputExact(VALUE).then("scoped", transformed).build();
        var value = Tensor.input(VALUE);
        var forward = parent.forward(value, ForwardMode.TRAINING);
        var weight = parent.stateInputs().get("scoped/repeat/0/weight");
        assertTrue(parent.source().isPresent());
        assertNotNull(forward.output().sum().backward().get(weight));
        assertEquals(Set.of("scoped/repeat/0/buffer"), forward.updates().keySet());
    }

    private static void training(Model model) {
        model.forward(ControlState.inputs(model.inputDescriptors()), ForwardMode.TRAINING);
    }

    private static Model predicate() {
        return stateless(List.of(VALUE), (inputs, state, mode) ->
                ForwardResult.of(inputs.getFirst().sum().greaterThan(Tensor.scalar(ScalarValue.float32(0)))));
    }

    private static Model stateless(List<TensorDescriptor> inputs, Model.Definition definition) {
        return Model.define(PrecisionPolicy.FLOAT32, inputs, new StateSchema(List.of()), Map.of(), definition);
    }

    private static Model accumulatingBlock() {
        Tensor weight = Tensor.input(VALUE);
        Tensor buffer = Tensor.input(VALUE);
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, VALUE),
                new StateEntry("buffer", StateRole.BUFFER, VALUE)));
        Model.Initialization cold = new Model.Initialization((entry, seed) -> {
            throw new AssertionError("Control construction must not initialize state");
        }, 0);
        return Model.define(PrecisionPolicy.FLOAT32, List.of(VALUE), schema,
                Map.of("weight", weight, "buffer", buffer), Map.of("weight", cold, "buffer", cold),
                (inputs, state, mode) -> new ForwardResult(List.of(inputs.getFirst().add(state.get("weight"))),
                        mode == ForwardMode.TRAINING
                                ? Map.of("buffer", state.get("buffer").add(inputs.getFirst())) : Map.of()));
    }
}
