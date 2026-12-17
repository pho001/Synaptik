package io.github.pho001.synaptik.nn.layers.control;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.ForwardResult;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class NNControlLoopsTest {
    private static final TensorDescriptor SCALAR = descriptor(DataType.FLOAT32);
    private static final TensorDescriptor INTEGER = descriptor(DataType.INT32);

    @Test
    void whileSharesReadonlyConditionParametersAndRetainsModeStateBoundaries() {
        Tensor weight = Tensor.input(SCALAR);
        Model body = stateful(List.of(SCALAR, INTEGER, SCALAR), weight, (inputs, state, mode) ->
                new ForwardResult(List.of(inputs.get(0).add(state.get("weight")).add(state.get("readonly")),
                        inputs.get(1).add(ScalarValue.int32(1))), mode == ForwardMode.TRAINING
                        ? Map.of("moving", state.get("moving").add(ScalarValue.float32(1))) : Map.of()));
        Model condition = Model.define(PrecisionPolicy.FLOAT32, body.inputDescriptors(),
                new StateSchema(List.of(new StateEntry("limit", StateRole.PARAMETER, SCALAR))),
                Map.of("limit", weight), (inputs, state, mode) ->
                        ForwardResult.of(inputs.getFirst().lessThan(state.get("limit"))));
        Model loop = ControlFlow.whileLoop("loop", 2, condition, body);
        assertEquals(List.of(SCALAR, INTEGER), loop.outputDescriptors());
        assertEquals(3, loop.schema().entries().size());
        assertEquals(List.of("loop/body/weight"), loop.parameters());
        assertSame(weight, loop.stateInputs().get("loop/body/weight"));
        assertEquals(List.of("loop/body/weight"),
                loop.structure().children().getFirst().layer().stateNames());

        List<Tensor> inputs = ControlState.inputs(loop.inputDescriptors());
        ForwardResult training = loop.forward(inputs, ForwardMode.TRAINING);
        assertEquals(java.util.Set.of("loop/body/moving"), training.updates().keySet());
        ForwardResult inference = loop.forward(inputs, ForwardMode.INFERENCE);
        assertTrue(inference.updates().isEmpty());
    }


    private static void training(Model model) {
        model.forward(ControlState.inputs(model.inputDescriptors()), ForwardMode.TRAINING);
    }

    @Test
    void whileRejectsImpureConditionsAndParameterUpdatesWhenTrainingIsRequested() {
        Model identity = pure(List.of(SCALAR), (inputs, state, mode) -> ForwardResult.of(inputs));
        Model impureCondition = stateful(List.of(SCALAR), Tensor.input(SCALAR), (inputs, state, mode) ->
                new ForwardResult(List.of(Tensor.scalar(ScalarValue.bool(false))),
                        mode == ForwardMode.TRAINING ? Map.of("moving", state.get("moving")) : Map.of()));
        assertThrows(IllegalArgumentException.class,
                () -> training(ControlFlow.whileLoop("loop", 1, impureCondition, identity)));
        Model parameterMutation = stateful(List.of(SCALAR), Tensor.input(SCALAR), (inputs, state, mode) ->
                new ForwardResult(inputs, mode == ForwardMode.TRAINING
                        ? Map.of("weight", state.get("weight").add(ScalarValue.float32(1))) : Map.of()));
        assertThrows(IllegalArgumentException.class,
                () -> training(ControlFlow.whileLoop("loop", 1, predicate(identity), parameterMutation)));
        var authoredMutation = Model.builder().inputExact(SCALAR).then("invalid", parameterMutation).build();
        assertTrue(authoredMutation.source().isPresent());
        var loop = ControlFlow.whileLoop("loop", 1, predicate(identity), authoredMutation);
        var input = Tensor.input(SCALAR);
        assertEquals(SCALAR, loop.forward(input).descriptor());
        assertThrows(IllegalArgumentException.class, () -> training(loop));
    }

    @Test
    void whileRejectsNonScalarPredicatesAndNonInvariantCarryDescriptors() {
        Model body = pure(List.of(SCALAR), (inputs, state, mode) -> ForwardResult.of(inputs));
        Model vectorPredicate = pure(List.of(SCALAR), (inputs, state, mode) ->
                ForwardResult.of(Tensor.full(Shape.of(1), ScalarValue.bool(true))));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.whileLoop("loop", 1, vectorPredicate, body));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.whileLoop("loop", 0, predicate(body), body));
        Model changingCarry = pure(List.of(SCALAR), (inputs, state, mode) ->
                ForwardResult.of(inputs.getFirst().cast(DataType.FLOAT64)));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.whileLoop("loop", 1, predicate(changingCarry), changingCarry));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.whileLoop("bad//name", 1, predicate(body), body));
    }

    @Test
    void scanKeepsInferenceWhenItsJavaTrainingStepCannotBeRepresented() {
        var step = pure(List.of(SCALAR), (inputs, state, mode) -> {
            if (mode == ForwardMode.INFERENCE) return ForwardResult.of(inputs);
            var input = inputs.getFirst();
            var yes = Tensor.input(SCALAR);
            var no = Tensor.input(SCALAR);
            return ForwardResult.of(RuntimeControlOps.conditional(input.greaterThan(Tensor.scalar(ScalarValue.float32(0))),
                    inputs, FunctionBody.recomputing(List.of(yes), List.of(yes)),
                    FunctionBody.recomputing(List.of(no), List.of(no.neg()))));
        });
        var sequence = Tensor.input(descriptor(DataType.FLOAT32, 3));
        var scan = ControlFlow.scan("phase-specific", step, 0, List.of(sequence.descriptor()), 0, false);
        assertEquals(sequence.descriptor(), scan.forward(sequence).descriptor());
        assertThrows(IllegalArgumentException.class, () -> training(scan));
    }

    @Test
    void scanNormalizesNegativeTimeAxisAndReturnsTimeMajorEmissionsWithHiddenState() {
        TensorDescriptor vector = descriptor(DataType.FLOAT32, 2);
        Model step = stateful(List.of(SCALAR, vector, SCALAR), Tensor.input(SCALAR), (inputs, state, mode) -> {
            Tensor next = inputs.get(0).add(inputs.get(1).sum()).add(inputs.get(2)).add(state.get("weight"));
            return new ForwardResult(List.of(next, inputs.get(1).add(next)), mode == ForwardMode.TRAINING
                    ? Map.of("moving", state.get("moving").add(ScalarValue.float32(1))) : Map.of());
        });
        TensorDescriptor sequence = descriptor(DataType.FLOAT32, 2, 4);
        Model scan = ControlFlow.scan("scan", step, 1, List.of(sequence), -1, true);
        assertEquals(List.of(SCALAR, sequence, SCALAR), scan.inputDescriptors());
        assertEquals(List.of(SCALAR, descriptor(DataType.FLOAT32, 4, 2)), scan.outputDescriptors());
        ForwardResult training = scan.forward(ControlState.inputs(scan.inputDescriptors()), ForwardMode.TRAINING);
        assertEquals(java.util.Set.of("scan/step/moving"), training.updates().keySet());
        ForwardResult inference = scan.forward(ControlState.inputs(scan.inputDescriptors()), ForwardMode.INFERENCE);
        assertTrue(inference.updates().isEmpty());
        assertEquals("0", scan.structure().attributes().get("emissionAxis"));
    }

    @Test
    void scanAcceptsZeroTimeAndEmissionOnlySteps() {
        TensorDescriptor vector = descriptor(DataType.FLOAT32, 2);
        Model step = pure(List.of(vector), (inputs, state, mode) -> ForwardResult.of(inputs.getFirst().add(ScalarValue.float32(1))));
        Model scan = ControlFlow.scan("empty", step, 0, List.of(descriptor(DataType.FLOAT32, 0, 2)), 0, true);
        assertEquals(List.of(descriptor(DataType.FLOAT32, 0, 2)), scan.outputDescriptors());
    }


    @Test
    void scanPreservesTheLogicalElementFormatOfSlicesAndEmissions() {
        var slice = new TensorDescriptor(NarrowInteger.INT8, Shape.of(2));
        var step = Model.builder().inputExact(slice).identity().build();
        var emitted = slice.withShape(Shape.of(3, 2));
        for (int axis : List.of(0, 1)) {
            var sequence = axis == 0 ? emitted : slice.withShape(Shape.of(2, 3));
            var scan = ControlFlow.scan("logical", step, 0, List.of(sequence), axis, true);
            assertEquals(List.of(emitted), scan.outputDescriptors());
            assertEquals(emitted, scan.forward(Tensor.input(sequence)).descriptor());
            assertEquals(emitted, scan.source().orElseThrow().structure().layer().outputs().getFirst());

            var fluent = Model.builder().inputExact(sequence).scan("logical", step, 0, 1, axis, true, 0).build();
            assertEquals(emitted, fluent.forward(Tensor.input(sequence)).descriptor());
            assertEquals(emitted, fluent.source().orElseThrow().structure().layer().outputs().getFirst());
        }
    }

    @Test
    void scanValidatesSequenceCountsTimeExtentsSliceDescriptorsAndCarry() {
        Model step = pure(List.of(SCALAR, SCALAR, SCALAR), (inputs, state, mode) ->
                ForwardResult.of(List.of(inputs.getFirst(), inputs.get(1))));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.scan("scan", step, 1, List.of(), 0, false));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.scan("scan", step, 1,
                        List.of(descriptor(DataType.FLOAT32, 3), descriptor(DataType.FLOAT32, 4)), 0, false));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.scan("scan", step, 1, List.of(descriptor(DataType.FLOAT32, 3, 1)), 0, false));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.scan("scan", step, 1, List.of(SCALAR), 0, false));
        TensorDescriptor dynamic = new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(new DynamicDimension("time")));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.scan("scan", step, 1, List.of(dynamic), 0, false));
        Model changingCarry = pure(List.of(SCALAR, SCALAR), (inputs, state, mode) ->
                ForwardResult.of(inputs.getFirst().cast(DataType.FLOAT64)));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.scan("scan", changingCarry, 1, List.of(descriptor(DataType.FLOAT32, 3)), 0, false));
    }

    @Test
    void loopsRejectInvalidStateUpdateKeysAndDescriptorsWhenTrainingIsRequested() {
        for (String key : List.of("missing", "moving")) {
            Model invalid = stateful(List.of(SCALAR, SCALAR), Tensor.input(SCALAR), (inputs, state, mode) ->
                    new ForwardResult(List.of(inputs.getFirst()), mode == ForwardMode.TRAINING
                            ? Map.of(key, inputs.getFirst().cast(DataType.FLOAT64)) : Map.of()));
            assertThrows(IllegalArgumentException.class,
                    () -> training(ControlFlow.whileLoop("loop", 1, predicate(invalid), invalid)));
            assertThrows(IllegalArgumentException.class,
                    () -> training(ControlFlow.scan("scan", invalid, 1, List.of(descriptor(DataType.FLOAT32, 2)), 0, false)));
        }
    }

    @Test
    void scanRejectsTrainingParameterUpdatesAndMixedPrecisionChildren() {
        Model invalid = stateful(List.of(SCALAR, SCALAR), Tensor.input(SCALAR), (inputs, state, mode) ->
                new ForwardResult(List.of(inputs.getFirst()), mode == ForwardMode.TRAINING
                        ? Map.of("weight", state.get("weight")) : Map.of()));
        assertThrows(IllegalArgumentException.class,
                () -> training(ControlFlow.scan("scan", invalid, 1, List.of(descriptor(DataType.FLOAT32, 2)), 0, false)));
        Model body = pure(List.of(SCALAR), (inputs, state, mode) -> ForwardResult.of(inputs));
        Model condition = Model.define(PrecisionPolicy.FLOAT64, List.of(SCALAR), new StateSchema(List.of()),
                Map.of(), (inputs, state, mode) -> ForwardResult.of(Tensor.scalar(ScalarValue.bool(false))));
        assertThrows(IllegalArgumentException.class,
                () -> ControlFlow.whileLoop("loop", 1, condition, body));
    }


    @Test
    void scanNormalizesEachSequenceRankIndependentlyAndKeepsEveryEmission() {
        TensorDescriptor vector = descriptor(DataType.FLOAT32, 2);
        Model step = pure(List.of(SCALAR, SCALAR, vector, SCALAR), (inputs, state, mode) ->
                ForwardResult.of(List.of(inputs.get(0).add(inputs.get(1)).add(inputs.get(2).sum()).add(inputs.get(3)),
                        inputs.get(1), inputs.get(2))));
        Model scan = ControlFlow.scan("sequences", step, 1,
                List.of(descriptor(DataType.FLOAT32, 3), descriptor(DataType.FLOAT32, 2, 3)), -1, false);
        assertEquals(List.of(SCALAR, descriptor(DataType.FLOAT32, 3), descriptor(DataType.FLOAT32, 3, 2)),
                scan.outputDescriptors());
    }

    private static Model stateful(List<TensorDescriptor> inputs, Tensor weight, Model.Definition definition) {
        return Model.define(PrecisionPolicy.FLOAT32, inputs, new StateSchema(List.of(
                new StateEntry("weight", StateRole.PARAMETER, SCALAR),
                new StateEntry("moving", StateRole.BUFFER, SCALAR),
                new StateEntry("readonly", StateRole.BUFFER, SCALAR))),
                Map.of("weight", weight, "moving", Tensor.input(SCALAR), "readonly", Tensor.input(SCALAR)), definition);
    }

    private static Model pure(List<TensorDescriptor> inputs, Model.Definition definition) {
        return Model.define(PrecisionPolicy.FLOAT32, inputs, new StateSchema(List.of()), Map.of(), definition);
    }

    private static Model predicate(Model body) {
        return pure(body.inputDescriptors(), (inputs, state, mode) ->
                ForwardResult.of(Tensor.scalar(ScalarValue.bool(false))));
    }


    private static TensorDescriptor descriptor(DataType type, long... shape) {
        return new TensorDescriptor(type, Shape.of(shape));
    }
}
