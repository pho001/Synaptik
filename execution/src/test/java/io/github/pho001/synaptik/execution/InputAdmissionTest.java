package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.TrainingProgram;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.specialization.ShapeBindings;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.trace.TraceContext;
import io.github.pho001.synaptik.trace.TraceEvent;
import io.github.pho001.synaptik.trace.TracePhase;
import io.github.pho001.synaptik.training.GradientMode;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;

import static io.github.pho001.synaptik.execution.Execution.InputIssue;
import static io.github.pho001.synaptik.execution.Execution.InputMismatch;
import static io.github.pho001.synaptik.execution.Execution.Phase;
import static org.junit.jupiter.api.Assertions.*;

class InputAdmissionTest {
    private static final StateSchema EMPTY = new StateSchema(List.of());
    @TempDir Path directory;

    @Test void phaseBindingUsesSeparateTargetsAndDoesNotExposeTheAccumulationControl() {
        var n = new DynamicDimension("batch");
        var feature = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n));
        var other = Tensor.input(feature.descriptor());
        var target = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(DimensionExpressions.multiply(n, 2)));
        var weight = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var model = new StateSchema(List.of(new StateEntry("w", StateRole.PARAMETER, weight.descriptor())));
        var named = Map.of("w", weight);
        var step = TrainingStep.capture(new TrainingRequest(weight, List.of(feature, target), model, named, List.of("w"))
                .withGradientAccumulation(), new Sgd(.125));
        var training = new TrainingProgram(step.graph(), model, step.optimizer(), step.parameters(), step.lossScaling(),
                step.metrics(), step.learningRate(), step.parameterGroups(), step.accumulationClear());
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(feature.add(other)))
                .withInputs(List.of(feature, other, weight)), model, named, Map.of());
        var evaluation = StateCapture.capture(CaptureRequest.forward(List.of(weight, Tensor.scalar(ScalarValue.int64(1))))
                .withInputs(List.of(feature, other, weight)), model, named, Map.of());
        var program = new ModelProgram(inference, Optional.of(training), Map.of(),
                Optional.of(new EvaluationProgram(evaluation, List.of("loss"))));

        assertEquals(Map.of(n, 2L), Execution.validateInputs(program, Phase.TRAINING, List.of(vector(2), vector(4))).dimensions());
        assertEquals(Map.of(n, 2L), Execution.validateInputs(program, Phase.EVALUATION, List.of(vector(2), vector(2))).dimensions());
        var wrongType = assertThrows(InputMismatch.class, () -> Execution.validateInputs(program, Phase.TRAINING,
                List.of(vector(2), new TensorDescriptor(DataType.INT64, Shape.of(4)))));
        assertEquals(Phase.TRAINING, wrongType.phase());
        assertEquals(InputIssue.DESCRIPTOR, wrongType.reason());
        assertEquals(1, wrongType.inputIndex().orElseThrow());
        var control = assertThrows(InputMismatch.class, () -> Execution.validateInputs(program, Phase.TRAINING,
                List.of(vector(2), vector(4), new TensorDescriptor(DataType.INT32, Shape.scalar()))));
        assertEquals(InputIssue.ARITY, control.reason());
        var conflict = assertThrows(InputMismatch.class, () -> Execution.validateInputs(program, Phase.EVALUATION,
                List.of(vector(2), vector(4))));
        assertEquals(InputIssue.DIMENSIONS, conflict.reason());
        assertTrue(conflict.inputIndex().isEmpty());
    }

    @Test void localDimensionConflictNamesTheOnlyPortThatCanBeAtFault() {
        var n = new DynamicDimension("N");
        var square = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n, n));
        var derived = Tensor.input(DataType.FLOAT32,
                Shape.ofDimensions(DimensionExpressions.multiply(n, 2), DimensionExpressions.multiply(n, 3)));
        var unrelated = Tensor.input(DataType.FLOAT32, Shape.scalar());
        record TestCase(Tensor input, TensorDescriptor actual) {}
        for (var sample : List.of(new TestCase(square, new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3))),
                new TestCase(derived, new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 6))))) {
            var input = sample.input();
            var inference = StateCapture.capture(CaptureRequest.forward(List.of(input)).withInputs(List.of(input, unrelated)),
                    EMPTY, Map.of(), Map.of());
            var program = new ModelProgram(inference, Optional.empty(), Map.of());
            var mismatch = assertThrows(InputMismatch.class, () ->
                    Execution.validateInputs(program, Phase.INFERENCE, List.of(sample.actual(), unrelated.descriptor())));
            assertEquals(InputIssue.DIMENSIONS, mismatch.reason());
            assertEquals(0, mismatch.inputIndex().orElseThrow());
        }
    }

    @Test void aMissingCrossPortBoundDoesNotHideTheLaterContradictoryPort() {
        var n = new DynamicDimension("bound");
        var k = new DynamicDimension("square");
        var u = DimensionExpressions.unknown(0, Optional.of(n));
        var bounded = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(u));
        var bound = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n));
        var square = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(k, k));
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(bounded)).withInputs(List.of(bounded, bound, square)),
                EMPTY, Map.of(), Map.of());
        var program = new ModelProgram(inference, Optional.empty(), Map.of());
        var wrong = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var mismatch = assertThrows(InputMismatch.class, () ->
                Execution.validateInputs(program, Phase.INFERENCE, List.of(vector(2), vector(3), wrong)));
        assertEquals(InputIssue.DIMENSIONS, mismatch.reason());
        assertEquals(2, mismatch.inputIndex().orElseThrow());
    }

    @Test void tensorDefaultsAreNamedAndValueDependentShapesDoNotNeedAValueForAdmission() {
        var n = new DynamicDimension("N");
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n));
        var bias = Tensor.input(vector(2));
        var schema = new StateSchema(List.of(new StateEntry("bias", StateRole.BUFFER, bias.descriptor())));
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(x.add(bias))).withInputs(List.of(x, bias)),
                schema, Map.of("bias", bias), Map.of());
        var program = new ModelProgram(inference, Optional.empty(), Map.of())
                .withInputDefaults(List.of(new ModelProgram.InputDefault(1, "offset", "bias")));
        assertEquals(Map.of(n, 2L), Execution.validateInputs(program, Phase.INFERENCE, List.of(vector(2))).dimensions());
        assertEquals(Map.of(n, 2L), Execution.validateInputs(program, Phase.INFERENCE, List.of(vector(2)),
                Map.of("offset", vector(2))).dimensions());
        var wrongOverride = assertThrows(InputMismatch.class, () -> Execution.validateInputs(program, Phase.INFERENCE,
                List.of(vector(2)), Map.of("offset", vector(3))));
        assertEquals(InputIssue.OVERRIDE, wrongOverride.reason());
        var incompatibleInput = assertThrows(InputMismatch.class, () -> Execution.validateInputs(program, Phase.INFERENCE,
                List.of(vector(3)), Map.of("offset", vector(2))));
        assertEquals(InputIssue.SPECIALIZATION, incompatibleInput.reason());

        var sizes = Tensor.input(DataType.INT64, Shape.of(2));
        var data = Tensor.input(vector(4));
        var expression = RuntimeShapeOps.reshape(data, sizes, false);
        var dynamic = StateCapture.capture(CaptureRequest.forward(List.of(expression)).withInputs(List.of(data, sizes)),
                EMPTY, Map.of(), Map.of());
        assertEquals(Map.of(), Execution.validateInputs(new ModelProgram(dynamic, Optional.empty(), Map.of()), Phase.INFERENCE,
                List.of(data.descriptor(), sizes.descriptor())).dimensions());
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void shapeVectorLengthIsAdmittedBeforeItsValuesOrAnyUpload(String backend) {
        var k = new DynamicDimension("shape_vector_length");
        var data = Tensor.input(vector(4));
        var sizes = Tensor.input(DataType.INT64, Shape.ofDimensions(k));
        var result = RuntimeShapeOps.reshape(data, sizes, false);
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(result)).withInputs(List.of(data, sizes)),
                EMPTY, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of());
        var model = new ModelArtifact(program, StateSnapshot.of(EMPTY, Map.of()));
        var oversized = HostValue.longs(Shape.of(33), new long[33]);
        var valid = HostValue.longs(Shape.of(2), 2, 2);
        var input = HostValue.floats(Shape.of(4), 1, 2, 3, 4);
        assertEquals(Map.of(k, 2L), Execution.validateInputs(program, Phase.INFERENCE,
                List.of(input.descriptor(), valid.descriptor())).dimensions());
        assertEquals(Map.of(k, 32L), Execution.validateInputs(program, Phase.INFERENCE,
                List.of(input.descriptor(), new TensorDescriptor(DataType.INT64, Shape.of(32)))).dimensions());
        assertInputMismatch(assertThrows(InputMismatch.class, () -> Execution.validateInputs(program, Phase.INFERENCE,
                List.of(input.descriptor(), oversized.descriptor()))), InputIssue.DESCRIPTOR, 1);
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), TraceContext.of(events::add));
             var session = Execution.on(runtime).load(model).compileInference()) {
            events.clear();
            assertInputMismatch(assertThrows(InputMismatch.class, () -> session.run(List.of(input, oversized))),
                    InputIssue.DESCRIPTOR, 1);
            assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.HOST_TO_DEVICE));
            var output = session.run(List.of(input, valid)).getFirst();
            assertEquals(Shape.of(2, 2), output.descriptor().shape());
            assertArrayEquals(input.toFloatArray(), output.toFloatArray());
        }
    }

    @Test void aRankedShapeOperationThatDoesNotHaveTheReshapeLimitAdmitsTheFullVector() {
        var k = new DynamicDimension("shape_vector_length");
        var sizes = Tensor.input(DataType.INT64, Shape.ofDimensions(k));
        var extents = new long[64];
        java.util.Arrays.fill(extents, 1);
        var full = RuntimeShapeOps.full(sizes, ScalarValue.int64(1), Shape.of(extents));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(full)).withInputs(List.of(sizes)),
                EMPTY, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of());
        var permitted = new TensorDescriptor(DataType.INT64, Shape.of(64));
        assertEquals(Map.of(k, 64L), Execution.validateInputs(program, Phase.INFERENCE, List.of(permitted)).dimensions());
        assertInputMismatch(assertThrows(InputMismatch.class, () -> Execution.validateInputs(program, Phase.INFERENCE,
                List.of(new TensorDescriptor(DataType.INT64, Shape.of(65))))), InputIssue.DESCRIPTOR, 0);
    }

    @Test void structuredInterchangePredictionUsesTheSameSharedDimensionEquations() {
        var n = new DynamicDimension("shared");
        var type = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(n)));
        var x = new StructuredGraph.Port("x", type);
        var y = new StructuredGraph.Port("y", type);
        var graph = new StructuredGraph(new StructuredGraph.Block(List.of(x, y), List.of(), List.of(x)), EMPTY);
        var phase = new StatefulTraining.ValueStep(graph, 1, Map.of(), Map.of());
        var program = ModelProgram.structured(graph).withStatefulTraining(StatefulTraining.builder(EMPTY)
                .algorithm("fit", Optional.empty(), Optional.of(phase)).build());
        var model = new ModelArtifact(program, StateSnapshot.of(EMPTY, Map.of()));
        var input = HostValue.floats(Shape.of(2), 1, 2);
        var incompatible = HostValue.floats(Shape.of(3), 9, 8, 7);
        var mismatch = List.of(input, incompatible);
        assertInputMismatch(assertThrows(InputMismatch.class, () -> Execution.validateInputs(program, Phase.INFERENCE,
                mismatch.stream().map(HostValue::descriptor).toList())), InputIssue.DIMENSIONS, -1);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference();
             var training = Execution.on(runtime).statefulTraining(model)) {
            assertInputMismatch(assertThrows(InputMismatch.class, () -> session.run(mismatch)), InputIssue.DIMENSIONS, -1);
            assertInputMismatch(assertThrows(InputMismatch.class, () -> training.predict(mismatch)), InputIssue.DIMENSIONS, -1);
            assertInputMismatch(assertThrows(InputMismatch.class, () -> training.predictValues(mismatch)), InputIssue.DIMENSIONS, -1);
            assertArrayEquals(input.toFloatArray(), training.predict(List.of(input, input)).getFirst().toFloatArray());
        }
    }

    @Test void savedDirectAndDerivedExtentsHaveTheSameMismatchForStaticAndPolymorphicSessions() {
        var n = new DynamicDimension("N");
        var actual = HostValue.floats(Shape.of(6), 1, 2, 3, 4, 5, 6);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var extent : List.of(n, DimensionExpressions.multiply(n, 2))) {
                var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(extent));
                var graph = StateCapture.capture(CaptureRequest.forward(List.of(input)).withInputs(List.of(input)),
                        EMPTY, Map.of(), Map.of());
                var program = new ModelProgram(graph, Optional.empty(), Map.of(n, 2L));
                var snapshot = StateSnapshot.of(EMPTY, Map.of());
                var model = new ModelArtifact(program, snapshot);
                var other = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("M")));
                var dynamicGraph = StateCapture.capture(CaptureRequest.forward(List.of(input)).withInputs(List.of(input, other)),
                        EMPTY, Map.of(), Map.of());
                var dynamicModel = new ModelArtifact(new ModelProgram(dynamicGraph, Optional.empty(), Map.of(n, 2L)), snapshot);
                var execution = Execution.on(runtime);
                assertInputMismatch(assertThrows(InputMismatch.class, () -> Execution.validateInputs(program, Phase.INFERENCE,
                        List.of(actual.descriptor()))), InputIssue.DESCRIPTOR, 0);
                try (var eager = execution.load(model).compileInference();
                     var staged = execution.load(dynamicModel).specializationLimit(2).compileInference()) {
                    assertFalse(eager.isPolymorphic());
                    assertTrue(staged.isPolymorphic());
                    assertInputMismatch(assertThrows(InputMismatch.class, () -> eager.run(List.of(actual))), InputIssue.DESCRIPTOR, 0);
                    assertInputMismatch(assertThrows(InputMismatch.class, () -> staged.run(List.of(actual, actual))),
                            InputIssue.DESCRIPTOR, 0);
                }
            }
        }
    }

    @Test void structuredDenseDefaultsParticipateInSharedSymbolsAndCompositesRouteToRunValues() {
        var n = new DynamicDimension("N");
        var vector = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(n)));
        var required = new StructuredGraph.Port("required", vector);
        var declared = new StructuredGraph.Port("bias", vector);
        var storage = new StructuredGraph.Port("storage", new ValueType.Tensor(vector(2)));
        var schema = new StateSchema(List.of(new StateEntry("b", StateRole.BUFFER, vector(2))));
        var state = new StructuredGraph.ValueConstant(storage, List.of(), List.of("b"));
        var fallback = new StructuredGraph.Builtin(StructuredGraph.Kind.DEFAULT_INPUT, List.of(storage.name()),
                List.of(declared), 1, false);
        var dense = ModelProgram.structured(new StructuredGraph(new StructuredGraph.Block(List.of(required),
                List.of(state, fallback), List.of(declared)), schema));
        assertEquals(Map.of(n, 2L), Execution.validateInputs(dense, Phase.INFERENCE, List.of(vector(2))).dimensions());
        assertEquals(Map.of(n, 2L), Execution.validateInputs(dense, Phase.INFERENCE, List.of(vector(2)),
                Map.of("bias", vector(2))).dimensions());
        var shared = assertThrows(InputMismatch.class, () -> Execution.validateInputs(dense, Phase.INFERENCE,
                List.of(vector(3)), Map.of("bias", vector(2))));
        assertEquals(InputIssue.DIMENSIONS, shared.reason());
        assertTrue(shared.inputIndex().isEmpty());

        var textDefault = new StructuredGraph.StoredInput(new StructuredGraph.Port("caption", new ValueType.Text(Shape.ofDimensions(n))),
                "caption_storage", new ValueType.Text(Shape.of(2)), 1);
        var text = ModelProgram.structured(new StructuredGraph(new StructuredGraph.Block(List.of(required),
                List.of(textDefault), List.of(required)), EMPTY));
        assertEquals(Map.of(n, 2L), Execution.validateInputs(text, Phase.INFERENCE, List.of(vector(2))).dimensions());
        var textConflict = assertThrows(InputMismatch.class, () ->
                Execution.validateInputs(text, Phase.INFERENCE, List.of(vector(3))));
        assertEquals(InputIssue.DIMENSIONS, textConflict.reason());
        assertTrue(textConflict.inputIndex().isEmpty());

        var argument = new StructuredGraph.Port("optional", new ValueType.OptionalValue(vector));
        var composite = ModelProgram.structured(new StructuredGraph(new StructuredGraph.Block(List.of(argument),
                List.of(), List.of(argument)), EMPTY));
        var mismatch = assertThrows(InputMismatch.class, () ->
                Execution.validateInputs(composite, Phase.INFERENCE, List.of(vector(2))));
        assertEquals(InputIssue.COMPOSITE, mismatch.reason());
        assertEquals(0, mismatch.inputIndex().orElseThrow());
        assertTrue(mismatch.getMessage().contains("runValues"), mismatch::getMessage);
    }

    @Test void structuredValueCallsApplyTemporaryTensorConstraintsWithoutRejectingOptionalValues() {
        var n = new DynamicDimension("N");
        var vector = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(n)));
        var x = new StructuredGraph.Port("x", vector);
        var auxiliary = new StructuredGraph.Port("auxiliary", new ValueType.OptionalValue(new ValueType.Tensor(vector(2))));
        var inference = new StructuredGraph(new StructuredGraph.Block(List.of(x, auxiliary), List.of(), List.of(x)), EMPTY);
        var program = ModelProgram.structured(inference);
        var model = new ModelArtifact(program, StateSnapshot.of(EMPTY, Map.of()));
        var present = HostValue.floats(Shape.of(2), 1, 2);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).constrainShapes(new ShapeBindings(Map.of(n, 2L))).compileInference()) {
            var wrong = assertThrows(InputMismatch.class, () ->
                    session.runValues(List.of(HostValue.floats(Shape.of(3), 1, 2, 3), present)));
            assertEquals(0, wrong.inputIndex().orElseThrow());
            assertEquals(InputIssue.DESCRIPTOR, wrong.reason());
            var result = session.runValues(List.of(present, present));
            assertArrayEquals(new float[]{1, 2}, ((HostValue) result.getFirst()).toFloatArray());
        }
    }

    @Test void optionalPayloadBindsAnOperandThatTheRequiredTensorCannotBindAlone() {
        var n = new DynamicDimension("N");
        var m = new DynamicDimension("M");
        var element = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(n)));
        var product = new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32,
                Shape.ofDimensions(DimensionExpressions.multiply(n, m))));
        var x = new StructuredGraph.Port("x", product);
        var optional = new StructuredGraph.Port("optional", new ValueType.OptionalValue(element));
        var program = ModelProgram.structured(new StructuredGraph(
                new StructuredGraph.Block(List.of(x, optional), List.of(), List.of(x)), EMPTY));
        var model = new ModelArtifact(program, StateSnapshot.of(EMPTY, Map.of()));
        var payload = HostValue.floats(Shape.of(2), 1, 2);
        var value = HostValue.floats(Shape.of(6), 1, 2, 3, 4, 5, 6);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(model).compileInference()) {
            for (var argument : List.of(payload, OptionalValue.of(element, payload))) {
                var computed = (HostValue) session.runValues(List.of(value, argument)).getFirst();
                assertArrayEquals(value.toFloatArray(), computed.toFloatArray());
            }
            var empty = assertThrows(InputMismatch.class, () ->
                    session.runValues(List.of(value, OptionalValue.empty(element))));
            assertEquals(InputIssue.DIMENSIONS, empty.reason());
        }
    }

    @Test void polymorphicHostAndDeviceInputsExposeTheSameDiagnosticsAsColdValidation() {
        var n = new DynamicDimension("N");
        var x = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n));
        var other = Tensor.input(x.descriptor());
        var bias = Tensor.input(vector(2));
        var schema = new StateSchema(List.of(new StateEntry("b", StateRole.BUFFER, bias.descriptor())));
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(x.add(bias))).withInputs(List.of(x, other, bias)),
                schema, Map.of("b", bias), Map.of());
        var state = StateSnapshot.of(schema, Map.of("b", new byte[8]));
        var fixed = new ModelProgram(graph, Optional.empty(), Map.of(n, 2L));
        var unfixed = new ModelProgram(graph, Optional.empty(), Map.of());
        var correct = HostValue.floats(Shape.of(2), 0, 0);
        var wrongType = HostValue.ints(Shape.of(2), 0, 0);
        var wrongShape = HostValue.floats(Shape.of(3), 0, 0, 0);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(new ModelArtifact(fixed, state)).specializationLimit(2).compileInference();
             var goodDevice = runtime.upload(correct.descriptor(), correct.data());
             var badDevice = runtime.upload(wrongType.descriptor(), wrongType.data())) {
            var fixedCold = assertThrows(InputMismatch.class,
                    () -> Execution.validateInputs(fixed, Phase.INFERENCE, List.of(vector(3), vector(3))));
            var fixedHost = assertThrows(InputMismatch.class, () -> session.run(List.of(wrongShape, wrongShape)));
            assertEquals(fixedCold.reason(), fixedHost.reason());
            assertEquals(fixedCold.inputIndex(), fixedHost.inputIndex());
            assertEquals(0, fixedHost.inputIndex().orElseThrow());

            var dtypeCold = assertThrows(InputMismatch.class, () -> Execution.validateInputs(fixed, Phase.INFERENCE,
                    List.of(correct.descriptor(), wrongType.descriptor())));
            var dtypeDevice = assertThrows(InputMismatch.class, () -> session.infer(List.of(goodDevice, badDevice)));
            assertEquals(dtypeCold.reason(), dtypeDevice.reason());
            assertEquals(dtypeCold.inputIndex(), dtypeDevice.inputIndex());
            assertEquals(1, dtypeDevice.inputIndex().orElseThrow());

            var shapeCold = assertThrows(InputMismatch.class,
                    () -> Execution.validateInputs(unfixed, Phase.INFERENCE, List.of(vector(3), vector(3))));
            try (var symbolic = Execution.on(runtime).load(new ModelArtifact(unfixed, state)).specializationLimit(2).compileInference()) {
                var shapeHost = assertThrows(InputMismatch.class, () -> symbolic.run(List.of(wrongShape, wrongShape)));
                assertEquals(InputIssue.SPECIALIZATION, shapeCold.reason());
                assertEquals(shapeCold.reason(), shapeHost.reason());
            }
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void aCoreStepRejectsBadTypesAndSharedExtentsBeforeAnyUpload(String backend) {
        var n = new DynamicDimension("batch");
        var feature = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n));
        var target = Tensor.input(feature.descriptor());
        var weight = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var model = new StateSchema(List.of(new StateEntry("w", StateRole.PARAMETER, weight.descriptor())));
        var request = new TrainingRequest(weight, List.of(feature, target), model, Map.of("w", weight), List.of("w"));
        var step = TrainingStep.capture(request.withGradientAccumulation(), new Sgd(.125));
        var initial = StateSnapshot.copyOf(model, Map.of("w", HostValue.floats(Shape.scalar(), 2).data()));
        var events = new ArrayList<TraceEvent>();
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend), TraceContext.of(events::add));
             var session = Execution.on(runtime).training(step).initialState(initial).compile()) {
            var features = HostValue.floats(Shape.of(2), 1, 2);
            events.clear();
            var dtype = assertThrows(InputMismatch.class, () -> session.run(List.of(features,
                    HostValue.longs(Shape.of(2), 1, 2)), GradientMode.ACCUMULATE));
            assertEquals(1, dtype.inputIndex().orElseThrow());
            var dimension = assertThrows(InputMismatch.class, () -> session.run(List.of(features,
                    HostValue.floats(Shape.of(3), 1, 2, 3)), GradientMode.ACCUMULATE));
            assertEquals(InputIssue.DIMENSIONS, dimension.reason());
            assertTrue(dimension.inputIndex().isEmpty());
            assertTrue(events.stream().noneMatch(event -> event.phase() == TracePhase.HOST_TO_DEVICE));
            assertEquals(0, session.stateVersion());
            assertArrayEquals(new float[]{2}, session.run(List.of(features, features), GradientMode.ACCUMULATE).toFloatArray());
            assertEquals(1, session.stateVersion());
        }
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void temporaryConstraintsGuideExecutionWithoutOverwritingTheSource(String backend) throws IOException {
        var n = new DynamicDimension("N");
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(n, new StaticDimension(1)));
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(input.add(input))).withInputs(List.of(input)),
                EMPTY, Map.of(), Map.of());
        var program = new ModelProgram(inference, Optional.empty(), Map.of());
        var artifact = new ModelArtifact(program, StateSnapshot.of(EMPTY, Map.of()));
        var value = HostValue.floats(Shape.of(2, 1), 1, 2);
        var constraints = Execution.validateInputs(program, Phase.INFERENCE, List.of(value.descriptor()));
        var file = directory.resolve("symbolic.synmodel");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var prepared = execution.load(artifact).constrainShapes(constraints).compileInference()) {
                assertArrayEquals(new float[]{2, 4}, prepared.run(List.of(value)).getFirst().toFloatArray());
                prepared.save(file);
            }
            var reopened = Artifacts.load(file);
            assertEquals(Map.of(), reopened.program().dimensions());
            assertEquals(program.inputTypes(), reopened.program().inputTypes());
            try (var overridden = execution.load(reopened).shapes(new ShapeBindings(Map.of(n, 3L))).compileInference()) {
                assertEquals(Map.of(n, 3L), overridden.artifact().program().dimensions());
                assertThrows(InputMismatch.class, () -> overridden.run(List.of(value)));
            }
        }
    }

    private static void assertInputMismatch(InputMismatch failure, InputIssue reason, int index) {
        assertEquals(Phase.INFERENCE, failure.phase());
        assertEquals(reason, failure.reason());
        assertEquals(index, failure.inputIndex().orElse(-1));
    }

    private static TensorDescriptor vector(long length) {
        return new TensorDescriptor(DataType.FLOAT32, Shape.of(length));
    }
}
