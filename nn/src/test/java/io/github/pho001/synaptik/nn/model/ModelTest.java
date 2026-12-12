package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.*;

class ModelTest {
    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void precisionIsGlobalAndModelScopeOverridesTheCaller(PrecisionPolicy policy) {
        var early = Model.builder().precision(policy).input(DataType.FLOAT32, 2, 3)
                .seed(17).linear(4).relu().linear(2).build();
        var late = Model.builder().input(DataType.FLOAT32, 2, 3)
                .linear(4).relu().linear(2).seed(17).precision(policy).build();
        assertEquals(new TensorDescriptor(policy.computeType(), Shape.of(2, 2)), late.outputDescriptor());
        assertEquals(early.schema(), late.schema());
        for (String name : late.parameters()) {
            assertEquals(policy.parameterType(), late.stateInputs().get(name).descriptor().dataType());
            assertArrayEquals(bytes(early.initialState(), name), bytes(late.initialState(), name));
            assertNotSame(early.stateInputs().get(name), late.stateInputs().get(name));
        }
        Autocast.to(policy.computeType() == DataType.FLOAT16 ? DataType.BFLOAT16 : DataType.FLOAT16).run(() -> {
            assertEquals(late.outputDescriptor(), late.forward(Tensor.input(late.inputDescriptor())).descriptor());
            assertTrue(Autocast.isEnabled());
        });
        assertFalse(Autocast.isEnabled());
    }

    @Test
    void snapshotsSeedRecipesAndShapesWithoutRetainingCallerValues() {
        long[] shape = {2, 3};
        var builder = Model.builder().input(DataType.FLOAT32, shape).linear(3).relu().linear(3).seed(91);
        shape[1] = 19;
        Model first = builder.build();
        Model second = builder.build();
        StateSnapshot before = first.initialState();
        for (int i = 0; i < 3; i++) first.forward(Tensor.input(first.inputDescriptor()));
        builder.seed(92).linear(1);
        Model changed = builder.build();
        assertFalse(java.util.Arrays.equals(bytes(before, "layers/0/weight"),
                bytes(changed.initialState(), "layers/0/weight")));
        assertArrayEquals(new byte[3 * Float.BYTES], bytes(before, "layers/0/bias"));
        assertEquals(Shape.of(2, 3), first.outputDescriptor().shape());
        for (String name : first.parameters()) {
            assertArrayEquals(bytes(before, name), bytes(first.initialState(), name));
            assertArrayEquals(bytes(before, name), bytes(second.initialState(), name));
            assertNotSame(first.stateInputs().get(name), second.stateInputs().get(name));
        }
        assertFalse(java.util.Arrays.equals(bytes(before, "layers/0/weight"), bytes(before, "layers/2/weight")));
        byte[] callerBytes = bytes(before, "layers/0/weight");
        var replaced = first.initialState(Map.of("layers/0/weight", callerBytes));
        callerBytes[0] ^= 127;
        assertArrayEquals(bytes(before, "layers/0/weight"), bytes(replaced, "layers/0/weight"));
        assertThrows(UnsupportedOperationException.class, () -> first.stateInputs().clear());
        assertThrows(UnsupportedOperationException.class, () -> first.parameters().clear());
    }

    @Test
    void suppliedTensorIsOneCanonicalDeclarationAndRequiresActualInitialBytes() {
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(2, 2));
        Tensor bias = Tensor.input(DataType.FLOAT32, Shape.of(2));
        Model model = Model.builder().input(DataType.FLOAT32, 1, 2)
                .linear(weight, bias).linear(weight).build();
        assertEquals(List.of("layers/0/bias", "layers/0/weight"), model.parameters());
        assertSame(weight, model.stateInputs().get("layers/0/weight"));
        assertSame(bias, model.stateInputs().get("layers/0/bias"));
        assertThrows(IllegalStateException.class, model::initialState);
        StateSnapshot initial = model.initialState(Map.of("layers/0/weight", floats(1, 0, 0, 1),
                "layers/0/bias", floats(.25f, -.5f)));
        assertArrayEquals(floats(1, 0, 0, 1), bytes(initial, "layers/0/weight"));
        assertThrows(IllegalArgumentException.class, () -> model.initialState(Map.of("unknown", new byte[0])));
        assertThrows(IllegalArgumentException.class, () -> model.initialState(Map.of(
                "layers/0/weight", new byte[1], "layers/0/bias", floats(0, 0))));
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 1, 2)
                .linear(weight.neg()).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 1, 2)
                .linear(weight).precision(PrecisionPolicy.FLOAT16).build());
    }

    @Test
    void customBranchesShareExplicitStateAndRejectAliasNamesAndUndeclaredCaptures() {
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(2, 2));
        var entry = new StateEntry("shared/weight", StateRole.PARAMETER, weight.descriptor());
        var schema = new StateSchema(List.of(entry));
        var bindings = Map.of(entry.name(), weight);
        var initial = StateSnapshot.of(schema, Map.of(entry.name(), floats(1, 0, 0, 1)));
        Model model = Model.builder().input(DataType.FLOAT32, 1, 2)
                .then(schema, bindings, initial, (value, state) -> value.matmul(state.get(entry.name())))
                .then(schema, bindings, (value, state) -> value.add(value.matmul(state.get(entry.name()))))
                .build();
        assertEquals(List.of(entry.name()), model.parameters());
        assertSame(weight, model.stateInputs().get(entry.name()));
        assertArrayEquals(floats(1, 0, 0, 1), bytes(model.initialState(), entry.name()));
        assertEquals(Shape.of(1, 2), model.then(Tensor::relu).outputDescriptor().shape());
        var aliases = new StateSchema(List.of(entry,
                new StateEntry("other/weight", StateRole.PARAMETER, weight.descriptor())));
        assertThrows(IllegalArgumentException.class, () -> Model.define(PrecisionPolicy.FLOAT32,
                List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(1, 2))), aliases,
                Map.of(entry.name(), weight, "other/weight", weight),
                (values, state, mode) -> ForwardResult.of(values)));
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 1, 2)
                .then(value -> value.matmul(weight)).build());
    }

    @Test
    void customStepReadsTheSharedBufferWrittenEarlierInThisForward() {
        var buffer = Tensor.input(DataType.FLOAT32, Shape.of(1));
        var descriptor = buffer.descriptor();
        var schema = new StateSchema(List.of(new StateEntry("count", StateRole.BUFFER, descriptor)));
        var writer = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema, Map.of("count", buffer),
                (inputs, state, mode) -> new ForwardResult(List.of(state.get("count")),
                        mode == ForwardMode.TRAINING ? Map.of("count", inputs.getFirst()) : Map.of()));
        String name = "writer/count";
        var readerSchema = new StateSchema(List.of(new StateEntry(name, StateRole.BUFFER, descriptor)));
        var model = Model.builder().input(descriptor).then("writer", writer)
                .then(readerSchema, Map.of(name, buffer), (value, state) -> state.get(name)).build();

        var five = Tensor.full(descriptor.shape(), ScalarValue.float32(5));
        var six = Tensor.full(descriptor.shape(), ScalarValue.float32(6));
        var state = Map.of(name, five);
        var training = model.forward(List.of(six), state, ForwardMode.TRAINING);
        assertSame(six, training.updates().get(name));
        assertSame(six, training.output());
        var inference = model.forward(List.of(six), state, ForwardMode.INFERENCE);
        assertTrue(inference.updates().isEmpty());
        assertSame(five, inference.output());
    }

    @Test
    void listBoundaryIsExplicitAndSingleConveniencesNeverDropInputsOrOutputs() {
        TensorDescriptor descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        Model model = Model.define(PrecisionPolicy.MIXED_BFLOAT16, List.of(descriptor, descriptor),
                new StateSchema(List.of()), Map.of(), (values, state, mode) ->
                        ForwardResult.of(List.of(values.get(0).add(values.get(1)), values.get(0).relu())));
        assertThrows(IllegalStateException.class, model::inputDescriptor);
        assertThrows(IllegalStateException.class, model::outputDescriptor);
        assertThrows(IllegalStateException.class, () -> model.forward(Tensor.input(descriptor)));
        assertEquals(2, model.forward(List.of(Tensor.input(descriptor), Tensor.input(descriptor))).size());
        assertThrows(IllegalArgumentException.class, () -> model.forward(List.of(Tensor.input(descriptor))));
        assertThrows(IllegalArgumentException.class, () -> model.forward(List.of(Tensor.input(descriptor),
                Tensor.input(DataType.FLOAT16, Shape.of(2, 3)))));
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void convolutionPoolingFlattenAndRecurrentRecipesCompose(PrecisionPolicy policy) {
        var cnn = Model.builder().input(DataType.FLOAT32, 2, 1, 10, 10).conv2d(3, 3, 3)
                .relu().maxPool2d(2, 2).flatten().linear(5).precision(policy).build();
        assertEquals(new TensorDescriptor(policy.computeType(), Shape.of(2, 5)), cnn.outputDescriptor());
        var sequence = Model.builder().input(DataType.FLOAT32, 4, 2, 3).rnn(5).gru(4).lstm(3)
                .lastTimeStep().linear(2).precision(policy).build();
        assertEquals(new TensorDescriptor(policy.computeType(), Shape.of(2, 2)), sequence.outputDescriptor());
        var temporal = Model.builder().input(DataType.FLOAT32, 2, 1, 8).conv1d(2, 3)
                .flatten().precision(policy).build();
        assertEquals(Shape.of(2, 12), temporal.outputDescriptor().shape());
        var volume = Model.builder().input(DataType.FLOAT32, 2, 1, 10, 10, 10)
                .conv3d(2, 3, 3, 3).maxPool3d(2, 2, 2).averagePool3d(2, 2, 2)
                .flatten().precision(policy).build();
        assertEquals(Shape.of(2, 16), volume.outputDescriptor().shape());
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void lengthAwareScansShareOneLengthsInputAndSelectTheActualFinalState(PrecisionPolicy policy) {
        var features = new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 3));
        var builder = Model.builder().input(features).precision(policy).lstm(3);
        var dense = builder.build();
        var rnn = new RecurrentOptions(5, SequenceLengths.SHARED_INPUT);
        var gru = new RecurrentOptions(4, SequenceLengths.SHARED_INPUT);
        var lstm = new RecurrentOptions(3, SequenceLengths.SHARED_INPUT);
        var model = builder.rnn(rnn).gru(gru).lstm(lstm).finalHidden().linear(2).build();
        assertEquals(List.of(features), dense.inputDescriptors());
        assertEquals(List.of(features, new TensorDescriptor(DataType.INT64, Shape.of(2))), model.inputDescriptors());
        assertThrows(IllegalStateException.class, () -> model.forward(Tensor.input(model.inputDescriptors().getFirst())));
        Tensor values = Tensor.input(model.inputDescriptors().get(0));
        Tensor lengths = Tensor.input(model.inputDescriptors().get(1));
        Tensor output = model.forward(List.of(values, lengths)).getFirst();
        assertEquals(new TensorDescriptor(policy.computeType(), Shape.of(2, 2)), output.descriptor());
        var selected = Model.builder().input(features).lstm(lstm).finalHidden().precision(policy).build();
        Tensor finalHidden = selected.forward(List.of(Tensor.input(selected.inputDescriptors().get(0)),
                Tensor.input(selected.inputDescriptors().get(1)))).getFirst();
        assertEquals(new TensorDescriptor(policy.computeType(), Shape.of(2, 3)), finalHidden.descriptor());
        assertThrows(IllegalStateException.class, builder::finalHidden);
    }

    @Test
    void recurrentStepsUseTheirSelectedLengthsInAMixedStack() {
        var features = Tensor.input(DataType.FLOAT32, Shape.of(4, 2, 3));
        var lengths = Tensor.input(DataType.INT64, Shape.of(2));
        var shared = new RecurrentOptions(3, SequenceLengths.SHARED_INPUT);
        var model = Model.builder().input(features.descriptor())
                .rnn(shared).gru(3).lstm(shared).build();
        assertEquals(List.of(features.descriptor(), lengths.descriptor()), model.inputDescriptors());

        var sequence = model.forward(List.of(features, lengths)).getFirst();
        var lstmInputs = sequence.provenance().orElseThrow().producer().inputs();
        var gruInputs = lstmInputs.getFirst().provenance().orElseThrow().producer().inputs();
        var rnnInputs = gruInputs.getFirst().provenance().orElseThrow().producer().inputs();
        assertSame(lengths, rnnInputs.get(1));
        assertSame(lengths, lstmInputs.get(1));
        assertEquals(new Operation.Full(Shape.of(2), ScalarValue.int64(4)),
                gruInputs.get(1).provenance().orElseThrow().producer().operation());
    }

    @Test
    void rejectsMalformedRecipesAndDoesNotLeakScopeOnFailure() {
        assertThrows(IllegalStateException.class, () -> Model.builder().linear(2));
        assertThrows(IllegalStateException.class, () -> Model.builder().build());
        assertThrows(IllegalStateException.class, () -> Model.builder().input(DataType.FLOAT32, 2).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 0, 2));
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 2).flatten().build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 2, 3).lstm(2).build());
        var shared = new RecurrentOptions(2, SequenceLengths.SHARED_INPUT);
        assertThrows(IllegalStateException.class, () -> Model.builder().input(DataType.FLOAT32, 4, 2, 3)
                .rnn(shared).relu().finalHidden());
        for (int axis : List.of(0, 1)) {
            assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 4, 2, 3)
                    .rnn(shared).sliceAxis(axis, 0, 1, 1).gru(shared).build());
        }
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT64, 1, 2)
                .linear(2).precision(PrecisionPolicy.MIXED_FLOAT16).build());
        Autocast.to(DataType.FLOAT16).run(() -> {
            assertThrows(IllegalStateException.class, () -> Model.builder().input(DataType.FLOAT32, 1, 2)
                    .then(value -> { throw new IllegalStateException("expected"); }).build());
            assertEquals(DataType.FLOAT16, Autocast.currentType().orElseThrow());
        });
        assertFalse(Autocast.isEnabled());
    }

    @Test
    void forwardResultsSnapshotCollectionsAndRejectAmbiguousSingleOutputs() {
        Tensor value = Tensor.input(DataType.FLOAT32, Shape.of(2));
        var outputs = new ArrayList<>(List.of(value));
        var updates = new LinkedHashMap<>(Map.of("buffer", value));
        var result = new ForwardResult(outputs, updates);
        outputs.clear();
        updates.clear();
        assertEquals(1, result.outputs().size());
        assertEquals(1, result.updates().size());
        assertThrows(UnsupportedOperationException.class, () -> result.outputs().clear());
        assertThrows(UnsupportedOperationException.class, () -> result.updates().clear());
        assertThrows(IllegalArgumentException.class, () -> ForwardResult.of(List.of()));
        assertThrows(IllegalStateException.class, () -> ForwardResult.of(List.of(value, value)).output());
    }

    @Test
    void explicitModesValidateCommonBoundaryAndNeverAllowInferenceUpdates() {
        TensorDescriptor descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Tensor buffer = Tensor.input(descriptor);
        StateSchema schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, descriptor)));
        assertThrows(IllegalArgumentException.class, () -> Model.define(PrecisionPolicy.FLOAT32,
                List.of(descriptor), schema, Map.of("buffer", buffer),
                (values, state, mode) -> new ForwardResult(values, Map.of("buffer", buffer))));
        Model dtypeChange = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema,
                Map.of("buffer", buffer), (values, state, mode) -> ForwardResult.of(
                        mode == ForwardMode.TRAINING ? values.getFirst().cast(DataType.FLOAT64) : values.getFirst()));
        Tensor input = Tensor.input(descriptor);
        assertThrows(IllegalArgumentException.class, () -> dtypeChange.forward(input, ForwardMode.TRAINING));
        assertThrows(NullPointerException.class, () -> dtypeChange.forward(input, null));
        Model countChange = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema,
                Map.of("buffer", buffer), (values, state, mode) -> ForwardResult.of(
                        mode == ForwardMode.TRAINING ? List.of(values.getFirst(), buffer) : values));
        assertThrows(IllegalArgumentException.class, () -> countChange.forward(input, ForwardMode.TRAINING));
    }

    @Test
    void trainingUpdatesRequireDeclaredExactDescriptorsRegardlessOfRole() {
        TensorDescriptor descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Tensor input = Tensor.input(descriptor);
        for (StateRole role : StateRole.values()) {
            DataType type = role == StateRole.RNG ? DataType.INT64 : DataType.FLOAT32;
            Tensor stateValue = Tensor.input(type, Shape.of(2));
            StateSchema schema = new StateSchema(List.of(new StateEntry("state", role, stateValue.descriptor())));
            Model admitted = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema,
                    Map.of("state", stateValue), (values, state, mode) -> new ForwardResult(values,
                            mode == ForwardMode.TRAINING ? Map.of("state", stateValue.neg()) : Map.of()));
            assertEquals(stateValue.descriptor(),
                    admitted.forward(input, ForwardMode.TRAINING).updates().get("state").descriptor());
        }
        Tensor buffer = Tensor.input(descriptor);
        StateSchema schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, descriptor)));
        for (Tensor invalid : List.of(buffer.cast(DataType.FLOAT64), buffer.reshape(1, 2))) {
            Model model = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema,
                    Map.of("buffer", buffer), (values, state, mode) -> new ForwardResult(values,
                            mode == ForwardMode.TRAINING ? Map.of("buffer", invalid) : Map.of()));
            assertThrows(IllegalArgumentException.class, () -> model.forward(input, ForwardMode.TRAINING));
        }
        Model undeclared = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema,
                Map.of("buffer", buffer), (values, state, mode) -> new ForwardResult(values,
                        mode == ForwardMode.TRAINING ? Map.of("missing", buffer) : Map.of()));
        assertThrows(IllegalArgumentException.class, () -> undeclared.forward(input, ForwardMode.TRAINING));
    }

    @Test
    void everyActualForwardChecksCapturedLeavesInOutputsAndUpdates() {
        TensorDescriptor descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        Tensor rogue = Tensor.input(descriptor);
        Tensor buffer = Tensor.input(descriptor);
        StateSchema schema = new StateSchema(List.of(new StateEntry("buffer", StateRole.BUFFER, descriptor)));
        Model trainingOutput = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema,
                Map.of("buffer", buffer), (values, state, mode) -> ForwardResult.of(
                        mode == ForwardMode.TRAINING ? values.getFirst().add(rogue) : values.getFirst()));
        Model trainingUpdate = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema,
                Map.of("buffer", buffer), (values, state, mode) -> new ForwardResult(values,
                        mode == ForwardMode.TRAINING ? Map.of("buffer", buffer.add(rogue)) : Map.of()));
        Tensor input = Tensor.input(descriptor);
        assertThrows(IllegalArgumentException.class, () -> trainingOutput.forward(input, ForwardMode.TRAINING));
        assertThrows(IllegalArgumentException.class, () -> trainingUpdate.forward(input, ForwardMode.TRAINING));
        Model inferenceOutput = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema,
                Map.of("buffer", buffer), (values, state, mode) -> ForwardResult.of(
                        values.getFirst().provenance().isPresent() ? values.getFirst().add(rogue) : values.getFirst()));
        assertThrows(IllegalArgumentException.class, () -> inferenceOutput.forward(input.relu()));
        Model inferenceUpdate = Model.define(PrecisionPolicy.FLOAT32, List.of(descriptor), schema,
                Map.of("buffer", buffer), (values, state, mode) -> new ForwardResult(values,
                        values.getFirst().provenance().isPresent() ? Map.of("buffer", buffer) : Map.of()));
        assertThrows(IllegalArgumentException.class, () -> inferenceUpdate.forward(input.relu()));
    }

    @Test
    void modeSpecificBatchNormAdmissionDoesNotBuildTrainingGraphsEagerly() {
        Model singleton = Model.builder().input(DataType.FLOAT32, 1, 3).batchNorm(-1).build();
        assertThrows(IllegalArgumentException.class, () ->
                singleton.forward(Tensor.input(singleton.inputDescriptor()), ForwardMode.TRAINING));
        assertThrows(IllegalArgumentException.class, () ->
                Model.builder().input(DataType.FLOAT32, 3).batchNorm(0).build());
        assertThrows(IndexOutOfBoundsException.class, () ->
                Model.builder().input(DataType.FLOAT32, 2, 3).batchNorm(2).build());
        for (double invalid : new double[]{Double.NaN, Double.POSITIVE_INFINITY, -.1, 1.1}) {
            assertThrows(IllegalArgumentException.class, () ->
                    Model.builder().input(DataType.FLOAT32, 2, 3).batchNorm(1, invalid, 1e-5));
        }
        for (double invalid : new double[]{Double.NaN, Double.POSITIVE_INFINITY, -1, 0}) {
            assertThrows(IllegalArgumentException.class, () ->
                    Model.builder().input(DataType.FLOAT32, 2, 3).batchNorm(1, .1, invalid));
        }
        assertThrows(IllegalArgumentException.class, () ->
                Model.builder().input(DataType.FLOAT32, 2, 3).batchNorm(1, .1, Double.MIN_VALUE).build());
        assertThrows(IllegalArgumentException.class, () ->
                Model.builder().input(DataType.BFLOAT16, 2, 3).batchNorm(1, .1, 1e-45).build());
        Model tinyDouble = Model.builder().input(DataType.FLOAT64, 2, 3)
                .batchNorm(1, .1, Double.MIN_VALUE).build();
        assertEquals(DataType.FLOAT64, tinyDouble.outputDescriptor().dataType());
    }

    @Test
    void dropoutRejectsInvalidProbabilitiesAndKeepsIndependentColdSeededStreams() {
        for (double invalid : new double[]{Double.NaN, Double.NEGATIVE_INFINITY, -.1, 1, 2}) {
            assertThrows(IllegalArgumentException.class, () ->
                    Model.builder().input(DataType.FLOAT32, 2, 3).dropout(invalid));
        }
        long seed = Long.MAX_VALUE;
        Model model = Model.builder().input(DataType.FLOAT32, 2, 3).seed(seed)
                .dropout(0).relu().dropout(.5).build();
        StateSnapshot before = model.initialState();
        Tensor input = Tensor.input(model.inputDescriptor());
        model.forward(input, ForwardMode.TRAINING);
        model.forward(input, ForwardMode.INFERENCE);
        for (int step : new int[]{0, 2}) {
            String name = "layers/" + step + "/rng";
            ByteBuffer bytes = ByteBuffer.wrap(bytes(before, name)).order(ByteOrder.nativeOrder());
            assertEquals(seed + 0x9E3779B97F4A7C15L * step, bytes.getLong());
            assertEquals(0, bytes.getLong());
            assertArrayEquals(bytes(before, name), bytes(model.initialState(), name));
        }
    }


    private static byte[] bytes(StateSnapshot snapshot, String name) {
        return snapshot.data(name).toArray(ValueLayout.JAVA_BYTE);
    }

    private static byte[] floats(float... values) {
        var bytes = ByteBuffer.allocate(values.length * Float.BYTES).order(ByteOrder.nativeOrder());
        for (float value : values) bytes.putFloat(value);
        return bytes.array();
    }
}
