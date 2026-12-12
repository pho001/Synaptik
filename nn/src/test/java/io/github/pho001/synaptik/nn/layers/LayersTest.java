package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

class LayersTest {
    private static TensorDescriptor descriptor(DataType type, long... shape) {
        return new TensorDescriptor(type, Shape.of(shape));
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void cellsDeclareTransientStatesAndPreserveEveryPolicyWithoutInitializing(PrecisionPolicy policy) {
        var fans = new ArrayList<List<Long>>();
        Initializer cold = new Initializer() {
            @Override public byte[] initialize(StateEntry entry, long seed) {
                throw new AssertionError("factory sampled host state");
            }
            @Override public Tensor initialize(Shape shape, DataType type, long seed) {
                throw new AssertionError("factory sampled symbolic initialization");
            }
        };
        var options = new Layers.Options(17, (in, out) -> { fans.add(List.of(in, out)); return cold; }, cold);
        var input = descriptor(DataType.FLOAT32, 2, 5);
        List<Model> models = List.of(Layers.rnnCell("cell", input, 3, policy, options),
                Layers.gruCell("cell", input, 3, policy, options), Layers.lstmCell("cell", input, 3, policy, options));
        for (int i = 0; i < models.size(); i++) {
            Model model = models.get(i);
            int gates = i == 0 ? 1 : i == 1 ? 3 : 4;
            var state = descriptor(policy.parameterType(), 2, 3);
            assertEquals(i == 2 ? List.of(input, state, state) : List.of(input, state), model.inputDescriptors());
            assertEquals(i == 2 ? 2 : 1, model.outputDescriptors().size());
            for (var output : model.outputDescriptors()) assertEquals(descriptor(policy.computeType(), 2, 3), output);
            assertEquals(3, model.schema().entries().size());
            assertEquals(Shape.of(gates * 3, 5), model.schema().entry("cell/inputWeight").descriptor().shape());
            assertEquals(Shape.of(gates * 3, 3), model.schema().entry("cell/hiddenWeight").descriptor().shape());
            assertEquals(3, model.initializations().size());
            assertEquals(model.outputDescriptors(), model.forward(model.inputDescriptors().stream().map(Tensor::input).toList())
                    .stream().map(Tensor::descriptor).toList());
            assertThrows(AssertionError.class, model::initialState);
            assertTrue(fans.contains(List.of(5L, (long) gates * 3)));
            assertTrue(fans.contains(List.of(3L, (long) gates * 3)));
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void groupedConvolutionsKeepTheirSeededParameters(boolean bias) {
        var input = descriptor(DataType.FLOAT32, 1, 4, 9);
        var policy = PrecisionPolicy.FLOAT32;
        var options = new Layers.Options(73, Initializers.glorotUniform(), Initializers.uniform(-1, 1));
        var down = Layers.conv1d("down", input, 6, 3, new Conv1dAttrs(1, 0, 1, 2), bias, policy, options);
        var geometry = new SpatialOperation.TransposedConvolution(List.of(
                new SpatialOperation.TransposedConvolution.Axis(1, 1, 0, 0, 0, -1, 3)),
                SpatialOperation.PoolPadding.EXPLICIT, 2, bias);
        var up = Layers.convTranspose("up", input, 6, geometry, policy, options);

        // Seeds recorded before extracting the convolution declarations, with model seed 73.
        assertConvolutionParameters(down, "down", Shape.of(6, 2, 3), bias, 0xdc04126761bb749eL);
        assertConvolutionParameters(up, "up", Shape.of(4, 3, 3), bias, 0x08c43a07b566d9c9L);
    }

    private static void assertConvolutionParameters(Model model, String name, Shape weightShape, boolean bias, long seed) {
        String weightName = name + "/weight";
        String biasName = name + "/bias";
        assertEquals(bias ? List.of(biasName, weightName) : List.of(weightName), model.parameters());
        var state = model.initialState();
        assertParameter(state, weightName, weightShape, Initializers.glorotUniform(6, 9), seed);
        if (bias) assertParameter(state, biasName, Shape.of(6), Initializers.uniform(-1, 1), seed + 2);
    }

    @Test
    void namedSequenceAndCellKeepHistoricalInitialWeightBytes() {
        String name = "encoder/🌱";
        var options = new Layers.Options(73, Initializers.glorotUniform(), Initializers.uniform(-1, 1));
        var sequence = Model.builder().input(DataType.FLOAT32, 2, 1, 2).seed(options.seed())
                .biases(options.biases()).named(name).rnn(1).build();
        var cell = Layers.rnnCell(name, descriptor(DataType.FLOAT32, 1, 2), 1, PrecisionPolicy.FLOAT32, options);

        // FLOAT32 bits from both original seed paths, including the surrogate pair in the layer name.
        for (var state : List.of(sequence.initialState(), cell.initialState())) {
            assertInitialBytes(state, name + "/inputWeight", 0xbe752fba, 0xbec58357);
            assertInitialBytes(state, name + "/hiddenWeight", 0xbfd6fbbd);
            assertInitialBytes(state, name + "/bias", 0x3f263d68);
        }
    }

    private static void assertInitialBytes(StateSnapshot state, String name, int... floatBits) {
        assertArrayEquals(MemorySegment.ofArray(floatBits).toArray(ValueLayout.JAVA_BYTE),
                state.data(name).toArray(ValueLayout.JAVA_BYTE), name);
    }

    @Test
    void recurrentFormsKeepTheirSeededParameters() {
        var policy = PrecisionPolicy.FLOAT32;
        var options = new Layers.Options(73, Initializers.glorotUniform(), Initializers.uniform(-1, 1));
        var step = descriptor(DataType.FLOAT32, 2, 5);
        var sequence = descriptor(DataType.FLOAT32, 4, 2, 5);
        var initial = RecurrentInitialState.ZERO;
        var recurrent = new RecurrentOptions(3, SequenceLengths.FULL);
        String forward = "encoder/forward";
        assertRecurrentForms(3, Layers.rnnCell(forward, step, 3, policy, options),
                Layers.rnn(forward, sequence, recurrent, policy, options),
                Layers.bidirectionalRnn("encoder", sequence, 3, initial, false, policy, options));
        assertRecurrentForms(9, Layers.gruCell(forward, step, 3, policy, options),
                Layers.gru(forward, sequence, recurrent, policy, options),
                Layers.bidirectionalGru("encoder", sequence, 3, initial, false, policy, options));
        assertRecurrentForms(12, Layers.lstmCell(forward, step, 3, policy, options),
                Layers.lstmScan(forward, sequence, recurrent, policy, options),
                Layers.bidirectionalLstm("encoder", sequence, 3, initial, true, policy, options));

        Model unnamed = Model.builder().input(sequence).seed(73).weights((in, out) -> Initializers.zeros()).relu().lstm(3)
                .weights("layers/1", options.weights()).biases("layers/1", options.biases()).build();
        assertDirection(unnamed.initialState(), "layers/1", 12, 0x9e3779b97f4a7c5eL);
    }

    private static void assertRecurrentForms(int packed, Model cell, Model sequence, Model bidirectional) {
        assertEquals(3, cell.schema().entries().size());
        assertEquals(cell.schema(), sequence.schema());
        assertEquals(6, bidirectional.schema().entries().size());
        var both = bidirectional.initialState();
        // Historical first weight seeds for base seed 73, one per named direction.
        for (var state : List.of(cell.initialState(), sequence.initialState(), both))
            assertDirection(state, "encoder/forward", packed, 0x871136295750e236L);
        assertDirection(both, "encoder/reverse", packed, 0xfe0af82a35e9ebffL);
    }

    private static void assertDirection(StateSnapshot state, String name, int packed, long seed) {
        assertParameter(state, name + "/inputWeight", Shape.of(packed, 5), Initializers.glorotUniform(5, packed), seed);
        assertParameter(state, name + "/hiddenWeight", Shape.of(packed, 3), Initializers.glorotUniform(3, packed), seed + 1);
        assertParameter(state, name + "/bias", Shape.of(packed), Initializers.uniform(-1, 1), seed + 2);
    }

    private static void assertParameter(StateSnapshot state, String name, Shape shape, Initializer initializer, long seed) {
        var expected = new StateEntry(name, StateRole.PARAMETER, new TensorDescriptor(DataType.FLOAT32, shape));
        assertEquals(expected, state.schema().entry(name));
        assertArrayEquals(initializer.initialize(expected, seed), state.data(name).toArray(ValueLayout.JAVA_BYTE), name);
    }

    @Test
    void sameInstanceSharesParametersButFreshFactoriesDoNot() {
        var input = descriptor(DataType.FLOAT64, 2, 3);
        Model shared = Layers.linear("projection", input, 3, PrecisionPolicy.FLOAT64, 41);
        Model fresh = Layers.linear("projection", input, 3, PrecisionPolicy.FLOAT64, 41);
        assertNotSame(shared.stateInputs().get("projection/weight"), fresh.stateInputs().get("projection/weight"));
        Model tied = Model.builder().input(input).precision(PrecisionPolicy.FLOAT64)
                .then("first", shared).then("again", shared).build();
        assertEquals(2, tied.parameters().size());
        assertTrue(tied.stateInputs().values().stream().anyMatch(t -> t == shared.stateInputs().get("projection/weight")));
        Model independent = Model.builder().input(input).precision(PrecisionPolicy.FLOAT64)
                .then("first", shared).then("second", fresh).build();
        assertEquals(4, independent.parameters().size());
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void bidirectionalBoundariesKeepDirectionsSeparateAndInitialStatesTransient(PrecisionPolicy policy) {
        var input = descriptor(DataType.FLOAT32, 4, 2, 5);
        var options = Layers.Options.defaults(29);
        for (boolean lengths : List.of(false, true)) for (var initial : RecurrentInitialState.values()) {
            Model model = Layers.bidirectionalLstm("encoder", input, 3, initial, lengths, policy, options);
            var state = descriptor(policy.parameterType(), 2, 3);
            var expected = new ArrayList<>(List.of(input));
            if (lengths) expected.add(descriptor(DataType.INT64, 2));
            if (initial == RecurrentInitialState.INPUT) expected.addAll(List.of(state, state, state, state));
            assertEquals(expected, model.inputDescriptors());
            assertEquals(5, model.outputDescriptors().size());
            assertEquals(descriptor(policy.computeType(), 4, 2, 6), model.outputDescriptors().getFirst());
            assertEquals(6, model.parameters().size());
            assertNotSame(model.stateInputs().get("encoder/forward/inputWeight"), model.stateInputs().get("encoder/reverse/inputWeight"));
        }
    }

    @Test
    void wrappersDelegateConfiguredBuilderFamilies() {
        var p = PrecisionPolicy.FLOAT32;
        var options = new Layers.Options(7, (in, out) -> Initializers.ones(), Initializers.constant(.25));
        assertEquals(Shape.of(2, 4), Layers.linear("linear", descriptor(DataType.FLOAT32, 2, 3), 4, true, p, options).outputDescriptor().shape());
        assertEquals(Shape.of(2, 3, 4), Layers.embedding("embedding", descriptor(DataType.INT64, 2, 3), 5, 4, p, options).outputDescriptor().shape());
        List<Model> conv = List.of(
                Layers.conv1d("c", descriptor(DataType.FLOAT32, 2, 4, 5), 6, 3, Conv1dAttrs.defaults(), false, p, options),
                Layers.conv2d("c", descriptor(DataType.FLOAT32, 2, 4, 5, 5), 6, 3, 3, Conv2dAttrs.defaults(), false, p, options),
                Layers.conv3d("c", descriptor(DataType.FLOAT32, 2, 4, 5, 5, 5), 6, 3, 3, 3, Conv3dAttrs.defaults(), false, p, options));
        for (Model model : conv) assertEquals(List.of("c/weight"), model.parameters());
        var input = descriptor(DataType.FLOAT32, 2, 3);
        assertEquals(input, Layers.layerNorm("norm", input, Shape.of(3), 1e-5, p).outputDescriptor());
        assertEquals(input, Layers.rmsNorm("norm", input, Shape.of(3), 1e-5, p).outputDescriptor());
        assertEquals(4, Layers.batchNorm("norm", input, 1, .1, 1e-5, p).schema().entries().size());
        assertEquals(1, Layers.dropout("drop", input, .25, p, 3).schema().entries().size());
        assertEquals(input, Layers.activation("relu", input, Tensor::relu, p).outputDescriptor());
    }

    @Test
    void poolingAndSequenceFactoriesExposeUsableConfiguredBoundaries() {
        var p = PrecisionPolicy.FLOAT32;
        List<Model> pools = List.of(
                Layers.maxPool1d("pool", descriptor(DataType.FLOAT32, 2, 3, 4), new MaxPool1dAttrs(2, 2, 0, 1, false), p),
                Layers.averagePool1d("pool", descriptor(DataType.FLOAT32, 2, 3, 4), new AveragePool1dAttrs(2, 2, 0, 1, false), p),
                Layers.maxPool2d("pool", descriptor(DataType.FLOAT32, 2, 3, 4, 4), new MaxPool2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false), p),
                Layers.averagePool2d("pool", descriptor(DataType.FLOAT32, 2, 3, 4, 4), new AveragePool2dAttrs(2, 2, 2, 2, 0, 0, 1, 1, false), p),
                Layers.maxPool3d("pool", descriptor(DataType.FLOAT32, 2, 3, 4, 4, 4), new MaxPool3dAttrs(2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, false), p),
                Layers.averagePool3d("pool", descriptor(DataType.FLOAT32, 2, 3, 4, 4, 4), new AveragePool3dAttrs(2, 2, 2, 2, 2, 2, 0, 0, 0, 1, 1, 1, false), p));
        for (Model model : pools) {
            assertTrue(model.schema().entries().isEmpty());
            assertEquals(model.outputDescriptor(), model.forward(Tensor.input(model.inputDescriptor())).descriptor());
        }
        var input = descriptor(DataType.FLOAT32, 4, 2, 5);
        var recurrent = new RecurrentOptions(3, RecurrentDirection.REVERSE, RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT);
        var options = Layers.Options.defaults(19);
        List<Model> sequences = List.of(
                Layers.rnn("sequence", input, 3, p, 19), Layers.gru("sequence", input, 3, p, 19),
                Layers.lstm("sequence", input, 3, p, 19), Layers.rnnScan("sequence", input, recurrent, p, options),
                Layers.gruScan("sequence", input, recurrent, p, options), Layers.lstmScan("sequence", input, recurrent, p, options));
        for (Model model : sequences) {
            assertEquals(descriptor(DataType.FLOAT32, 4, 2, 3), model.outputDescriptor());
            assertEquals(3, model.parameters().size());
            assertEquals(model.outputDescriptor(), model.forward(model.inputDescriptors().stream().map(Tensor::input).toList()).getFirst().descriptor());
        }
        assertEquals(4, sequences.getLast().inputDescriptors().size());
        var full = new RecurrentOptions(3, SequenceLengths.FULL);
        assertEquals(List.of(input), Layers.gru("sequence", input, full, p, options).inputDescriptors());
        assertEquals(List.of(input, descriptor(DataType.INT64, 2)),
                Layers.gruScan("sequence", input, full, p, options).inputDescriptors());
        assertEquals(sequences.getLast().inputDescriptors(),
                Layers.lstm("sequence", input, recurrent, p, options).inputDescriptors());
    }

    @Test
    void cellsRejectWrongRankAndImplicitFloat64Narrowing() {
        assertThrows(IllegalArgumentException.class, () -> Layers.gruCell("cell", descriptor(DataType.FLOAT32, 2, 3, 4), 3, PrecisionPolicy.FLOAT32, 0));
        assertThrows(IllegalArgumentException.class, () -> Layers.gruCell("cell", descriptor(DataType.INT64, 2, 3), 3, PrecisionPolicy.FLOAT32, 0));
        assertThrows(IllegalArgumentException.class, () -> Layers.gruCell("cell", descriptor(DataType.FLOAT64, 2, 3), 3, PrecisionPolicy.FLOAT32, 0));
    }

    @Test
    void recurrentFactoriesKeepInputLimitsOfSequenceModels() {
        assertThrows(IllegalArgumentException.class, () -> Layers.gruCell("cell",
                descriptor(DataType.FLOAT8_E4M3, 2, 3), 3, PrecisionPolicy.FLOAT32, 0));
        assertThrows(ArithmeticException.class, () -> Layers.bidirectionalRnn("encoder",
                descriptor(DataType.FLOAT32, Long.MAX_VALUE, 2, 1), 1, PrecisionPolicy.FLOAT32, 0));
    }
}
