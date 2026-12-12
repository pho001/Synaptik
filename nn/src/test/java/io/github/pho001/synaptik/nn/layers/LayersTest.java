package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.recurrent.Recurrent;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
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
import java.util.Set;
import java.util.function.Supplier;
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
        List<Model> models = List.of(Recurrent.rnnCell("cell", input, 3, policy, options),
                Recurrent.gruCell("cell", input, 3, policy, options), Recurrent.lstmCell("cell", input, 3, policy, options));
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
            var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
            assertEquals(model.outputDescriptors(), model.forward(inputs).stream().map(Tensor::descriptor).toList());
            assertThrows(IllegalArgumentException.class, () -> model.forward(inputs.subList(0, inputs.size() - 1)));
            assertThrows(AssertionError.class, model::initialState);
            assertTrue(fans.contains(List.of(5L, (long) gates * 3)));
            assertTrue(fans.contains(List.of(3L, (long) gates * 3)));
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void groupedConvolutionsKeepTheirSeededParameters(boolean bias) {
        var input = descriptor(DataType.FLOAT32, 1, 4, 9);
        Supplier<ModelBuilder> layer = () -> Model.builder().input(input).precision(PrecisionPolicy.FLOAT32)
                .seed(73).biases(Initializers.uniform(-1, 1));
        var down = layer.get().named("down").conv1d(6, 3, new Conv1dAttrs(1, 0, 1, 2), bias).build();
        var geometry = new SpatialOperation.TransposedConvolution(List.of(
                new SpatialOperation.TransposedConvolution.Axis(1, 1, 0, 0, 0, -1, 3)),
                SpatialOperation.PoolPadding.EXPLICIT, 2, bias);
        var up = layer.get().named("up").convTranspose(6, geometry).build();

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

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void oneStepConvolutionsKeepFactoryDtypesAndInitialBytes(boolean bias) {
        var geometry = new SpatialOperation.TransposedConvolution(List.of(
                new SpatialOperation.TransposedConvolution.Axis(1, 1, 0, 0, 0, -1, 1)),
                SpatialOperation.PoolPadding.EXPLICIT, 2, bias);
        var models = List.of(
                scopedConvolution(1, 4, 3).conv1d(2, 1, new Conv1dAttrs(1, 0, 1, 2), bias).build(),
                scopedConvolution(1, 4, 3, 3).conv2d(2, 1, 1, new Conv2dAttrs(1, 1, 0, 0, 1, 1, 2), bias).build(),
                scopedConvolution(1, 4, 3, 3, 3).conv3d(2, 1, 1, 1,
                        new Conv3dAttrs(1, 1, 1, 0, 0, 0, 1, 1, 1, 2), bias).build(),
                scopedConvolution(1, 4, 3).convTranspose(2, geometry).build());

        // All four original factories used the same scoped seed and fans for these unit kernels.
        long[] weights = {0x3fe244f0401eacb6L, 0x3fedff5de9330657L, 0x3ff17265ea7047b6L, 0x3fb6eb3b0cf3ea69L};
        long[] biases = {0x3feaf86bd41bd6b6L, 0x3fdf31783a042768L};
        for (var model : models) {
            assertEquals(DataType.FLOAT32, model.inputDescriptor().dataType());
            assertEquals(DataType.FLOAT64, model.outputDescriptor().dataType());
            assertEquals(model.outputDescriptor(), model.forward(Tensor.input(model.inputDescriptor())).descriptor());
            assertEquals("2", model.structure().children().getFirst().attributes().get("groups"));
            assertEquals(bias ? List.of("encoder/conv/bias", "encoder/conv/weight") : List.of("encoder/conv/weight"),
                    model.parameters());
            var state = model.initialState();
            assertArrayEquals(weights, state.data("encoder/conv/weight").toArray(ValueLayout.JAVA_LONG_UNALIGNED));
            if (bias) assertArrayEquals(biases, state.data("encoder/conv/bias").toArray(ValueLayout.JAVA_LONG_UNALIGNED));
        }
    }

    private static ModelBuilder scopedConvolution(long... inputShape) {
        return Model.builder().input(DataType.FLOAT32, inputShape).precision(PrecisionPolicy.FLOAT64)
                .seed(73).biases(Initializers.uniform(-1, 1)).named("encoder/conv");
    }

    @Test
    void namedSequenceAndCellKeepHistoricalInitialWeightBytes() {
        String name = "encoder/🌱";
        var options = new Layers.Options(73, Initializers.glorotUniform(), Initializers.uniform(-1, 1));
        var sequence = Model.builder().input(DataType.FLOAT32, 2, 1, 2).seed(options.seed())
                .biases(options.biases()).named(name).rnn(1).build();
        var cell = Recurrent.rnnCell(name, descriptor(DataType.FLOAT32, 1, 2), 1, PrecisionPolicy.FLOAT32, options);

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

    @Test void configuredEmbeddingKeepsItsScopedInitialBytesAndDescriptors() {
        var ids = descriptor(DataType.INT32, 2, 3);
        var model = Model.builder().input(ids).precision(PrecisionPolicy.MIXED_BFLOAT16).seed(41)
                .weights((in, out) -> Initializers.uniform(-.25, .25))
                .named("encoder/tokens").embedding(3, 2).build();
        assertEquals(List.of(ids), model.inputDescriptors());
        assertEquals(descriptor(DataType.FLOAT32, 2, 3, 2), model.outputDescriptor());
        assertEquals(List.of("encoder/tokens/weight"), model.parameters());
        assertEquals(descriptor(DataType.FLOAT32, 3, 2), model.schema().entry("encoder/tokens/weight").descriptor());
        // Full table recorded before removing the factory overload that accepted Layers.Options.
        assertInitialBytes(model.initialState(), "encoder/tokens/weight",
                0xbe16a292, 0x3d5970cc, 0x3e01c1eb, 0xbd79082e, 0xbe4e734b, 0x3e236531);
    }

    // Bits recorded with Layers.linear, seed 41 and the custom initializers below.
    private static Layers.Options projectionInitialization() {
        return new Layers.Options(41, (in, out) -> Initializers.uniform(-.25, .25), Initializers.uniform(-.5, .5));
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void attentionProjectionsKeepTheirNamedInitialBytes(boolean bias) {
        var query = descriptor(DataType.FLOAT32, 1, 2, 1);
        var memory = descriptor(DataType.FLOAT32, 1, 3, 1);
        var options = Attention.Options.defaults(1, PrecisionPolicy.MIXED_BFLOAT16, 41)
                .bias(bias).initialization(projectionInitialization());
        for (var model : List.of(Attention.self("block/attention", query, options),
                Attention.cross("block/attention", query, memory, memory, options))) {
            assertEquals(bias ? 8 : 4, model.parameters().size());
            var state = model.initialState();
            assertInitialBytes(state, "block/attention/query/weight", 0x3e3d8a25);
            assertInitialBytes(state, "block/attention/key/weight", 0xbe2605f4);
            assertInitialBytes(state, "block/attention/value/weight", 0xba3ac5b2);
            assertInitialBytes(state, "block/attention/output/weight", 0xbe54460f);
            if (bias) {
                assertInitialBytes(state, "block/attention/query/bias", 0xbee35649);
                assertInitialBytes(state, "block/attention/key/bias", 0x3da58280);
                assertInitialBytes(state, "block/attention/value/bias", 0x3d8a9964);
                assertInitialBytes(state, "block/attention/output/bias", 0xbe8079b3);
            }
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void feedForwardProjectionsKeepTheirNamedInitialBytes(boolean bias) {
        var input = descriptor(DataType.FLOAT32, 1, 2, 1);
        var options = FeedForward.Options.defaults(2, PrecisionPolicy.MIXED_BFLOAT16, 41)
                .bias(bias).initialization(projectionInitialization());
        for (var activation : FeedForward.Activation.values()) {
            var model = FeedForward.create("block/mlp", input, options.activation(activation));
            boolean gated = activation == FeedForward.Activation.SWIGLU;
            assertEquals((gated ? 3 : 2) * (bias ? 2 : 1), model.parameters().size());
            var state = model.initialState();
            assertInitialBytes(state, "block/mlp/value/weight", 0x3bcdea7b, 0xbd960255);
            assertInitialBytes(state, "block/mlp/output/weight", 0xbc454e93, 0x3e3ac223);
            if (gated) assertInitialBytes(state, "block/mlp/gate/weight", 0x3dc6e11c, 0x3d2bb6ae);
            if (bias) {
                assertInitialBytes(state, "block/mlp/value/bias", 0x3eb3ca55, 0x3d5158c4);
                assertInitialBytes(state, "block/mlp/output/bias", 0xbeb3d553);
                if (gated) assertInitialBytes(state, "block/mlp/gate/bias", 0xbef3d730, 0x3ee603f4);
            }
        }
    }

    @Test
    void recurrentFormsKeepTheirSeededParameters() {
        var policy = PrecisionPolicy.FLOAT32;
        var options = new Layers.Options(73, Initializers.glorotUniform(), Initializers.uniform(-1, 1));
        var step = descriptor(DataType.FLOAT32, 2, 5);
        var sequence = descriptor(DataType.FLOAT32, 4, 2, 5);
        var initial = RecurrentInitialState.ZERO;
        String forward = "encoder/forward";
        Supplier<ModelBuilder> builder = () -> Model.builder().input(sequence).precision(policy).seed(options.seed())
                .weights(options.weights()).biases(options.biases()).named(forward);
        assertRecurrentForms(3, Recurrent.rnnCell(forward, step, 3, policy, options),
                builder.get().rnn(3).build(),
                Recurrent.bidirectionalRnn("encoder", sequence, 3, initial, SequenceLengths.FULL, policy, options));
        assertRecurrentForms(9, Recurrent.gruCell(forward, step, 3, policy, options),
                builder.get().gru(3).build(),
                Recurrent.bidirectionalGru("encoder", sequence, 3, initial, SequenceLengths.FULL, policy, options));
        assertRecurrentForms(12, Recurrent.lstmCell(forward, step, 3, policy, options),
                builder.get().lstm(new RecurrentOptions(3, SequenceLengths.SHARED_INPUT)).build(),
                Recurrent.bidirectionalLstm("encoder", sequence, 3, initial, SequenceLengths.SHARED_INPUT, policy, options));

        Model unnamed = Model.builder().input(sequence).seed(73).weights((in, out) -> Initializers.zeros()).relu().lstm(3)
                .weights("layers/1", options.weights()).biases("layers/1", options.biases()).build();
        assertDirection(unnamed.initialState(), "layers/1", 12, 0x9e3779b97f4a7c5eL);
    }

    private static void assertRecurrentForms(int packed, Model cell, Model sequence, Model bidirectional) {
        assertEquals(3, cell.schema().entries().size());
        assertEquals(cell.schema(), sequence.schema());
        assertEquals(6, bidirectional.schema().entries().size());
        for (String parameter : List.of("inputWeight", "hiddenWeight", "bias")) {
            assertNotSame(bidirectional.stateInputs().get("encoder/forward/" + parameter),
                    bidirectional.stateInputs().get("encoder/reverse/" + parameter), parameter);
        }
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
    void reusingALinearModelSharesParametersAndBuildingAnotherCreatesFreshLeaves() {
        var input = descriptor(DataType.FLOAT64, 2, 3);
        Supplier<Model> projection = () -> Model.builder().input(input).precision(PrecisionPolicy.FLOAT64).seed(41)
                .named("projection").linear(3).build();
        Model shared = projection.get();
        Model fresh = projection.get();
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
        for (var lengths : SequenceLengths.values()) for (var initial : RecurrentInitialState.values()) {
            Model model = Recurrent.bidirectionalLstm("encoder", input, 3, initial, lengths, policy, options);
            var state = descriptor(policy.parameterType(), 2, 3);
            var expected = new ArrayList<>(List.of(input));
            if (lengths == SequenceLengths.SHARED_INPUT) expected.add(descriptor(DataType.INT64, 2));
            if (initial == RecurrentInitialState.INPUT) expected.addAll(List.of(state, state, state, state));
            assertEquals(expected, model.inputDescriptors());
            assertEquals(5, model.outputDescriptors().size());
            assertEquals(descriptor(policy.computeType(), 4, 2, 6), model.outputDescriptors().getFirst());
            assertEquals(6, model.parameters().size());
            assertNotSame(model.stateInputs().get("encoder/forward/inputWeight"), model.stateInputs().get("encoder/reverse/inputWeight"));
        }
    }

    @Test
    void oneStepNormalizationsKeepFactoryStateAndBoundary() {
        var input = descriptor(DataType.FLOAT16, 3, 2, 2);
        var policy = PrecisionPolicy.FLOAT32;
        var name = "encoder/norm";
        Supplier<ModelBuilder> step = () -> Model.builder().input(input).precision(policy)
                .seed(17).biases(Initializers.uniform(-1, 1)).named(name);
        var batch = step.get().batchNorm(1, .25, .001).build();
        var rms = step.get().rmsNorm(Shape.of(2), .001).build();
        var scale = name + "/scale";
        var bias = name + "/bias";
        var mean = name + "/runningMean";
        var variance = name + "/runningVariance";
        for (var model : List.of(batch, rms, step.get().layerNorm(Shape.of(2), .001).build(),
                step.get().groupNorm(2, .001).build(), step.get().instanceNorm(.001).build())) {
            assertEquals(List.of(input), model.inputDescriptors());
            assertEquals(List.of(descriptor(DataType.FLOAT32, 3, 2, 2)), model.outputDescriptors());
            assertEquals(model == rms ? List.of(scale) : List.of(bias, scale), model.parameters());
            var state = model.initialState();
            var buffers = state.schema().entries().stream().filter(entry -> entry.role() == StateRole.BUFFER)
                    .map(StateEntry::name).toList();
            assertEquals(model == batch ? List.of(mean, variance) : List.of(), buffers);
            assertInitialBytes(state, scale, 0x3f800000, 0x3f800000);
            // Recorded from the original factories for this name and seed.
            if (model != rms) assertInitialBytes(state, bias, 0x3ec1ee9d, 0xbcf6c980);
            var x = Tensor.input(input);
            assertTrue(model.forward(x, ForwardMode.INFERENCE).updates().isEmpty());
            assertEquals(Set.copyOf(buffers), model.forward(x, ForwardMode.TRAINING).updates().keySet());
        }
        var state = batch.initialState();
        assertInitialBytes(state, mean, 0, 0);
        assertInitialBytes(state, variance, 0x3f800000, 0x3f800000);
    }

    @Test
    void wrappersDelegateConfiguredBuilderFamilies() {
        var p = PrecisionPolicy.FLOAT32;
        var input = descriptor(DataType.FLOAT32, 2, 3);
        assertEquals(1, Layers.dropout("drop", input, .25, p, 3).schema().entries().size());
        assertEquals(input, Layers.activation("relu", input, Tensor::relu, p).outputDescriptor());
    }

    @Test
    void poolingFactoriesExposeUsableConfiguredBoundaries() {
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
    }

    @Test
    void oneStepSequencesKeepFactoryDescriptorsAndInitialBytes() {
        var features = descriptor(DataType.FLOAT32, 4, 2, 1);
        var hidden = descriptor(DataType.FLOAT32, 2, 1);
        var lengths = descriptor(DataType.INT64, 2);
        var policy = PrecisionPolicy.MIXED_BFLOAT16;
        var init = new Layers.Options(73, (in, out) -> Initializers.uniform(-.25, .25), Initializers.uniform(-1, 1));
        var full = new RecurrentOptions(1, RecurrentDirection.REVERSE, RecurrentInitialState.INPUT, SequenceLengths.FULL);
        var shared = new RecurrentOptions(1, RecurrentDirection.REVERSE, RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT);
        var rnn = Model.builder().input(features).precision(policy).seed(73).named("sequence").rnn(1).build();
        var gru = Model.builder().input(features).precision(policy).seed(init.seed()).weights(init.weights())
                .biases(init.biases()).named("encoder/gru").gru(full).build();
        var lstm = Model.builder().input(features).precision(policy).seed(init.seed()).weights(init.weights())
                .biases(init.biases()).named("encoder/lstm").lstm(shared).build();

        assertEquals(List.of(features), rnn.inputDescriptors());
        assertEquals(List.of(features, hidden), gru.inputDescriptors());
        assertEquals(List.of(features, lengths, hidden, hidden), lstm.inputDescriptors());
        var outputs = List.of(descriptor(DataType.BFLOAT16, 4, 2, 1));
        for (Model model : List.of(rnn, gru, lstm)) {
            assertEquals(outputs, model.outputDescriptors());
            assertEquals(3, model.parameters().size());
            assertEquals(outputs, model.forward(model.inputDescriptors().stream().map(Tensor::input).toList())
                    .stream().map(Tensor::descriptor).toList());
        }

        // FLOAT32 parameter bits recorded from the three standalone factories at seed 73.
        var rnnState = rnn.initialState();
        assertInitialBytes(rnnState, "sequence/inputWeight", 0x3e143dfd);
        assertInitialBytes(rnnState, "sequence/hiddenWeight", 0xbf694fec);
        assertInitialBytes(rnnState, "sequence/bias", 0);
        var gruState = gru.initialState();
        assertInitialBytes(gruState, "encoder/gru/inputWeight", 0x3e2e82a2, 0xbe045cf7, 0xbba10a09);
        assertInitialBytes(gruState, "encoder/gru/hiddenWeight", 0x3c82361f, 0xbdf8a314, 0x3e76f384);
        assertInitialBytes(gruState, "encoder/gru/bias", 0xbe6c4748, 0xbed9d53a, 0x3e9230fa);
        var lstmState = lstm.initialState();
        assertInitialBytes(lstmState, "encoder/lstm/inputWeight", 0xbdaf3d92, 0x3e5b1c78, 0x3dcffa35, 0xbde0c956);
        assertInitialBytes(lstmState, "encoder/lstm/hiddenWeight", 0x3e0790bf, 0x3d8e4de6, 0xbe0d5a87, 0x3df7378c);
        assertInitialBytes(lstmState, "encoder/lstm/bias", 0xbf3fc456, 0xbf101ff6, 0xbeba26ee, 0xbf4d0be7);
    }

    @Test
    void cellsRejectWrongRankAndImplicitFloat64Narrowing() {
        var init = Layers.Options.defaults(0);
        for (var invalid : List.of(descriptor(DataType.FLOAT32, 2, 3, 4),
                descriptor(DataType.INT64, 2, 3), descriptor(DataType.FLOAT64, 2, 3))) {
            assertThrows(IllegalArgumentException.class,
                    () -> Recurrent.gruCell("cell", invalid, 3, PrecisionPolicy.FLOAT32, init));
        }
    }

    @Test
    void recurrentFactoriesKeepInputLimitsOfSequenceModels() {
        assertThrows(IllegalArgumentException.class, () -> Recurrent.gruCell("cell",
                descriptor(DataType.FLOAT8_E4M3, 2, 3), 3, PrecisionPolicy.FLOAT32, Layers.Options.defaults(0)));
        assertThrows(ArithmeticException.class, () -> Recurrent.bidirectionalRnn("encoder",
                descriptor(DataType.FLOAT32, Long.MAX_VALUE, 2, 1), 1, RecurrentInitialState.ZERO, SequenceLengths.FULL,
                PrecisionPolicy.FLOAT32, Layers.Options.defaults(0)));
    }
}
