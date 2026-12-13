package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.Layers;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.layers.transformer.Attention;
import io.github.pho001.synaptik.nn.layers.transformer.FeedForward;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.RecurrentDirection;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class FluentTransformerTest {
    @Test void feedForwardAppliesNamedBiasOnlyWhenEnabled() {
        assertBlockBias("ff", bias -> Model.builder().input(DataType.FLOAT32, 1, 2, 4)
                        .named("ff").feedForward(7, options -> options.activation(FeedForward.Activation.SWIGLU).bias(bias)),
                List.of("ff/gate/bias", "ff/output/bias", "ff/value/bias"));
    }

    @Test void selfAttentionAppliesNamedBiasOnlyWhenEnabled() {
        assertBlockBias("self", bias -> Model.builder().input(DataType.FLOAT32, 1, 2, 4)
                        .named("self").selfAttention(2, options -> options.bias(bias)),
                List.of("self/key/bias", "self/output/bias", "self/query/bias", "self/value/bias"));
    }

    @Test void crossAttentionAppliesNamedBiasOnlyWhenEnabled() {
        var input = descriptor(DataType.FLOAT32, 1, 2, 4);
        assertBlockBias("cross", bias -> Model.builder().input(input).input("k", input).input("v", input)
                        .named("cross").crossAttention(2, "k", "v", options -> options.bias(bias)),
                List.of("cross/key/bias", "cross/output/bias", "cross/query/bias", "cross/value/bias"));
    }

    private static void assertBlockBias(String name, Function<Boolean, ModelBuilder> configure, List<String> expectedBiases) {
        var withoutBias = configure.apply(false).biases(Initializers.ones());
        assertTrue(withoutBias.build().parameters().stream().noneMatch(p -> p.endsWith("/bias")));

        var model = configure.apply(true).biases(name, Initializers.constant(3)).build();
        assertEquals(expectedBiases, model.parameters().stream().filter(p -> p.endsWith("/bias")).toList());
        var state = model.initialState();
        for (String bias : expectedBiases) {
            for (float value : state.data(bias).toArray(ValueLayout.JAVA_FLOAT_UNALIGNED)) assertEquals(3f, value, bias);
        }

        withoutBias.biases(name, Initializers.ones());
        var error = assertThrows(IllegalArgumentException.class, withoutBias::build);
        assertTrue(error.getMessage().contains("'" + name + "'"), error::getMessage);
    }

    @Test void optionsResolveOnlyAtBuildUsingFinalPrecisionSeedAndNamedInitializers() {
        var observed = new ArrayList<FeedForward.Options>();
        var builder = Model.builder().input(DataType.FLOAT32, 1, 2, 4)
                .named("ff").feedForward(7, options -> { observed.add(options); return options; });
        assertTrue(observed.isEmpty());
        builder.precision(PrecisionPolicy.FLOAT64).seed(93)
                .weights((in, out) -> Initializers.constant(.25)).biases(Initializers.constant(.5))
                .weights("ff", (in, out) -> Initializers.constant(.75));
        Model first = builder.build();
        assertEquals(1, observed.size());
        assertEquals(PrecisionPolicy.FLOAT64, observed.getFirst().precision());
        assertEquals(PrecisionPolicy.FLOAT64, first.precision());
        assertEquals(new TensorDescriptor(DataType.FLOAT64, Shape.of(1, 2, 4)), first.outputDescriptor());
        var initial = first.initialState();
        for (var entry : first.schema().entries()) {
            double expected = entry.name().endsWith("/weight") ? .75 : .5;
            for (double value : initial.data(entry.name()).toArray(ValueLayout.JAVA_DOUBLE_UNALIGNED)) assertEquals(expected, value);
        }
        Model second = builder.seed(94).build();
        assertEquals(2, observed.size());
        assertEquals(1, observed.get(1).initialization().seed() - observed.getFirst().initialization().seed());
        assertNotSame(first.stateInputs().values().iterator().next(), second.stateInputs().values().iterator().next());
        assertEquals("ff", first.layers().getFirst().name());
        assertEquals("FeedForward", first.layers().getFirst().kind());
        assertEquals(first.parameters().size(), first.layers().getFirst().stateNames().size());
    }

    @Test void namedInputsSnapshotAfterLengthsAndBeforeInferredRecurrentState() {
        var features = descriptor(DataType.FLOAT64, 3, 2, 4);
        var side = descriptor(DataType.BOOL, 2, 3);
        var builder = Model.builder().input(features).input("valid", side)
                .rnn(new RecurrentOptions(4, RecurrentDirection.FORWARD, RecurrentInitialState.INPUT, SequenceLengths.SHARED_INPUT));
        Model first = builder.build();
        assertEquals(List.of(features, descriptor(DataType.INT64, 2), side, descriptor(DataType.FLOAT64, 2, 4)),
                first.inputDescriptors());
        Model second = builder.input("unused", descriptor(DataType.INT32, 1)).build();
        assertEquals(4, first.inputDescriptors().size());
        assertEquals(descriptor(DataType.INT32, 1), second.inputDescriptors().get(3));
        assertEquals(descriptor(DataType.FLOAT64, 2, 4), second.inputDescriptors().get(4));
        Model legacy = Model.builder().input(features).rnn(new RecurrentOptions(4, SequenceLengths.SHARED_INPUT)).build();
        assertEquals(List.of(features, descriptor(DataType.INT64, 2)), legacy.inputDescriptors());
    }

    @Test void symbolicSideInputsRemainFreshAcrossForwardsAndExplicitStateSubstitution() {
        var b = new DynamicDimension("B");
        var t = new DynamicDimension("T");
        var input = new TensorDescriptor(DataType.FLOAT64, Shape.ofDimensions(b, t, new StaticDimension(4)));
        Model child = Model.define(PrecisionPolicy.FLOAT64, List.of(input, input), new StateSchema(List.of()), Map.of(),
                (values, state, mode) -> ForwardResult.of(values.getFirst().mul(values.get(1))));
        Model model = Model.builder().input(input).input("side", input)
                .then("first", child, "side").then("second", child, "side").linear(2).build();
        Tensor x = Tensor.input(input), side = Tensor.input(input);
        Tensor first = model.forward(List.of(x, side)).getFirst();
        var gradient = first.sum().backward();
        assertTrue(gradient.asMap().containsKey(x));
        assertTrue(gradient.asMap().containsKey(side));
        Tensor nextX = Tensor.input(input), nextSide = Tensor.input(input);
        var state = new java.util.LinkedHashMap<String, Tensor>();
        model.stateInputs().forEach((name, value) -> state.put(name, Tensor.input(value.descriptor())));
        Tensor next = model.forward(List.of(nextX, nextSide), state, ForwardMode.TRAINING).output();
        var nextGradient = next.sum().backward();
        assertTrue(nextGradient.asMap().containsKey(nextX));
        assertTrue(nextGradient.asMap().containsKey(nextSide));
        assertFalse(nextGradient.asMap().containsKey(x));
        assertFalse(nextGradient.asMap().containsKey(side));
        for (Tensor value : state.values()) assertTrue(nextGradient.asMap().containsKey(value));
    }

    @Test void rejectsAmbiguousOrIncompatibleSingleStreamBoundaries() {
        var input = descriptor(DataType.FLOAT32, 1, 2, 4);
        var valid = descriptor(DataType.BOOL, 1, 2);
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(input)
                .input("mask", valid).input("mask", valid));
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(input).input("bad//name", valid));
        Model child = Attention.self("a", input, Attention.Options.defaults(2, PrecisionPolicy.FLOAT32, 0)
                .mask(Attention.Mask.PADDING));
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(input).then("a", child));
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(input)
                .then("a", child, "missing").build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(input)
                .input("mask", descriptor(DataType.INT32, 1, 2)).then("a", child, "mask").build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(input)
                .input("mask", descriptor(DataType.BOOL, 1, 3)).then("a", child, "mask").build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(input)
                .selfAttention(2, options -> options.returnWeights(true)).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(input).input("k", input).input("v", input)
                .crossAttention(2, "k", "v", options -> options.returnWeights(true)).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(input)
                .selfAttention(2, options -> Attention.Options.defaults(2, PrecisionPolicy.FLOAT64, 0)).build());
    }

    @Test void reusedFrozenMultiInputChildrenKeepCanonicalParametersAndSummary() {
        var input = descriptor(DataType.FLOAT64, 1, 2, 4);
        Model child = Attention.self("attention", input, Attention.Options.defaults(2, PrecisionPolicy.FLOAT64, 3)
                .mask(Attention.Mask.PADDING)).withTrainableParameters(List.of());
        Model model = Model.builder().input(input).input("valid", descriptor(DataType.BOOL, 1, 2))
                .then("one", child, "valid").then("two", child, "valid").build();
        assertEquals(child.parameters().size(), model.parameters().size());
        assertTrue(model.trainableParameters().isEmpty());
        assertEquals(child.summary().parameterCount(), model.summary().parameterCount());
        assertEquals(model.layers().getFirst().stateNames(), model.layers().getLast().stateNames());
        assertEquals(List.of(input, descriptor(DataType.BOOL, 1, 2)), model.layers().getFirst().inputs());
    }

    @Test void fluentPositionsAndTransformerVariantsKeepDeclaredInputOrder() {
        var input = descriptor(DataType.FLOAT64, 1, 2, 4);
        var valid = descriptor(DataType.BOOL, 1, 2);
        var positions = descriptor(DataType.INT64, 1, 2);
        Model model = Model.builder().input(input).input("valid", valid).input("positions", positions)
                .input("memory", descriptor(DataType.FLOAT64, 1, 3, 6)).input("memoryValid", descriptor(DataType.BOOL, 1, 3))
                .learnedPositions(8, "positions", "valid")
                .selfAttention(2, options -> options.mask(Attention.Mask.PADDING), "valid")
                .transformerEncoder(2, 8, options -> options.paddingMask(true), "valid")
                .transformerDecoder(2, 8, options -> options.paddingMask(true), "valid")
                .transformerDecoder(2, 8, "memory", options -> options.paddingMask(true), "valid", "memoryValid")
                .feedForward(8, FeedForward.Activation.SWIGLU).build();
        assertEquals(List.of(input, valid, positions, descriptor(DataType.FLOAT64, 1, 3, 6),
                descriptor(DataType.BOOL, 1, 3)), model.inputDescriptors());
        assertEquals(input, model.outputDescriptor());
        assertEquals(6, model.layers().size());
        Model rotary = Model.builder().input(DataType.FLOAT64, 1, 2, 3, 4)
                .input("positions", descriptor(DataType.INT64, 1, 3)).input("valid", descriptor(DataType.BOOL, 1, 3))
                .rotaryPositions(10000, "positions", "valid").build();
        assertTrue(rotary.schema().entries().isEmpty());
        assertEquals("RotaryPositions", rotary.layers().getFirst().kind());
    }

    private static TensorDescriptor descriptor(DataType type, long... shape) {
        return new TensorDescriptor(type, Shape.of(shape));
    }
}
