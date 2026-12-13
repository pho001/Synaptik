package io.github.pho001.synaptik.nn.layers.transformer;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.*;

class AttentionTest {
    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void crossFactoryInfersEachProjectionFanAndDeclaresColdCanonicalState(PrecisionPolicy policy) {
        var fans = new ArrayList<List<Long>>();
        Initializer cold = new Initializer() {
            @Override public byte[] initialize(StateEntry entry, long seed) { throw new AssertionError("host initialization during construction"); }
            @Override public Tensor initialize(Shape shape, DataType type, long seed) { throw new AssertionError("symbolic initialization during construction"); }
        };
        var initialization = new InitializationOptions(19, (in, out) -> { fans.add(List.of(in, out)); return cold; }, cold);
        var q = descriptor(DataType.FLOAT32, 2, 3, 4);
        var k = descriptor(DataType.FLOAT32, 2, 5, 6);
        var v = descriptor(DataType.FLOAT32, 2, 5, 7);
        Model model = Attention.cross("a", q, k, v, Attention.Options.defaults(2, policy, 19)
                .mask(Attention.Mask.PADDING).returnWeights(true).dropout(.2).initialization(initialization));
        assertEquals(List.of(List.of(4L, 4L), List.of(6L, 4L), List.of(7L, 4L), List.of(4L, 4L)), fans);
        assertEquals(List.of(q, k, v, descriptor(DataType.BOOL, 2, 3), descriptor(DataType.BOOL, 2, 5)), model.inputDescriptors());
        assertEquals(List.of(descriptor(policy.computeType(), 2, 3, 4), descriptor(policy.computeType(), 2, 2, 3, 5)), model.outputDescriptors());
        assertEquals(8, model.parameters().size());
        assertEquals(model.parameters(), model.trainableParameters());
        assertEquals(9, model.schema().entries().size());
        assertEquals(StateRole.RNG, model.schema().entry("a/dropout/rng").role());
        assertEquals(descriptor(DataType.INT64, 2), model.schema().entry("a/dropout/rng").descriptor());
        for (String name : model.parameters()) assertEquals(policy.parameterType(), model.stateInputs().get(name).descriptor().dataType());
        assertEquals(Shape.of(4, 6), model.stateInputs().get("a/key/weight").descriptor().shape());
        assertEquals(Shape.of(4, 7), model.stateInputs().get("a/value/weight").descriptor().shape());
        List<Tensor> inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        assertTrue(model.forward(inputs, ForwardMode.INFERENCE).updates().isEmpty());
        assertEquals(List.of("a/dropout/rng"), List.copyOf(model.forward(inputs, ForwardMode.TRAINING).updates().keySet()));
        assertEquals(model.outputDescriptors(), model.forward(inputs, ForwardMode.TRAINING).outputs().stream().map(Tensor::descriptor).toList());
        assertThrows(AssertionError.class, model::initialState);
    }

    @Test
    void symbolicCrossGeometryKeepsBatchAndDifferentQueryKeyTimesInMaskAbi() {
        var b = new DynamicDimension("B"); var q = new DynamicDimension("Q"); var k = new DynamicDimension("K");
        var query = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(b, q, new StaticDimension(4)));
        var key = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(b, k, new StaticDimension(2)));
        var value = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(b, k, new StaticDimension(3)));
        Model model = Attention.cross("a", query, key, value, Attention.Options.defaults(2, PrecisionPolicy.MIXED_BFLOAT16, 1)
                .mask(Attention.Mask.ATTENTION).causal(true).rotary(true).returnWeights(true));
        Shape expectedWeights = Shape.ofDimensions(b, new StaticDimension(2), q, k);
        assertEquals(new TensorDescriptor(DataType.BOOL, expectedWeights), model.inputDescriptors().getLast());
        assertEquals(new TensorDescriptor(DataType.BFLOAT16, expectedWeights), model.outputDescriptors().getLast());
        assertEquals(query.shape(), model.outputDescriptors().getFirst().shape());
        assertEquals(8, model.schema().entries().size());
    }

    @Test
    void defaultFastPathHasNoRngAndIndependentFactoryCallsDoNotTieParameters() {
        var input = descriptor(DataType.FLOAT32, 1, 2, 4);
        var options = Attention.Options.defaults(2, PrecisionPolicy.FLOAT32, 2).bias(false);
        Model first = Attention.self("a", input, options), second = Attention.self("a", input, options);
        assertEquals(List.of(input), first.inputDescriptors());
        assertEquals(List.of(input), first.outputDescriptors());
        assertEquals(4, first.schema().entries().size());
        assertFalse(first.stateInputs().containsKey("a/dropout/rng"));
        for (String name : first.parameters()) assertNotSame(first.stateInputs().get(name), second.stateInputs().get(name));
        Model shared = Model.builder().input(input).precision(PrecisionPolicy.FLOAT32)
                .then("first", first).then("second", first).build();
        assertEquals(4, shared.parameters().size());
        Model independent = Model.builder().input(input).precision(PrecisionPolicy.FLOAT32)
                .then("first", first).then("second", second).build();
        assertEquals(8, independent.parameters().size());
    }

    @Test
    void invalidGeometryAndImplicitFloat64NarrowingAreRejectedAtConstruction() {
        var options = Attention.Options.defaults(2, PrecisionPolicy.FLOAT32, 0);
        assertThrows(IllegalArgumentException.class, () -> Attention.self("a", descriptor(DataType.FLOAT32, 2, 4), options));
        assertThrows(IllegalArgumentException.class, () -> Attention.self("a", descriptor(DataType.INT64, 1, 2, 4), options));
        assertThrows(IllegalArgumentException.class, () -> Attention.self("a", descriptor(DataType.FLOAT64, 1, 2, 4), options));
        assertThrows(IllegalArgumentException.class, () -> Attention.self("a", descriptor(DataType.FLOAT32, 1, 2, 3), options));
        assertThrows(IllegalArgumentException.class, () -> Attention.self("a", descriptor(DataType.FLOAT32, 1, 2, 6), options.rotary(true)));
        assertThrows(IllegalArgumentException.class, () -> Attention.cross("a", descriptor(DataType.FLOAT32, 1, 2, 4),
                descriptor(DataType.FLOAT32, 2, 3, 4), descriptor(DataType.FLOAT32, 2, 3, 4), options));
        assertThrows(IllegalArgumentException.class, () -> Attention.cross("a", descriptor(DataType.FLOAT32, 1, 2, 4),
                descriptor(DataType.FLOAT32, 1, 3, 4), descriptor(DataType.FLOAT32, 1, 4, 4), options));
        var b = new DynamicDimension("B"); var other = new DynamicDimension("other");
        assertThrows(IllegalArgumentException.class, () -> Attention.cross("a",
                new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(b, new StaticDimension(2), new StaticDimension(4))),
                new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(other, new StaticDimension(3), new StaticDimension(4))),
                new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(other, new StaticDimension(3), new StaticDimension(4))), options));
        assertThrows(IllegalArgumentException.class, () -> options.dropout(1));
        assertThrows(IllegalArgumentException.class, () -> options.dropout(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> options.rotaryBase(0));
        assertThrows(IllegalArgumentException.class, () -> Attention.Options.defaults(0, PrecisionPolicy.FLOAT32, 0));
    }

    private static TensorDescriptor descriptor(DataType type, long... shape) { return new TensorDescriptor(type, Shape.of(shape)); }
}
