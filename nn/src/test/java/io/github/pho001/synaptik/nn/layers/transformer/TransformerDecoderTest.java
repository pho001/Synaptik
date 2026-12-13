package io.github.pho001.synaptik.nn.layers.transformer;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.initialization.Initializer;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.*;

class TransformerDecoderTest {
    @ParameterizedTest @EnumSource(PrecisionPolicy.class)
    void independentCrossMemoryShapesKeepColdStateAndEveryTrainingRngExplicit(PrecisionPolicy policy) {
        Initializer cold = new Initializer() {
            @Override public byte[] initialize(StateEntry entry, long seed) { throw new AssertionError("not cold"); }
            @Override public Tensor initialize(Shape shape, DataType type, long seed) { throw new AssertionError("not cold"); }
        };
        var options = TransformerDecoder.Options.defaults(2, 7, policy, 11).paddingMask(true).rotary(true)
                .normalization(TransformerNormalization.RMS_NORM).feedForward(FeedForward.Activation.SWIGLU)
                .dropout(.2).attentionDropout(.3).initialization(new InitializationOptions(11, (in, out) -> cold, cold));
        var q = descriptor(DataType.FLOAT32, 2, 3, 4);
        var m = descriptor(DataType.FLOAT32, 2, 5, 6);
        var model = TransformerDecoder.create("d", q, m, options);
        assertEquals(List.of(q, m, descriptor(DataType.BOOL, 2, 3), descriptor(DataType.BOOL, 2, 5)), model.inputDescriptors());
        assertEquals(q.shape(), model.outputDescriptor().shape());
        assertEquals(25, model.parameters().size());
        assertEquals(Shape.of(4, 6), model.stateInputs().get("d/crossAttention/key/weight").descriptor().shape());
        for (String name : model.parameters())
            assertEquals(policy.parameterType(), model.stateInputs().get(name).descriptor().dataType());
        var inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
        assertTrue(model.forward(inputs, ForwardMode.INFERENCE).updates().isEmpty());
        var updates = model.forward(inputs, ForwardMode.TRAINING).updates();
        var rngs = model.schema().entries().stream().filter(entry -> entry.role() == StateRole.RNG).map(StateEntry::name).toList();
        assertEquals(6, rngs.size());
        assertEquals(java.util.Set.copyOf(rngs), updates.keySet());
        assertThrows(AssertionError.class, model::initialState);
    }

    @Test void symbolicLengthsAndDecoderOnlyAbiDoNotRequireCrossInputs() {
        var b = new DynamicDimension("B"); var q = new DynamicDimension("Q"); var k = new DynamicDimension("K");
        var query = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(b, q, new StaticDimension(4)));
        var memory = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(b, k, new StaticDimension(3)));
        var options = TransformerDecoder.Options.defaults(2, 8, PrecisionPolicy.FLOAT32, 3).paddingMask(true);
        var cross = TransformerDecoder.create("d", query, memory, options);
        assertEquals(new TensorDescriptor(DataType.BOOL, Shape.ofDimensions(b, k)), cross.inputDescriptors().getLast());
        var self = TransformerDecoder.create("d", query, options);
        assertEquals(List.of(query, new TensorDescriptor(DataType.BOOL, Shape.ofDimensions(b, q))), self.inputDescriptors());
        assertEquals(16, self.parameters().size());
        assertEquals(self.parameters().size(), self.schema().entries().size());
        assertEquals(query, self.outputDescriptor());
        assertEquals(TransformerNormalization.LAYER_NORM, options.normalization());
        assertEquals(FeedForward.Activation.GELU, options.feedForward());
    }

    @Test void invalidGeometryOptionsAndFloat64NarrowingAreRejected() {
        var options = TransformerDecoder.Options.defaults(2, 8, PrecisionPolicy.FLOAT32, 0);
        var q = descriptor(DataType.FLOAT32, 1, 3, 4);
        assertThrows(IllegalArgumentException.class, () -> TransformerDecoder.create("d", q, descriptor(DataType.FLOAT32, 2, 5, 6), options));
        assertThrows(IllegalArgumentException.class, () -> TransformerDecoder.create("d", descriptor(DataType.FLOAT32, 1, 3, 3), options));
        assertThrows(IllegalArgumentException.class, () -> TransformerDecoder.create("d", descriptor(DataType.FLOAT32, 1, 3, 6), options.rotary(true)));
        assertThrows(IllegalArgumentException.class, () -> TransformerDecoder.create("d", descriptor(DataType.FLOAT64, 1, 3, 4), options));
        assertThrows(IllegalArgumentException.class, () -> TransformerDecoder.create("d", q, descriptor(DataType.FLOAT64, 1, 5, 6), options));
        assertThrows(IllegalArgumentException.class, () -> options.epsilon(0));
        assertThrows(IllegalArgumentException.class, () -> options.rotaryBase(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> options.dropout(1));
        assertThrows(IllegalArgumentException.class, () -> options.attentionDropout(-.1));
    }

    private static TensorDescriptor descriptor(DataType type, long... shape) {
        return new TensorDescriptor(type, Shape.of(shape));
    }
}
