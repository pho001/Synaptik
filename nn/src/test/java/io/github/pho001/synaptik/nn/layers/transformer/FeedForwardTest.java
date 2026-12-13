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
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.*;

class FeedForwardTest {
    @ParameterizedTest @EnumSource(PrecisionPolicy.class)
    void coldConstructionPreservesFeatureShapeParameterTypesAndExplicitDropout(PrecisionPolicy policy) {
        var fans = new ArrayList<List<Long>>();
        Initializer cold = new Initializer() {
            @Override public byte[] initialize(StateEntry entry, long seed) { throw new AssertionError("not cold"); }
            @Override public Tensor initialize(Shape shape, DataType type, long seed) { throw new AssertionError("not cold"); }
        };
        var initialization = new InitializationOptions(13, (in, out) -> { fans.add(List.of(in, out)); return cold; }, cold);
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3, 4));
        var model = FeedForward.create("ff", input, FeedForward.Options.defaults(7, policy, 13)
                .activation(FeedForward.Activation.SWIGLU).dropout(.25).initialization(initialization));
        assertEquals(List.of(List.of(4L, 7L), List.of(4L, 7L), List.of(7L, 4L)), fans);
        assertEquals(List.of(input), model.inputDescriptors());
        assertEquals(input.shape(), model.outputDescriptor().shape());
        assertEquals(6, model.parameters().size());
        for (String name : model.parameters())
            assertEquals(policy.parameterType(), model.stateInputs().get(name).descriptor().dataType());
        assertEquals(StateRole.RNG, model.schema().entry("ffHiddenRng").role());
        Tensor x = Tensor.input(input);
        assertTrue(model.forward(x, ForwardMode.INFERENCE).updates().isEmpty());
        assertEquals(List.of("ffHiddenRng"), List.copyOf(model.forward(x, ForwardMode.TRAINING).updates().keySet()));
        assertThrows(AssertionError.class, model::initialState);
    }

    @Test void optionsAndGeometryAreValidated() {
        var options = FeedForward.Options.defaults(5, PrecisionPolicy.FLOAT32, 0).bias(false);
        assertThrows(IllegalArgumentException.class, () -> options.dropout(Double.NaN));
        assertThrows(IllegalArgumentException.class, () -> options.dropout(1));
        assertThrows(IllegalArgumentException.class, () -> FeedForward.Options.defaults(0, PrecisionPolicy.FLOAT32, 0));
        assertThrows(IllegalArgumentException.class, () -> FeedForward.create("ff",
                new TensorDescriptor(DataType.FLOAT32, Shape.of(4)), options));
        assertThrows(IllegalArgumentException.class, () -> FeedForward.create("ff",
                new TensorDescriptor(DataType.FLOAT64, Shape.of(3, 4)), options));
        assertThrows(IllegalArgumentException.class, () -> FeedForward.create("ff",
                new TensorDescriptor(DataType.INT64, Shape.of(3, 4)), options));
    }
}
