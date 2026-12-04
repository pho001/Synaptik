package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class PretrainedEmbeddingBuilderTest {
    @Test void callerMutationCannotChangeLoadedWeightsOrFrozenModelState() {
        float[] source = {0, 0, 1, -1, 2, 3};
        EmbeddingWeights weights = EmbeddingWeights.copyOf(3, 2, source);
        source[2] = 99;
        weights.copyValues()[2] = 88;
        var input = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var builder = Layers.embedding("tokens", input).pretrained(weights).trainable(false);
        Model first = builder.build();
        Model second = builder.build();
        byte[] bytes = first.initialState().data("tokens/weight").toArray(ValueLayout.JAVA_BYTE);
        float[] actual = new float[6];
        ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder()).asFloatBuffer().get(actual);
        assertArrayEquals(new float[]{0, 0, 1, -1, 2, 3}, actual);
        assertNotSame(first.stateInputs().get("tokens/weight"), second.stateInputs().get("tokens/weight"));
        assertEquals(StateRole.PARAMETER, first.schema().entry("tokens/weight").role());
        assertEquals(List.of("tokens/weight"), first.parameters());
        assertEquals(List.of(), first.trainableParameters());
        assertEquals(first.trainableParameters(), first.then(value -> value.relu()).trainableParameters());
        assertEquals(first.parameters(), first.withTrainableParameters(first.parameters()).trainableParameters());
    }

    @Test void lowAndMixedPrecisionConvertIntoTheCanonicalParameterFormat() {
        var weights = EmbeddingWeights.copyOf(2, 1, new float[]{1.0006f, -1.002f});
        var input = new TensorDescriptor(DataType.INT32, Shape.of(1));
        Model half = Layers.embedding("tokens", input).pretrained(weights).precision(PrecisionPolicy.FLOAT16).build();
        Model mixed = Layers.embedding("tokens", input).pretrained(weights).precision(PrecisionPolicy.MIXED_FLOAT16).build();
        var halfState = half.initialState();
        assertEquals(DataType.FLOAT16, halfState.schema().entry("tokens/weight").descriptor().dataType());
        short[] actual = halfState.data("tokens/weight").toArray(ValueLayout.JAVA_SHORT_UNALIGNED);
        assertArrayEquals(new short[]{(short) 0x3c01, (short) 0xbc02}, actual);
        assertEquals(DataType.FLOAT32, mixed.initialState().schema().entry("tokens/weight").descriptor().dataType());
        assertArrayEquals(new float[]{1.0006f, -1.002f}, mixed.initialState().data("tokens/weight").toArray(ValueLayout.JAVA_FLOAT_UNALIGNED));
    }
}
