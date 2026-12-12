package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;
import java.util.Map;
import java.util.Set;
import org.junit.jupiter.api.Test;
import static java.lang.foreign.ValueLayout.JAVA_BYTE;
import static java.lang.foreign.ValueLayout.JAVA_FLOAT_UNALIGNED;
import static org.junit.jupiter.api.Assertions.*;

class NormalizationEmbeddingModelTest {
    @Test
    void normalizationsDeclareAndInitializeTheirNamedParametersAndBuffers() {
        var domain = Shape.of(4, 3);
        var model = Model.builder().input(DataType.FLOAT32, 2, 4, 3)
                .named("batch").batchNorm(-1)
                .named("group").groupNorm(2)
                .named("instance").instanceNorm()
                .named("layer").layerNorm(domain)
                .named("rms").rmsNorm(domain)
                .biases("layer", Initializers.constant(-2)).build();
        var state = model.initialState();
        assertEquals(11, state.schema().entries().size());
        assertInitialValue(state, "batch/scale", StateRole.PARAMETER, Shape.of(3), 1);
        assertInitialValue(state, "batch/bias", StateRole.PARAMETER, Shape.of(3), 0);
        assertInitialValue(state, "batch/runningMean", StateRole.BUFFER, Shape.of(3), 0);
        assertInitialValue(state, "batch/runningVariance", StateRole.BUFFER, Shape.of(3), 1);
        for (String name : List.of("group", "instance")) {
            assertInitialValue(state, name + "/scale", StateRole.PARAMETER, Shape.of(4), 1);
            assertInitialValue(state, name + "/bias", StateRole.PARAMETER, Shape.of(4), 0);
        }
        assertInitialValue(state, "layer/scale", StateRole.PARAMETER, domain, 1);
        assertInitialValue(state, "layer/bias", StateRole.PARAMETER, domain, -2);
        assertInitialValue(state, "rms/scale", StateRole.PARAMETER, domain, 1);
        assertEquals(List.of("rms/scale"), model.layers().getLast().stateNames());
    }

    private static void assertInitialValue(StateSnapshot state, String name, StateRole role, Shape shape, float expected) {
        assertEquals(new StateEntry(name, role, new TensorDescriptor(DataType.FLOAT32, shape)), state.schema().entry(name));
        for (float value : state.data(name).toArray(JAVA_FLOAT_UNALIGNED)) assertEquals(expected, value, name);
    }

    @Test
    void rmsNormRejectsANamedBiasInitializer() {
        var builder = Model.builder().input(DataType.FLOAT32, 2, 3).named("rms").rmsNorm(3);
        assertThrows(IllegalArgumentException.class, () -> builder.biases("rms", Initializers.ones()).build());
    }

    @Test
    void normalizedStateMustHavePositiveStaticTrailingShape() {
        for (boolean rms : List.of(false, true)) {
            for (Shape invalid : List.of(Shape.scalar(), Shape.of(0),
                    Shape.ofDimensions(new DynamicDimension("features")), Shape.of(2, 4), Shape.of(1, 2, 3, 4))) {
                var builder = Model.builder().input(DataType.FLOAT32, 2, 3, 4);
                assertThrows(IllegalArgumentException.class, () ->
                        (rms ? builder.rmsNorm(invalid) : builder.layerNorm(invalid)).build());
            }
        }
    }

    @Test
    void epsilonMustRemainPositiveFiniteInTheOperationDtype() {
        for (boolean rms : List.of(false, true)) {
            for (double epsilon : new double[]{Double.NaN, Double.POSITIVE_INFINITY, 0, -1, Double.MIN_VALUE, Double.MAX_VALUE}) {
                var builder = Model.builder().input(DataType.FLOAT32, 2, 3);
                assertThrows(IllegalArgumentException.class, () ->
                        (rms ? builder.rmsNorm(Shape.of(3), epsilon) : builder.layerNorm(Shape.of(3), epsilon)).build());
            }
            var builder = Model.builder().input(DataType.BFLOAT16, 2, 3);
            assertThrows(IllegalArgumentException.class, () ->
                    (rms ? builder.rmsNorm(Shape.of(3), 1e-45) : builder.layerNorm(Shape.of(3), 1e-45)).build());
        }
    }

    @Test
    void channelNormalizationRejectsInvalidGeometryAndUnrepresentableEpsilon() {
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 2, 4).groupNorm(0));
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 2, 4).groupNorm(3).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 2, 4).instanceNorm().build());
        assertThrows(IllegalArgumentException.class, () ->
                Model.builder().input(DataType.INT32, 2, 4, 3).instanceNorm().build());
        assertThrows(IllegalArgumentException.class, () ->
                Model.builder().input(DataType.FLOAT32, 2, 4, 3).groupNorm(2, Double.MAX_VALUE));
        assertThrows(IllegalArgumentException.class, () ->
                Model.builder().input(DataType.FLOAT32, 2, 4, 3).instanceNorm(Double.MIN_VALUE));
    }

    @Test
    void channelNormalizationPreservesSymbolicSpatialAxesWithoutDowncastingMixedActivations() {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(4), new DynamicDimension("width"));
        var input = new TensorDescriptor(DataType.FLOAT16, shape);
        var model = Model.builder().input(input).precision(PrecisionPolicy.MIXED_FLOAT16)
                .named("group").groupNorm(2)
                .named("instance").instanceNorm().build();
        assertEquals(new TensorDescriptor(DataType.FLOAT32, shape), model.outputDescriptor());
        var affine = new TensorDescriptor(DataType.FLOAT32, Shape.of(4));
        assertEquals(Set.of("group/scale", "group/bias", "instance/scale", "instance/bias"), Set.copyOf(model.parameters()));
        for (String parameter : model.parameters()) assertEquals(affine, model.stateInputs().get(parameter).descriptor());
    }

    @Test
    void integerDataIsNotSilentlyConvertedForFloatingLayersOrFloatingDataForEmbedding() {
        for (DataType indices : List.of(DataType.INT32, DataType.INT64)) {
            for (PrecisionPolicy policy : PrecisionPolicy.values()) {
                assertThrows(IllegalArgumentException.class, () ->
                        Model.builder().input(indices, 2, 3).precision(policy).linear(2).build());
                assertThrows(IllegalArgumentException.class, () ->
                        Model.builder().input(indices, 2, 3).precision(policy).layerNorm(3).build());
            }
        }
        for (DataType floating : List.of(DataType.FLOAT16, DataType.BFLOAT16, DataType.FLOAT32, DataType.FLOAT64)) {
            assertThrows(IllegalArgumentException.class, () ->
                    Model.builder().input(floating, 2).embedding(3, 2).build());
        }
        for (long[] sizes : new long[][]{{0, 2}, {3, 0}, {-1, 2}, {3, -1}}) {
            assertThrows(IllegalArgumentException.class, () ->
                    Model.builder().input(DataType.INT64, 2).embedding(sizes[0], sizes[1]));
        }
    }

    @Test
    void suppliedEmbeddingNeverFabricatesOrAttachesInitialValues() {
        Tensor weight = Tensor.input(DataType.FLOAT32, Shape.of(3, 2));
        Model model = Model.builder().input(DataType.INT64, 2).embedding(weight).build();
        assertThrows(IllegalStateException.class, model::initialState);
        byte[] supplied = ByteBuffer.allocate(6 * Float.BYTES).order(ByteOrder.nativeOrder())
                .putFloat(1).putFloat(2).putFloat(3).putFloat(4).putFloat(5).putFloat(6).array();
        byte[] expected = supplied.clone();
        StateSnapshot snapshot = model.initialState(Map.of("layers/0/weight", supplied));
        supplied[0] ^= 1;
        assertArrayEquals(expected, snapshot.data("layers/0/weight").toArray(JAVA_BYTE));
        assertThrows(IllegalStateException.class, model::initialState);
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.INT64, 2)
                .embedding(weight).precision(PrecisionPolicy.FLOAT16).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.INT32, 2)
                .embedding(weight.relu()).build());
    }
}
