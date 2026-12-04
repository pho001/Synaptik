package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.EnumSource;
import static org.junit.jupiter.api.Assertions.*;

class ConfiguredLayersTest {
    @Test
    void symbolicInputPreservesIdentityWhileParameterGeometryRemainsStatic() {
        var batch = new DynamicDimension("batch");
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(batch, new StaticDimension(4)));
        Model model = Model.builder().input(input).linear(3).build();
        assertEquals(input, model.inputDescriptor());
        assertEquals(Shape.ofDimensions(batch, new StaticDimension(3)), model.outputDescriptor().shape());
        assertEquals(Shape.of(3, 4), model.schema().entry("layers/0/weight").descriptor().shape());
        assertThrows(IllegalArgumentException.class, () -> Model.builder()
                .input(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new StaticDimension(2), batch)))
                .linear(3).build());
        assertThrows(IllegalArgumentException.class, () -> Model.builder()
                .input(new TensorDescriptor(DataType.BOOL, Shape.of(1))));
        assertThrows(IllegalArgumentException.class, () -> Model.builder()
                .input(new TensorDescriptor(DataType.FLOAT32, Shape.scalar())));
        assertThrows(IllegalStateException.class, () -> Model.builder().input(input).input(input));
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void groupedConvolutionsDeclareOnlyRequestedParametersAndKeepPrecision(PrecisionPolicy policy) {
        var a1 = new Conv1dAttrs(2, 1, 2, 2);
        var a2 = new Conv2dAttrs(2, 1, 1, 0, 1, 2, 2);
        var a3 = new Conv3dAttrs(1, 2, 1, 0, 1, 0, 1, 1, 2, 2);
        List<Model> models = List.of(
                Model.builder().input(DataType.FLOAT32, 2, 4, 9).conv1d(6, 3, a1, false).precision(policy).build(),
                Model.builder().input(DataType.FLOAT32, 2, 4, 9, 9).conv2d(6, 3, 3, a2, false).precision(policy).build(),
                Model.builder().input(DataType.FLOAT32, 2, 4, 9, 9, 9).conv3d(6, 3, 3, 3, a3, false).precision(policy).build());
        for (Model model : models) {
            assertEquals(List.of("layers/0/weight"), model.parameters());
            assertEquals(policy.computeType(), model.outputDescriptor().dataType());
            var weight = model.schema().entry("layers/0/weight").descriptor();
            assertEquals(new StaticDimension(2), weight.shape().dimension(1));
            assertEquals(policy.parameterType(), weight.dataType());
            assertArrayEquals(model.initialState().data("layers/0/weight").toArray(ValueLayout.JAVA_BYTE),
                    model.initialState().data("layers/0/weight").toArray(ValueLayout.JAVA_BYTE));
        }
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 1, 4, 9)
                .conv1d(3, 3, a1));
        assertThrows(IllegalArgumentException.class, () -> Model.builder().input(DataType.FLOAT32, 1, 3, 9)
                .conv1d(4, 3, a1).build());
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void runtimeStatesFollowFeaturesAndSharedLengthsInLayerOrder(PrecisionPolicy policy) {
        var external = new RecurrentOptions(3, RecurrentDirection.REVERSE, RecurrentInitialState.INPUT);
        Model model = Model.builder().input(DataType.FLOAT32, 4, 2, 1).rnn(external).gruScan(external)
                .lstmScan(external).finalHidden().precision(policy).buildWithLengths();
        TensorDescriptor state = new TensorDescriptor(policy.parameterType(), Shape.of(2, 3));
        assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(4, 2, 1)),
                new TensorDescriptor(DataType.INT64, Shape.of(2)), state, state, state, state), model.inputDescriptors());
        assertEquals(9, model.schema().entries().size());
        assertEquals(policy.computeType(), model.outputDescriptor().dataType());
        var values = new ArrayList<>(model.inputDescriptors().stream().map(Tensor::input).toList());
        assertEquals(model.outputDescriptor(), model.forward(values).getFirst().descriptor());
        values.set(2, Tensor.input(policy.parameterType(), Shape.of(3, 2)));
        assertThrows(IllegalArgumentException.class, () -> model.forward(values));
        values.set(2, Tensor.input(DataType.INT64, Shape.of(2, 3)));
        assertThrows(IllegalArgumentException.class, () -> model.forward(values));
        assertThrows(IllegalArgumentException.class, () -> model.forward(List.of(values.getFirst())));
    }

    @Test
    void recurrentOptionsRejectInvalidDeclarations() {
        assertThrows(IllegalArgumentException.class, () -> new RecurrentOptions(0, RecurrentDirection.FORWARD, RecurrentInitialState.ZERO));
        assertThrows(NullPointerException.class, () -> new RecurrentOptions(1, null, RecurrentInitialState.ZERO));
        assertThrows(NullPointerException.class, () -> new RecurrentOptions(1, RecurrentDirection.FORWARD, null));
        assertThrows(NullPointerException.class, () -> Model.builder().input(DataType.FLOAT32, 2, 1, 1).rnn(null));
    }
}
