package io.github.pho001.synaptik.nn.layers.transformer;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.InitializationOptions;
import io.github.pho001.synaptik.nn.internal.LayerState;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Map;

/** Shared projection, normalization and masking semantics for transformer families. */
final class TransformerLayers {
    private TransformerLayers() {}

    static Model affine(String name, TensorDescriptor input, long width, boolean bias, PrecisionPolicy policy,
                        InitializationOptions initialization, long seed) {
        return Model.builder().input(input).precision(policy).seed(seed).weights(initialization.weights())
                .biases(initialization.biases()).named(name).linear(width, bias).build();
    }

    static Model normalization(String name, TensorDescriptor input, long width, TransformerNormalization normalization,
                               double epsilon, PrecisionPolicy policy, InitializationOptions initialization) {
        var builder = Model.builder().input(input).precision(policy).seed(initialization.seed())
                .biases(initialization.biases()).named(name);
        return (normalization == TransformerNormalization.LAYER_NORM
                ? builder.layerNorm(Shape.of(width), epsilon)
                : builder.rmsNorm(Shape.of(width), epsilon)).build();
    }

    static Tensor masked(Tensor input, Tensor mask) {
        return mask == null ? input : Tensor.where(mask.expandDims(-1), input,
                Tensor.full(Shape.scalar(), ScalarValue.zero(input.descriptor().dataType())));
    }

    static Tensor dropout(String name, Tensor value, double probability, Map<String, Tensor> bindings,
                          ForwardMode mode, Map<String, Tensor> updates) {
        if (mode == ForwardMode.INFERENCE || probability == 0) return value;
        var sampled = value.dropout(probability, GraphRngState.fromTensor(LayerState.current(name, bindings, updates)));
        updates.put(name, sampled.nextState().tensor());
        return sampled.output();
    }

    static void requireProbability(double value) {
        if (!Double.isFinite(value) || value < 0 || value >= 1)
            throw new IllegalArgumentException("Dropout must be finite in [0,1)");
    }
}
