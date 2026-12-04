package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;

import java.util.List;

/** Local VJP rules for logical shape transforms. */
final class TransformVjpRules {
    private TransformVjpRules() {
    }

    static List<Tensor> reshape(Tensor input, Tensor gradient) {
        return List.of(gradient.reshape(input.descriptor().shape()));
    }

    static List<Tensor> expand(Tensor input, Tensor gradient) {
        return List.of(gradient.sumToShape(input.descriptor().shape()));
    }

    static List<Tensor> expandDims(int axis, Tensor gradient) {
        return List.of(gradient.squeeze(axis));
    }

    static List<Tensor> squeeze(int axis, Tensor gradient) {
        return List.of(gradient.expandDims(axis));
    }
}
