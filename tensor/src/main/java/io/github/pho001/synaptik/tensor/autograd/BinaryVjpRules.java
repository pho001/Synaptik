package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;

import java.util.List;

/**
 * Local VJP rules built from ordinary tensor expressions.
 * Equivalent derivative expressions may reuse canonical forward outputs; intermediate order is not a contract.
 */
final class BinaryVjpRules {
    private BinaryVjpRules() {
    }

    static List<Tensor> add(Tensor gradient) {
        return List.of(gradient, gradient);
    }

    static List<Tensor> sub(Tensor gradient) {
        return List.of(gradient, gradient.neg());
    }

    static List<Tensor> mul(Tensor left, Tensor right, Tensor gradient) {
        return List.of(gradient.mul(right), gradient.mul(left));
    }

    static List<Tensor> div(Tensor output, Tensor right, Tensor gradient) {
        Tensor scaledGradient = gradient.div(right);
        return List.of(scaledGradient, scaledGradient.mul(output).neg());
    }
}
