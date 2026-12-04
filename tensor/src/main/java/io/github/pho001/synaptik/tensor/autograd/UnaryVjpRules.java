package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;

import java.util.List;

/**
 * Local mathematical VJPs, reusing canonical forward outputs where useful.
 * Expressions remain differentiable without prescribing their intermediate arithmetic order.
 */
final class UnaryVjpRules {
    private UnaryVjpRules() {
    }

    static List<Tensor> neg(Tensor gradient) {
        return List.of(gradient.neg());
    }

    static List<Tensor> reciprocal(Tensor output, Tensor gradient) {
        return List.of(gradient.mul(output).mul(output).neg());
    }

    static List<Tensor> exp(Tensor output, Tensor gradient) {
        return List.of(gradient.mul(output));
    }

    static List<Tensor> log(Tensor input, Tensor gradient) {
        return List.of(gradient.div(input));
    }

    static List<Tensor> sqrt(Tensor output, Tensor gradient) {
        Tensor half = Tensor.scalar(CastValueConversions.convert(
                ScalarValue.float64(0.5), output.descriptor().dataType()));
        return List.of(gradient.mul(half.div(output)));
    }

    /** The traversal converts the contribution's type and stops at discrete inputs. */
    static List<Tensor> cast(Tensor gradient) {
        return List.of(gradient);
    }
}
