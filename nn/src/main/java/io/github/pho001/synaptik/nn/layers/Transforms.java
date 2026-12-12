package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.UnaryStep;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;

/**
 * Standalone model factory for explicit logical dtype conversion.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformCast"}
 */
public final class Transforms {
    private Transforms() {}

    /**
     * Explicitly converts values to the requested logical dtype without changing shape.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformCast"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param targetType target dtype; frontend cast and differentiation rules apply
     * @param policy model precision/autocast policy
     * @return stateless model preserving shape and producing targetType
     */
    public static Model cast(String name, TensorDescriptor input, DataType targetType, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.cast(targetType));
    }
}
