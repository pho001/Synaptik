package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.UnaryStep;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;

/**
 * Stateless logical shape and dtype transforms; no physical memory layout is selected here.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformPad"}
 */
public final class Transforms {
    private Transforms() {}

    /**
     * Adds constant-value padding before and after every axis.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="transformPad"}
     * @param name stable layer path
     * @param input exact input descriptor, of any dtype
     * @param before non-negative padding widths per axis; defensively copied
     * @param after non-negative padding widths per axis; defensively copied
     * @param value exact padding scalar matching the input dtype
     * @param policy model precision/autocast policy
     * @return stateless model with padded dimensions and unchanged dtype
     */
    public static Model pad(String name, TensorDescriptor input, long[] before, long[] after,
                            ScalarValue value, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.pad(before, after, value));
    }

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
