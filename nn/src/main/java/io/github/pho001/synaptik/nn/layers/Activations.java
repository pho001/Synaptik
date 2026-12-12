package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.UnaryStep;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.TensorDescriptor;

/**
 * Stateless activation Models using the ordinary tensor inference and differentiation rules.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationIdentity"}
 */
public final class Activations {
    private Activations() {}

    /**
     * Returns the input unchanged, including scalar, empty and symbolic shapes and any dtype.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationIdentity"}
     * @param name stable layer path
     * @param input exact input descriptor
     * @param policy model precision/autocast policy; does not itself convert the input
     * @return stateless one-input, one-output identity model
     */
    public static Model identity(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.IDENTITY);
    }

    /**
     * Applies stable softplus, {@code max(x,0) + log1p(exp(-abs(x)))}.
     * The first and second derivatives at zero are one half and one quarter.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationSoftplus"}
     * @param name stable layer path
     * @param input floating input descriptor of any rank
     * @param policy model precision/autocast policy
     * @return stateless model preserving input shape and dtype
     */
    public static Model softplus(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.SOFTPLUS);
    }

    /**
     * Applies {@code x >= 0 ? x : negativeSlope * x}; its chosen derivative at zero is one.
     * The finite slope is represented in the input floating format, without narrowing F64 via F32.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationLeakyRelu"}
     * @param name stable layer path
     * @param input floating input descriptor of any rank
     * @param negativeSlope finite multiplier for negative inputs; may be negative or zero
     * @param policy model precision/autocast policy
     * @return stateless model preserving input shape and dtype
     */
    public static Model leakyRelu(String name, TensorDescriptor input, double negativeSlope, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.leakyRelu(negativeSlope));
    }

    /**
     * Applies {@code x >= 0 ? x : alpha * expm1(x)}; its chosen derivative at zero is one.
     * The exponential branch is capped at zero before evaluation, avoiding unused-branch overflow.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationElu"}
     * @param name stable layer path
     * @param input floating input descriptor of any rank
     * @param alpha finite multiplier for the negative exponential branch
     * @param policy model precision/autocast policy
     * @return stateless model preserving input shape and dtype
     */
    public static Model elu(String name, TensorDescriptor input, double alpha, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.elu(alpha));
    }

    /**
     * Applies stable softmax along one axis, retaining all dimensions.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationSoftmax"}
     * @param name stable layer path
     * @param input floating descriptor with a valid selected axis
     * @param axis normalization axis; negative indices count from the final axis
     * @param policy model precision/autocast policy
     * @return stateless model with probabilities in the input shape. Mixed precision promotes FLOAT16 and BFLOAT16 inputs to FLOAT32.
     */
    public static Model softmax(String name, TensorDescriptor input, int axis, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.softmax(axis));
    }

    /**
     * Applies stable log-softmax along one axis, retaining all dimensions.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationLogSoftmax"}
     * @param name stable layer path
     * @param input floating descriptor with a valid selected axis
     * @param axis normalization axis; negative indices count from the final axis
     * @param policy model precision/autocast policy
     * @return stateless model with log probabilities in the input shape. Mixed precision promotes FLOAT16 and BFLOAT16 inputs to FLOAT32.
     */
    public static Model logSoftmax(String name, TensorDescriptor input, int axis, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.logSoftmax(axis));
    }
}
