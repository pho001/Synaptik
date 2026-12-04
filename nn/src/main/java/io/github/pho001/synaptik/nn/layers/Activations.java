package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import java.util.Map;

/**
 * Stateless activation Models using the ordinary tensor inference and differentiation rules.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationGelu"}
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
        return LayerModels.unary(name, input, policy, "identity", Map.of(), x -> x);
    }

    /**
     * Applies {@code max(x,0)} using the frontend ReLU operation.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationRelu"}
     * @param name stable layer path
     * @param input floating input descriptor of any rank
     * @param policy model precision/autocast policy
     * @return stateless model preserving input shape and dtype
     */
    public static Model relu(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "ReLU", Map.of(), Tensor::relu);
    }

    /**
     * Applies the hyperbolic tangent elementwise.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationTanh"}
     * @param name stable layer path
     * @param input floating input descriptor of any rank
     * @param policy model precision/autocast policy
     * @return stateless model preserving input shape and dtype
     */
    public static Model tanh(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "Tanh", Map.of(), Tensor::tanh);
    }

    /**
     * Applies the frontend logistic sigmoid elementwise.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationSigmoid"}
     * @param name stable layer path
     * @param input floating input descriptor of any rank
     * @param policy model precision/autocast policy
     * @return stateless model preserving input shape and dtype
     */
    public static Model sigmoid(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "Sigmoid", Map.of(), Tensor::sigmoid);
    }

    /**
     * Applies exact-erf GELU, {@code x * (1 + erf(x / sqrt(2))) / 2}.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationGelu"}
     * @param name stable layer path
     * @param input floating input descriptor of any rank
     * @param policy model precision/autocast policy
     * @return stateless model preserving input shape and dtype
     */
    public static Model gelu(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "gelu", Map.of(), Tensor::gelu);
    }

    /**
     * Applies the frontend tanh approximation to GELU, not the exact-erf variant.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationGeluTanhApproximation"}
     * @param name stable layer path
     * @param input floating input descriptor of any rank
     * @param policy model precision/autocast policy
     * @return stateless model preserving input shape and dtype
     */
    public static Model geluTanhApproximation(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "geluTanhApproximation", Map.of(), Tensor::geluTanhApproximation);
    }

    /**
     * Applies SiLU (Swish), {@code x * sigmoid(x)}.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationSilu"}
     * @param name stable layer path
     * @param input floating input descriptor of any rank
     * @param policy model precision/autocast policy
     * @return stateless model preserving input shape and dtype
     */
    public static Model silu(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "silu", Map.of(), Tensor::silu);
    }

    /**
     * Applies stable softplus, {@code max(x,0) + log1p(exp(-abs(x)))}.
     * The exponential never receives a positive argument; the frontend tie rules give derivative
     * one half at zero. All constants use the input dtype, including F64 and low precision.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationSoftplus"}
     * @param name stable layer path
     * @param input floating input descriptor of any rank
     * @param policy model precision/autocast policy
     * @return stateless model preserving input shape and dtype
     */
    public static Model softplus(String name, TensorDescriptor input, PrecisionPolicy policy) {
        requireFloating(input.dataType());
        return LayerModels.unary(name, input, policy, "softplus", Map.of(),
                x -> x.maximum(ScalarValue.zero(x.descriptor().dataType())).add(x.abs().neg().exp().log1p()));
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
        if (!Double.isFinite(negativeSlope)) throw new IllegalArgumentException("negativeSlope must be finite");
        ScalarValue slope = floatingScalar(input.dataType(), negativeSlope);
        return LayerModels.unary(name, input, policy, "leakyRelu", LayerState.metadata("negativeSlope", negativeSlope),
                x -> Tensor.where(x.greaterOrEqual(Tensor.scalar(ScalarValue.zero(x.descriptor().dataType()))),
                        x, x.mul(slope)));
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
        if (!Double.isFinite(alpha)) throw new IllegalArgumentException("alpha must be finite");
        ScalarValue scale = floatingScalar(input.dataType(), alpha);
        return LayerModels.unary(name, input, policy, "elu", LayerState.metadata("alpha", alpha), x -> {
            ScalarValue zero = ScalarValue.zero(x.descriptor().dataType());
            return Tensor.where(x.greaterOrEqual(Tensor.scalar(zero)), x, x.minimum(zero).expm1().mul(scale));
        });
    }

    /**
     * Applies stable softmax along one axis, retaining all dimensions.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationSoftmax"}
     * @param name stable layer path
     * @param input floating descriptor with a valid selected axis
     * @param axis normalization axis; negative indices count from the final axis
     * @param policy model precision/autocast policy
     * @return stateless model with probabilities in the input shape and dtype
     */
    public static Model softmax(String name, TensorDescriptor input, int axis, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "softmax", LayerState.metadata("axis", axis), x -> x.softmax(axis));
    }

    /**
     * Applies stable log-softmax along one axis, retaining all dimensions.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ActivationShapeExamples" region="activationLogSoftmax"}
     * @param name stable layer path
     * @param input floating descriptor with a valid selected axis
     * @param axis normalization axis; negative indices count from the final axis
     * @param policy model precision/autocast policy
     * @return stateless model with log probabilities in the input shape and dtype
     */
    public static Model logSoftmax(String name, TensorDescriptor input, int axis, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, "logSoftmax", LayerState.metadata("axis", axis), x -> x.logSoftmax(axis));
    }

    private static void requireFloating(DataType type) {
        if (!type.isFloating()) throw new IllegalArgumentException("Activation requires a floating input, got " + type);
    }

    private static ScalarValue floatingScalar(DataType type, double value) {
        return switch (type) {
            case FLOAT64 -> ScalarValue.float64(value);
            case FLOAT32 -> ScalarValue.float32((float) value);
            case FLOAT16 -> ScalarValue.float16((float) value);
            case BFLOAT16 -> ScalarValue.bfloat16((float) value);
            case FLOAT8_E4M3 -> ScalarValue.float8E4m3((float) value);
            case FLOAT8_E5M2 -> ScalarValue.float8E5m2((float) value);
            case INT32, INT64, BOOL -> throw new IllegalArgumentException("Activation requires a floating input, got " + type);
        };
    }
}
