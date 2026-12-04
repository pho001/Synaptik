package io.github.pho001.synaptik.tensor;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ActivationOps;
import java.util.Objects;

/** A recurrent gate activation with explicit single-precision coefficients. */
public record RecurrentActivation(Kind kind, float alpha, float beta) {
    /** Supported symbolic activation functions and their default coefficients. */
    public enum Kind {
        RELU, TANH, SIGMOID, SOFTSIGN, SOFTPLUS,
        LEAKY_RELU(.01f), THRESHOLDED_RELU(1), ELU(1),
        AFFINE(0, 0), SCALED_TANH(0, 0), HARD_SIGMOID(.2f, .5f);

        private final int parameterCount;
        private final float defaultAlpha;
        private final float defaultBeta;

        Kind() { this(0, 0, 0); }
        Kind(float alpha) { this(1, alpha, 0); }
        Kind(float alpha, float beta) { this(2, alpha, beta); }

        Kind(int parameterCount, float defaultAlpha, float defaultBeta) {
            this.parameterCount = parameterCount;
            this.defaultAlpha = defaultAlpha;
            this.defaultBeta = defaultBeta;
        }

        /** Number of coefficients used by the function. */
        public int parameterCount() { return parameterCount; }
        /** Default first coefficient, or zero if unused. */
        public float defaultAlpha() { return defaultAlpha; }
        /** Default second coefficient, or zero if unused. */
        public float defaultBeta() { return defaultBeta; }
    }

    public RecurrentActivation { Objects.requireNonNull(kind, "kind"); }

    /** Uses the default coefficients for the function. */
    public RecurrentActivation(Kind kind) { this(kind, kind.defaultAlpha(), kind.defaultBeta()); }

    /** Uses the supplied first coefficient and the default second coefficient. */
    public RecurrentActivation(Kind kind, float alpha) { this(kind, alpha, kind.defaultBeta()); }

    /** Applies the activation, widening narrow floating inputs until the result is published. */
    public Tensor apply(Tensor input) {
        var storage = input.descriptor().dataType();
        if (!storage.isFloating()) throw new IllegalArgumentException("Recurrent activation requires a floating input");
        var x = storage == DataType.FLOAT32 || storage == DataType.FLOAT64 ? input : input.cast(DataType.FLOAT32);
        var y = switch (kind) {
            case RELU -> x.relu();
            case TANH -> x.tanh();
            case SIGMOID -> x.sigmoid();
            case SOFTSIGN -> ActivationOps.softsign(x);
            case SOFTPLUS -> ActivationOps.softplus(x);
            case LEAKY_RELU -> ActivationOps.leakyRelu(x, alpha);
            // Recurrent thresholding keeps equality, unlike the strictly thresholded pointwise activation.
            case THRESHOLDED_RELU -> Tensor.where(x.greaterOrEqual(Tensor.scalar(value(x, alpha))), x,
                    Tensor.scalar(value(x, 0)));
            case ELU -> ActivationOps.elu(x, alpha, 1);
            case AFFINE -> affine(x);
            case SCALED_TANH -> scale(scale(x, beta).tanh(), alpha);
            case HARD_SIGMOID -> affine(x).maximum(value(x, 0)).minimum(value(x, 1));
        };
        return y.descriptor().dataType() == storage ? y : y.cast(storage);
    }

    private Tensor affine(Tensor x) {
        var scaled = scale(x, alpha);
        return Float.floatToRawIntBits(beta) == 0 ? scaled : scaled.add(value(x, beta));
    }

    private static Tensor scale(Tensor x, float coefficient) {
        return coefficient == 1 ? x : x.mul(value(x, coefficient));
    }

    private static ScalarValue value(Tensor x, float coefficient) {
        return x.descriptor().dataType() == DataType.FLOAT64 ? ScalarValue.float64(coefficient) : ScalarValue.float32(coefficient);
    }
}
