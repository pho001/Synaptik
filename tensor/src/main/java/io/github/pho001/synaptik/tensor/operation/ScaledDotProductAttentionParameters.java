package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import java.util.Objects;
import java.util.Optional;

/** Positive score scale (empty means inverse square-root embedding size) and causal masking.
 * <p>The scale is semantic scalar metadata, not an additional tensor operand. The constructor accepts FLOAT64, FLOAT32 and BFLOAT16 metadata and rejects other formats, nonfinite numbers and non-positive scales. Input-dependent dtype and embedding constraints are checked by neural inference. Causal eligibility intersects, rather than replaces, an explicit Boolean attention mask.</p>
 * <pre>{@code
 * var parameters = new ScaledDotProductAttentionParameters(
 *         java.util.Optional.empty(), true);
 * // Embedding width 4 implies score scale 1/sqrt(4) = 0.5.
 * // A query at time 1 may attend only to eligible key positions 0 and 1.
 * }</pre>

 * @param scale non-null optional finite positive FLOAT64, FLOAT32 or BFLOAT16 score multiplier; empty selects inverse square root of embedding width
 * @param causal whether attention excludes key positions beyond the query position
 */
public record ScaledDotProductAttentionParameters(Optional<ScalarValue> scale, boolean causal) {
    /**
     * Creates the immutable descriptor, checking its stored metadata. Tensor-dependent dtype, rank and extent checks remain the responsibility of inference.
     *
     * @param scale non-null optional finite positive FLOAT64, FLOAT32 or BFLOAT16 score multiplier; empty selects inverse square root of embedding width
     * @param causal whether attention excludes key positions beyond the query position
     * @throws NullPointerException if required metadata or a copied list element is null
     * @throws IllegalArgumentException if stored numeric metadata or its cardinalities violate the descriptor constraints
     */
    public ScaledDotProductAttentionParameters {
        Objects.requireNonNull(scale, "scale");
        if (scale.isPresent()) {
            ScalarValue value = scale.orElseThrow();
            DataType type = value.dataType();
            if (!type.isFloating()) throw new IllegalArgumentException("scale must have a floating data type, but was " + type);
            double number = switch (type) {
                case FLOAT64 -> value.float64Value();
                case FLOAT32 -> value.float32Value();
                case BFLOAT16 -> BFloat16Bits.toFloat(value.bfloat16Bits());
                default -> throw new IllegalArgumentException("scale metadata must be FLOAT64, FLOAT32 or BFLOAT16, but was " + type);
            };
            if (!Double.isFinite(number) || number <= 0) throw new IllegalArgumentException("scale must be finite and positive: " + number);
        }
    }
}
