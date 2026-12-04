package io.github.pho001.synaptik.nn;

import io.github.pho001.synaptik.tensor.dtype.DataType;

/**
 * Canonical parameter types and preferred forward compute types.
 * Mixed models retain FLOAT32 state and bind operation-level autocast: eligible operations use
 * the low target while sensitive operations use FLOAT32. Pure low models keep low state and
 * explicitly disable autocast. A raw Linear outside a scope retains its explicit compute type.
 * Internal accumulation is backend-owned; loss scaling and optimizer state are separate concerns.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="precisionAccessors"}
 */
public enum PrecisionPolicy {
    /** F32 canonical parameters and forward preparation; disables ambient autocast in a Model. */
    FLOAT32(DataType.FLOAT32, DataType.FLOAT32),
    /** Explicit F64 canonical parameters and forward preparation; never implicitly narrowed. */
    FLOAT64(DataType.FLOAT64, DataType.FLOAT64),
    /** Pure F16 canonical state and forward preparation, not F32 master parameters. */
    FLOAT16(DataType.FLOAT16, DataType.FLOAT16),
    /** Pure BF16 canonical state and forward preparation, not F32 master parameters. */
    BFLOAT16(DataType.BFLOAT16, DataType.BFLOAT16),
    /** F32 canonical state with operation-level F16 autocast for eligible forward operations. */
    MIXED_FLOAT16(DataType.FLOAT32, DataType.FLOAT16),
    /** F32 canonical state with operation-level BF16 autocast for eligible forward operations. */
    MIXED_BFLOAT16(DataType.FLOAT32, DataType.BFLOAT16);

    private final DataType parameterType;
    private final DataType computeType;

    PrecisionPolicy(DataType parameterType, DataType computeType) {
        this.parameterType = parameterType;
        this.computeType = computeType;
    }

    /**
     * Returns the canonical state dtype: F32 for mixed policies, otherwise the selected pure floating dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="precisionAccessors"}
     * @return logical dtype of authoritative parameter leaves and automatic floating state
     */
    public DataType parameterType() {
        return parameterType;
    }

    /**
     * Returns the preferred forward target; sensitive mixed operations may instead produce F32.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="precisionAccessors"}
     * @return preferred floating compute target, not a universal internal accumulation dtype
     */
    public DataType computeType() {
        return computeType;
    }
}
