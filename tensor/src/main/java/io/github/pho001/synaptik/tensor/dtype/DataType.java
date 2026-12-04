package io.github.pho001.synaptik.tensor.dtype;

/**
 * Logical scalar representations, independent of a runtime's physical buffer allocation.
 * Choosing a dtype does not guarantee every operation is supported by every backend.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataType"}
 * @see ScalarValue
 * @see DataTypePromotion
 */
public enum DataType {
    /** IEEE-754 binary64. */
    FLOAT64(Category.FLOATING, 64),
    /** IEEE-754 binary32; the default floating expression type. */
    FLOAT32(Category.FLOATING, 32),
    /** Sixteen-bit floating format with eight exponent bits and seven fraction bits. */
    BFLOAT16(Category.FLOATING, 16),
    /** IEEE-754 binary16. */
    FLOAT16(Category.FLOATING, 16),
    /** Eight-bit E4M3 floating representation. */
    FLOAT8_E4M3(Category.FLOATING, 8),
    /** Eight-bit E5M2 floating representation. */
    FLOAT8_E5M2(Category.FLOATING, 8),
    /** Signed 32-bit two's-complement integer. */
    INT32(Category.INTEGRAL, 32),
    /** Signed 64-bit two's-complement integer, also used for indices and RNG state. */
    INT64(Category.INTEGRAL, 64),
    /** Boolean predicate representation with a logical width of eight bits. */
    BOOL(Category.BOOLEAN, 8);

    private final Category category;
    private final int bitWidth;

    DataType(Category category, int bitWidth) {
        this.category = category;
        this.bitWidth = bitWidth;
    }

    /**
     * {@return scalar category used by operation admission and promotion}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataType"}
     */
    public Category category() {
        return category;
    }

    /**
     * {@return logical format width in bits; not a physical allocation-size promise}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataType"}
     */
    public int bitWidth() {
        return bitWidth;
    }

    /**
     * {@return whether this format represents floating-point values}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataType"}
     */
    public boolean isFloating() {
        return category == Category.FLOATING;
    }

    /**
     * Largest unsigned floating storage encoding after the sign bit is removed, excluding NaNs.
     * This is positive infinity for formats that have it, or the largest finite encoding otherwise.
     * @throws IllegalArgumentException if this is not a floating format
     */
    public long floatingOrderedMagnitudeLimit() {
        return switch (this) {
            case FLOAT64 -> 0x7ff0_0000_0000_0000L;
            case FLOAT32 -> 0x7f80_0000L;
            case BFLOAT16 -> 0x7f80L;
            case FLOAT16 -> 0x7c00L;
            case FLOAT8_E4M3 -> 0x7eL;
            case FLOAT8_E5M2 -> 0x7cL;
            default -> throw new IllegalArgumentException("Not a floating format: " + this);
        };
    }

    /**
     * {@return whether this format is INT32 or INT64, excluding BOOL}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataType"}
     */
    public boolean isIntegral() {
        return category == Category.INTEGRAL;
    }

    /**
     * {@return whether this format is BOOL}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataType"}
     */
    public boolean isBoolean() {
        return category == Category.BOOLEAN;
    }

    /**
     * {@return FLOAT32, the default used where a floating dtype is required}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataType"}
     */
    public static DataType defaultFloating() {
        return FLOAT32;
    }

    /**
     * Broad scalar kinds used for type validation; BOOL is not an integer category.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataType"}
     */
    public enum Category {
        /** Real-valued floating formats, including reduced-precision formats. */
        FLOATING,
        /** Signed integer formats. */
        INTEGRAL,
        /** Logical truth values. */
        BOOLEAN
    }
}
