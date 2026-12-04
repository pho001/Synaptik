package io.github.pho001.synaptik.tensor.dtype;

import java.util.Objects;

/**
 * Shared type-category checks; operation inference selects eligibility and promotion selects precision.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataTypeRules"}
 */
public final class DataTypeRules {
    private DataTypeRules() {
    }

    /**
     * Requires a floating or signed-integral type, excluding Boolean.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataTypeRules"}
     *
     * @param dataType type to validate without converting any values
     * @param parameterName non-null input role used in diagnostics
     * @return the exact supplied type
     * @throws NullPointerException if the type or parameter name is null
     * @throws IllegalArgumentException if the type is not numeric
     */
    public static DataType requireNumeric(DataType dataType, String parameterName) {
        Objects.requireNonNull(parameterName, "parameterName");
        Objects.requireNonNull(dataType, parameterName);
        if (!dataType.isFloating() && !dataType.isIntegral()) {
            throw new IllegalArgumentException(
                    parameterName + " must be a numeric data type, but was " + dataType);
        }
        return dataType;
    }

    /**
     * Requires a floating type without implicitly converting integral or Boolean inputs.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDataTypeRules"}
     *
     * @param dataType type to validate without converting any values
     * @param parameterName non-null input role used in diagnostics
     * @return the exact supplied type
     * @throws NullPointerException if the type or parameter name is null
     * @throws IllegalArgumentException if the type is not floating
     */
    public static DataType requireFloating(DataType dataType, String parameterName) {
        Objects.requireNonNull(parameterName, "parameterName");
        Objects.requireNonNull(dataType, parameterName);
        if (!dataType.isFloating()) {
            throw new IllegalArgumentException(
                    parameterName + " must be a floating data type, but was " + dataType);
        }
        return dataType;
    }
}
