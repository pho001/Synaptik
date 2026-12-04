package io.github.pho001.synaptik.tensor.shape;

import java.util.Objects;

/**
 * A named dynamic dimension whose numeric size is represented by a stable symbolic name.
 *
 * <p>The symbol expresses compile-time identity only. It is not mutable runtime state and does not
 * bind a concrete size. Unlike an {@link ExpressionDimension}, this value names one input extent
 * rather than retaining a derived formula or a constrained unknown. Leading and trailing Unicode
 * whitespace is removed before the value is stored, making equality and hashing use the canonical
 * stripped symbol.</p>
 *
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensions"}
 *
 * @param symbol non-null, non-blank symbolic dimension name
 */
public record DynamicDimension(String symbol) implements Dimension {
    /**
     * Creates a symbolic dynamic dimension and canonicalizes its name with {@link String#strip()}.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensions"}
     *
     * @param symbol non-null name containing at least one non-whitespace character
     * @throws NullPointerException if {@code symbol} is {@code null}
     * @throws IllegalArgumentException if the stripped symbol is blank
     */
    public DynamicDimension {
        symbol = Objects.requireNonNull(symbol, "symbol").strip();
        if (symbol.isBlank()) {
            throw new IllegalArgumentException("Dynamic dimension symbol must not be blank");
        }
    }

    /**
     * Returns the canonical symbolic name of this dimension.
     *
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportDimensions"}
     *
     * @return non-null, non-blank symbol with leading and trailing whitespace removed
     */
    public String symbol() {
        return symbol;
    }
}
