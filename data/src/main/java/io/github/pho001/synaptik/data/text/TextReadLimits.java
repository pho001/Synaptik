package io.github.pho001.synaptik.data.text;

/**
 * Complete encoded-content and decoder-emitted UTF-16 limits, including any emitted line terminators/BOM.
 * For example, {@code new TextReadLimits(1024, 512)} admits at most 1024 bytes and 512 UTF-16 units.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
 * @param maxBytes nonnegative encoded byte ceiling
 * @param maxChars nonnegative decoded UTF-16 code-unit ceiling, not code points or tokens
 */
public record TextReadLimits(long maxBytes, int maxChars) {
    /**
     * Sets independent complete encoded/decoded ceilings; no memory is reserved.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
     * @param maxBytes nonnegative encoded-byte allowance
     * @param maxChars nonnegative decoded UTF-16 code-unit allowance
     * @throws IllegalArgumentException if either ceiling is negative
     */
    public TextReadLimits {
        if (maxBytes < 0 || maxChars < 0) {
            throw new IllegalArgumentException("Text limits must be nonnegative");
        }
    }

    /**
     * {@return 64 MiB encoded bytes and 16 Mi UTF-16 units; no heap is reserved}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
     */
    public static TextReadLimits defaults() {
        return new TextReadLimits(64L * 1024 * 1024, 16 * 1024 * 1024);
    }
}
