package io.github.pho001.synaptik.execution.embedding;

import java.util.Objects;

/**
 * An explicit, deterministic source for the padding or unknown embedding row.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingPolicies"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class EmbeddingRow {
    enum Kind { ZERO, MEAN, TOKEN }

    private final Kind kind;
    private final String token;

    private EmbeddingRow(Kind kind, String token) {
        this.kind = kind;
        this.token = token;
    }

    /**
     * Fills the reserved row with zeros.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingPolicies"}
     * @return a reserved-row policy producing all zero columns
     */
    public static EmbeddingRow zero() { return new EmbeddingRow(Kind.ZERO, null); }

    /**
     * Averages only ordinary target-vocabulary rows found in the source, excluding reserved
     * rows and extra source tokens. Loading fails if no ordinary vocabulary row was found.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingPolicies"}
     * @return a reserved-row policy averaging found ordinary target-vocabulary rows
     */
    public static EmbeddingRow mean() { return new EmbeddingRow(Kind.MEAN, null); }

    /**
     * Copies an exact source token, requesting it even when outside the target vocabulary.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingPolicies"}
     * @param token exact nonempty whitespace-free source token to copy, even when outside the target vocabulary
     * @return a reserved-row policy copying the exact requested source token
     */
    public static EmbeddingRow fromToken(String token) {
        Objects.requireNonNull(token, "token");
        if (token.isEmpty() || token.codePoints().anyMatch(Character::isWhitespace)) {
            throw new IllegalArgumentException("Source token must be nonempty without whitespace");
        }
        return new EmbeddingRow(Kind.TOKEN, token);
    }

    Kind kind() { return kind; }
    String token() { return token; }
}
