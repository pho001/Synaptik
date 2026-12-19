package io.github.pho001.synaptik.data.embedding;

import io.github.pho001.synaptik.data.text.WhitespaceTokenizer;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Caller-coordinated mutable configuration for explicit GloVe loading, without backend state.
 * Defaults: PAD=zero, UNK=zero, missing ordinary tokens=ERROR. Only {@link #load()} reads the file;
 * its caller-owned F32 result is independent of both this builder and the source file.
 *
 * <p>PAD/UNK row initialization and missing ordinary-token policy are independent. Means include only found ordinary target-vocabulary rows and reject an empty found set. Loading yields an aligned detached F32 table; training/freeze behavior belongs to the model parameter selection, not this loader.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingRows"}
 *
 * @see GloveReader
 */
public final class GloveSource {
    /**
     * Aligned vectors in tokenizer order, including both reserved rows.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingRows"}
     * @param rows number of vocabulary entries
     * @param dimension components per row
     * @param values caller-owned row-major values, stored without copying
     */
    public record Table(int rows, int dimension, float[] values) {
        /** Checks the dimensions against the supplied storage. */
        public Table {
            if (rows < 2 || dimension <= 0 || (long) rows * dimension != values.length)
                throw new IllegalArgumentException("Invalid aligned embedding dimensions");
        }
    }

    private final Path path;
    private WhitespaceTokenizer tokenizer;
    private EmbeddingRow padding = EmbeddingRow.zero();
    private EmbeddingRow unknown = EmbeddingRow.zero();
    private MissingTokens missingTokens = MissingTokens.ERROR;

    /**
     * Configures a GloVe text source without reading the file.
     *
     * @param path GloVe text file to read when {@link #load()} is called
     */
    public GloveSource(Path path) { this.path = Objects.requireNonNull(path, "path"); }

    /**
     * Uses exact ordinary token IDs starting at 2, with PAD=0 and UNK=1.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingRows"}
     * @param tokenizer frozen target vocabulary with PAD ID 0, UNK ID 1, and ordinary token IDs starting at 2
     * @return this builder using the exact frozen tokenizer row IDs
     */
    public GloveSource alignTo(WhitespaceTokenizer tokenizer) {
        this.tokenizer = Objects.requireNonNull(tokenizer, "tokenizer");
        return this;
    }

    /**
     * Configures initialization of the reserved PAD embedding row, independently of sequence padding geometry.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingRows"}
     * @param row explicit reserved-row initializer policy: zero, ordinary-vocabulary mean, or an exact source token
     * @return this builder with the PAD reserved-row initializer replaced
     */
    public GloveSource padding(EmbeddingRow row) {
        padding = Objects.requireNonNull(row, "padding");
        return this;
    }

    /**
     * Configures initialization of the reserved UNK embedding row, independently of ordinary missing-token policy.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingRows"}
     * @param row explicit reserved-row initializer policy: zero, ordinary-vocabulary mean, or an exact source token
     * @return this builder with the UNK reserved-row initializer replaced
     */
    public GloveSource unknown(EmbeddingRow row) {
        unknown = Objects.requireNonNull(row, "unknown");
        return this;
    }

    /**
     * Selects whether missing ordinary target tokens reject, become zero, or copy the resolved UNK row.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingRows"}
     * @param policy ordinary absent-token behavior: ERROR, ZERO, or copy the resolved UNK row
     * @return this builder with ordinary missing-token behavior replaced
     */
    public GloveSource missingTokens(MissingTokens policy) {
        missingTokens = Objects.requireNonNull(policy, "missingTokens");
        return this;
    }

    /**
     * Reads the source into a new row-major table in tokenizer order.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingRows"}
     *
     * @throws IOException if reading or parsing the source fails
     * @throws IllegalStateException if alignment has not been configured
     * @throws IllegalArgumentException if a configured token is missing, a mean is undefined,
     *         or the aligned table cannot be represented by a Java array
     * @return a new F32 table whose values belong to the caller
     */
    public Table load() throws IOException {
        if (tokenizer == null) throw new IllegalStateException("alignTo(tokenizer) is required before load()");
        List<String> ordinary = tokenizer.ordinaryTokens();
        Map<String, Integer> requestedRows = new LinkedHashMap<>();
        for (String token : ordinary) requestedRows.put(token, requestedRows.size());
        request(padding, requestedRows);
        request(unknown, requestedRows);
        EmbeddingVectors source = GloveReader.read(path, new ArrayList<>(requestedRows.keySet()));
        int dimension = source.dimension();
        int values;
        try {
            values = Math.multiplyExact(tokenizer.vocabularySize(), dimension);
        } catch (ArithmeticException overflow) {
            throw new IllegalArgumentException("Aligned embedding table exceeds Java array capacity", overflow);
        }
        float[] table = new float[values];
        float[] mean = padding.kind() == EmbeddingRow.Kind.MEAN || unknown.kind() == EmbeddingRow.Kind.MEAN
                ? mean(source, ordinary.size(), dimension) : null;
        resolve(padding, source, requestedRows, mean, table, 0);
        resolve(unknown, source, requestedRows, mean, table, dimension);
        for (int row = 0; row < ordinary.size(); row++) {
            int offset = (row + 2) * dimension;
            if (source.contains(row)) {
                source.copyRowTo(row, table, offset);
            } else {
                switch (missingTokens) {
                    case ERROR -> throw new IllegalArgumentException("Missing source embedding for token '" + ordinary.get(row) + "'");
                    case ZERO -> { /* The newly allocated row is already zero. */ }
                    case USE_UNKNOWN -> System.arraycopy(table, dimension, table, offset, dimension);
                }
            }
        }
        return new Table(tokenizer.vocabularySize(), dimension, table);
    }

    private static void request(EmbeddingRow policy, Map<String, Integer> requestedRows) {
        if (policy.kind() == EmbeddingRow.Kind.TOKEN && !requestedRows.containsKey(policy.token())) {
            requestedRows.put(policy.token(), requestedRows.size());
        }
    }

    private static float[] mean(EmbeddingVectors source, int ordinaryRows, int dimension) {
        double[] sums = new double[dimension];
        float[] values = new float[dimension];
        int found = 0;
        for (int row = 0; row < ordinaryRows; row++) {
            if (!source.contains(row)) continue;
            source.copyRowTo(row, values, 0);
            for (int column = 0; column < dimension; column++) sums[column] += values[column];
            found++;
        }
        if (found == 0) throw new IllegalArgumentException("Mean embedding is undefined: no ordinary vocabulary token was found");
        for (int column = 0; column < dimension; column++) values[column] = (float) (sums[column] / found);
        return values;
    }

    private static void resolve(EmbeddingRow policy, EmbeddingVectors source,
                                Map<String, Integer> requestedRows, float[] mean,
                                float[] destination, int offset) {
        switch (policy.kind()) {
            case ZERO -> { /* The newly allocated row is already zero. */ }
            case MEAN -> System.arraycopy(mean, 0, destination, offset, source.dimension());
            case TOKEN -> {
                int row = requestedRows.get(policy.token());
                if (!source.contains(row)) {
                    throw new IllegalArgumentException("Missing source embedding for token '" + policy.token() + "'");
                }
                source.copyRowTo(row, destination, offset);
            }
        }
    }
}
