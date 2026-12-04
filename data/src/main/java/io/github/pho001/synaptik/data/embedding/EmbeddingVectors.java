package io.github.pho001.synaptik.data.embedding;

import java.util.Objects;

/**
 * Immutable requested-row-ordered vectors; absence is distinct from a present zero vector.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tinyReaders"}
 */
public final class EmbeddingVectors {
    private final int dimension;
    private final float[] values;
    private final boolean[] present;

    // The reader transfers ownership of both arrays and never exposes them elsewhere.
    EmbeddingVectors(int dimension, float[] values, boolean[] present) {
        this.dimension = dimension;
        this.values = values;
        this.present = present;
    }

    /** {@return positive number of float components per source row} */
    public int dimension() { return dimension; }
    /** {@return requested row count, including duplicate requests and absent tokens} */
    public int size() { return present.length; }

    /**
     * Checks actual source presence, not whether retained storage contains nonzero components.
     * @param requestedRow zero-based position in the reader's requested-token list
     * @return whether that token occurred in the source
     * @throws IndexOutOfBoundsException if the requested row is outside this result
     */
    public boolean contains(int requestedRow) {
        Objects.checkIndex(requestedRow, size());
        return present[requestedRow];
    }

    /**
     * Copies one present row into caller-owned storage.
     * @param requestedRow zero-based requested-token position, not source-file line number
     * @param destination caller array with room for {@link #dimension()} floats from offset
     * @param offset zero-based first destination component
     * @throws IndexOutOfBoundsException if row or destination range is invalid
     * @throws IllegalStateException if the token was absent; missing is not a zero embedding
     */
    public void copyRowTo(int requestedRow, float[] destination, int offset) {
        Objects.checkIndex(requestedRow, size());
        Objects.requireNonNull(destination, "destination");
        Objects.checkFromIndexSize(offset, dimension, destination.length);
        if (!present[requestedRow]) {
            throw new IllegalStateException("No source embedding for requested row " + requestedRow);
        }
        System.arraycopy(values, requestedRow * dimension, destination, offset, dimension);
    }
}
