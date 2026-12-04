package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Objects;

/**
 * Immutable, explicitly loaded F32 row-major values, separate from every symbolic Tensor.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="embeddingInspection"}
 */
public final class EmbeddingWeights {
    private final int vocabularySize;
    private final int embeddingSize;
    private final float[] values;

    private EmbeddingWeights(int vocabularySize, int embeddingSize, float[] values) {
        this.vocabularySize = vocabularySize;
        this.embeddingSize = embeddingSize;
        this.values = values;
    }

    /**
     * Copies caller values; rows must already match the tokenizer's exact IDs, including specials.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="embeddingInspection"}
     * @param vocabularySize positive table row count; rows must already match tokenizer IDs including special tokens
     * @param embeddingSize positive number of floating features stored per vocabulary row
     * @param values row-major F32 host elements, exactly vocabularySize times embeddingSize long; copied independently of the caller array
     * @throws IllegalArgumentException if either dimension is not positive or the element count does not match
     * @throws ArithmeticException if the declared dimension product exceeds integer capacity
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public static EmbeddingWeights copyOf(int vocabularySize, int embeddingSize, float[] values) {
        Objects.requireNonNull(values, "values");
        if (vocabularySize <= 0 || embeddingSize <= 0)
            throw new IllegalArgumentException("Embedding dimensions must be positive");
        if (Math.multiplyExact(vocabularySize, embeddingSize) != values.length)
            throw new IllegalArgumentException("Embedding value count does not match the declared dimensions");
        return new EmbeddingWeights(vocabularySize, embeddingSize, values.clone());
    }

    /**
     * Returns the table row count, including any tokenizer special-token rows.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="embeddingInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public int vocabularySize() { return vocabularySize; }
    /**
     * Returns the number of floating features in each vocabulary row.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="embeddingInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public int embeddingSize() { return embeddingSize; }

    /**
     * Returns an independent copy for explicit host inspection.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="embeddingInspection"}
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public float[] copyValues() { return values.clone(); }

    byte[] initialize(StateEntry entry, long seed) {
        if (!entry.descriptor().shape().equals(Shape.of(vocabularySize, embeddingSize)))
            throw new IllegalArgumentException("Pretrained embedding shape mismatch: " + entry.name());
        DataType type = entry.descriptor().dataType();
        if (!type.isFloating()) throw new IllegalArgumentException("Embedding parameters must be floating");
        long byteSize = entry.byteSize();
        if (byteSize > Integer.MAX_VALUE - 8)
            throw new IllegalArgumentException("Embedding exceeds detached host snapshot capacity");
        byte[] bytes = new byte[(int) byteSize];
        ByteBuffer output = ByteBuffer.wrap(bytes).order(ByteOrder.nativeOrder());
        switch (type) {
            case FLOAT32 -> output.asFloatBuffer().put(values);
            case FLOAT64 -> { for (float value : values) output.putDouble(value); }
            case FLOAT16 -> { for (float value : values) output.putShort(Float16Bits.fromFloat(value)); }
            case BFLOAT16 -> { for (float value : values) output.putShort(BFloat16Bits.fromFloat(value)); }
            case FLOAT8_E4M3 -> { for (float value : values) output.put(Float8E4M3Bits.fromDouble(value)); }
            case FLOAT8_E5M2 -> { for (float value : values) output.put(Float8E5M2Bits.fromDouble(value)); }
            default -> throw new IllegalArgumentException("Embedding parameters must be floating");
        }
        return bytes;
    }
}
