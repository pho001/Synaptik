package io.github.pho001.synaptik.data.text;

import io.github.pho001.synaptik.data.sequence.LongSequenceBatcher;
import io.github.pho001.synaptik.data.sequence.PaddedSequenceBatch;
import io.github.pho001.synaptik.data.sequence.PaddingSide;
import io.github.pho001.synaptik.data.sequence.SequenceAxisOrder;
import io.github.pho001.synaptik.data.sequence.TruncationSide;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/**
 * Frozen text batching configuration. Encodes each string once and delegates padding once,
 * using tokenizer PAD=0. Fixed width and truncation are opt-in; no normalization or runtime ownership.
 * LEFT padding requires mask-aware consumers, not prefix-length RNN semantics.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textSequenceBatching"}
 * @see LongSequenceBatcher
 */
public final class TextSequenceBatcher {
    private final WhitespaceTokenizer tokenizer;
    private final LongSequenceBatcher batcher;

    private TextSequenceBatcher(WhitespaceTokenizer tokenizer, LongSequenceBatcher batcher) {
        this.tokenizer = tokenizer;
        this.batcher = batcher;
    }

    /**
     * Starts explicit layout/width configuration using the tokenizer's PAD ID.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textSequenceBatching"}
     * @param tokenizer immutable exact vocabulary, retained by the built configuration
     * @return reusable builder requiring paddingSide and axisOrder before build
     */
    public static Builder builder(WhitespaceTokenizer tokenizer) {
        return new Builder(Objects.requireNonNull(tokenizer, "tokenizer"));
    }

    /**
     * Encodes ordered rows once and pads them once; no source string is retained by the result.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textSequenceBatching"}
     * @param texts nonnull ordered strings, including empty strings
     * @return immutable tokens, retained lengths and position-derived mask
     * @throws IllegalArgumentException if width/truncation policy or Java output size is violated
     */
    public PaddedSequenceBatch batch(List<String> texts) {
        Objects.requireNonNull(texts, "texts");
        List<long[]> encoded = new ArrayList<>(texts.size());
        int row = 0;
        for (String text : texts) {
            encoded.add(tokenizer.encode(Objects.requireNonNull(text, "texts row " + row)));
            row++;
        }
        return batcher.batch(encoded);
    }

    /**
     * Side and axis order have no defaults. Built configurations are independent.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textSequenceBatching"}
     */
    public static final class Builder {
        private final WhitespaceTokenizer tokenizer;
        private final LongSequenceBatcher.Builder batcher;

        private Builder(WhitespaceTokenizer tokenizer) {
            this.tokenizer = tokenizer;
            batcher = LongSequenceBatcher.builder().paddingValue(tokenizer.paddingId());
        }

        /**
         * Chooses where invalid padding positions go.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textSequenceBatching"}
         * @param side RIGHT appends padding; LEFT prepends it and needs mask-aware consumers
         * @return this builder
         */
        public Builder paddingSide(PaddingSide side) {
            batcher.paddingSide(side);
            return this;
        }

        /**
         * Chooses flattened token/mask layout.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textSequenceBatching"}
         * @param order BATCH_MAJOR [batch,time] or TIME_MAJOR [time,batch]
         * @return this builder
         */
        public Builder axisOrder(SequenceAxisOrder order) {
            batcher.axisOrder(order);
            return this;
        }

        /**
         * Fixes width for every batch, including empty input.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textSequenceBatching"}
         * @param length nonnegative time width; overlong rows reject unless truncate is selected
         * @return this builder
         * @throws IllegalArgumentException if length is negative
         */
        public Builder length(int length) {
            batcher.length(length);
            return this;
        }

        /**
         * Explicitly permits overlong encoded text when a fixed length is configured.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textSequenceBatching"}
         * @param side LEFT keeps suffix tokens; RIGHT keeps prefix tokens
         * @return this builder
         */
        public Builder truncate(TruncationSide side) {
            batcher.truncate(side);
            return this;
        }

        /**
         * Freezes an independent configuration without changing the tokenizer.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textSequenceBatching"}
         * @return immutable text collator
         * @throws IllegalStateException if side/layout is missing or truncation lacks fixed length
         */
        public TextSequenceBatcher build() {
            return new TextSequenceBatcher(tokenizer, batcher.build());
        }
    }
}
