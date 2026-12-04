package io.github.pho001.synaptik.data.sequence;

import java.util.List;
import java.util.Objects;

/**
 * Immutable padding configuration with optional fixed width and explicit truncation.
 * By default width is the batch maximum, including zero for empty input.
 * No input arrays are retained or sliced. Callers must not mutate inputs during batching.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
 */
public final class LongSequenceBatcher {
    private final long paddingValue;
    private final PaddingSide paddingSide;
    private final SequenceAxisOrder axisOrder;
    private final int length;
    private final TruncationSide truncationSide;

    private LongSequenceBatcher(Builder builder) {
        paddingValue = builder.paddingValue;
        paddingSide = builder.paddingSide;
        axisOrder = builder.axisOrder;
        length = builder.length;
        truncationSide = builder.truncationSide;
    }

    /**
     * {@return new builder requiring explicit padding value, padding side and axis order}
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
     */
    public static Builder builder() { return new Builder(); }

    /**
     * Collates sequences into fresh immutable plain-data output.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
     * @param sequences ordered nonnull rows; arrays are not retained and must not mutate during this call
     * @return selected-layout tokens, retained lengths and position-based validity metadata
     * @throws IllegalArgumentException if a row exceeds fixed width without truncation or output exceeds array limits
     */
    public PaddedSequenceBatch batch(List<long[]> sequences) {
        Objects.requireNonNull(sequences, "sequences");
        int batchSize = sequences.size();
        int maxLength = Math.max(0, length);
        int row = 0;
        for (long[] sequence : sequences) {
            Objects.requireNonNull(sequence, "sequences row " + row);
            if (length < 0) {
                maxLength = Math.max(maxLength, sequence.length);
            } else if (sequence.length > length && truncationSide == null) {
                throw new IllegalArgumentException("Sequence row " + row + " exceeds fixed length " + length);
            }
            if ((long) batchSize * maxLength > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Batch element count exceeds Java array limit");
            }
            row++;
        }
        long elements = (long) batchSize * maxLength;
        if (elements > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Batch element count exceeds Java array limit: " + elements);
        }
        long[] tokens = new long[(int) elements];
        long[] lengths = new long[batchSize];
        long validCount = 0;
        row = 0;
        for (long[] sequence : sequences) {
            int retained = Math.min(sequence.length, maxLength);
            lengths[row] = retained;
            validCount += retained;
            int sourceStart = truncationSide == TruncationSide.LEFT ? sequence.length - retained : 0;
            int start = paddingSide == PaddingSide.LEFT ? maxLength - retained : 0;
            for (int step = 0; step < maxLength; step++) {
                int source = step - start;
                int index = axisOrder == SequenceAxisOrder.BATCH_MAJOR
                        ? row * maxLength + step : step * batchSize + row;
                tokens[index] = source >= 0 && source < retained ? sequence[sourceStart + source] : paddingValue;
            }
            row++;
        }
        return new PaddedSequenceBatch(batchSize, maxLength, paddingSide, axisOrder, tokens, lengths, validCount);
    }

    /**
     * Reusable caller-coordinated builder. Padding and layout are required; last setting wins.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
     */
    public static final class Builder {
        private long paddingValue;
        private boolean hasPaddingValue;
        private PaddingSide paddingSide;
        private SequenceAxisOrder axisOrder;
        private int length = -1;
        private TruncationSide truncationSide;

        private Builder() { }

        /**
         * Selects the exact long stored only in invalid padded positions.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
         * @param value unrestricted signed-long padding token; validity never compares token values
         * @return this reusable builder
         */
        public Builder paddingValue(long value) {
            paddingValue = value;
            hasPaddingValue = true;
            return this;
        }

        /**
         * Selects valid-prefix or valid-suffix placement.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
         * @param side RIGHT appends padding; LEFT prepends it and requires mask-aware consumers
         * @return this builder
         */
        public Builder paddingSide(PaddingSide side) {
            paddingSide = Objects.requireNonNull(side, "paddingSide");
            return this;
        }

        /**
         * Selects dense flattening order shared by tokens and validity mask.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
         * @param order BATCH_MAJOR is [batch,time], TIME_MAJOR is [time,batch]
         * @return this builder
         */
        public Builder axisOrder(SequenceAxisOrder order) {
            axisOrder = Objects.requireNonNull(order, "axisOrder");
            return this;
        }

        /**
         * Fixes output width, including for empty input; otherwise width is the current batch maximum.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
         * @param length nonnegative time positions retained/padded per row
         * @return this builder
         * @throws IllegalArgumentException if length is negative
         */
        public Builder length(int length) {
            if (length < 0) throw new IllegalArgumentException("length must be nonnegative");
            this.length = length;
            return this;
        }

        /**
         * Explicitly permits overlong rows; requires fixed length when built.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
         * @param side LEFT removes prefix/keeps suffix; RIGHT removes suffix/keeps prefix
         * @return this builder
         */
        public Builder truncate(TruncationSide side) {
            truncationSide = Objects.requireNonNull(side, "truncationSide");
            return this;
        }

        /**
         * Freezes an independent configuration; builder remains reusable.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
         * @return immutable long-sequence collator
         * @throws IllegalStateException if required padding/layout choices or truncation width are missing
         */
        public LongSequenceBatcher build() {
            if (!hasPaddingValue || paddingSide == null || axisOrder == null) {
                throw new IllegalStateException("Select paddingValue, paddingSide and axisOrder before build");
            }
            if (truncationSide != null && length < 0) {
                throw new IllegalStateException("Select length before building with truncation");
            }
            return new LongSequenceBatcher(this);
        }
    }
}
