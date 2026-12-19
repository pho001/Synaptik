package io.github.pho001.synaptik.data.sequence;

import io.github.pho001.synaptik.data.sequence.internal.SequenceRow;

/**
 * Immutable plain-data padded sequences with defensive array getters and no runtime lifetime.
 * Tokens and mask share the selected flattened layout; lengths always follow batch order.
 * Validity comes from positions, never from token values. LEFT padding does not describe
 * prefix-length RNN inputs: consumers must use the valid mask or select RIGHT padding.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
 */
public final class PaddedSequenceBatch {
    private final int batchSize;
    private final int maxLength;
    private final PaddingSide paddingSide;
    private final SequenceAxisOrder axisOrder;
    private final long[] tokens;
    private final long[] lengths;
    private final long validCount;

    /** Package-private transfer of arrays allocated exclusively by LongSequenceBatcher. */
    PaddedSequenceBatch(int batchSize, int maxLength, PaddingSide paddingSide,
                        SequenceAxisOrder axisOrder, long[] tokens, long[] lengths, long validCount) {
        this.batchSize = batchSize;
        this.maxLength = maxLength;
        this.paddingSide = paddingSide;
        this.axisOrder = axisOrder;
        this.tokens = tokens;
        this.lengths = lengths;
        this.validCount = validCount;
    }

    /** {@return number of input sequence rows, including empty rows} */
    public int batchSize() { return batchSize; }
    /** {@return selected time width, either explicit or the batch maximum} */
    public int maxLength() { return maxLength; }
    /** {@return side on which invalid positions were placed} */
    public PaddingSide paddingSide() { return paddingSide; }
    /** {@return selected [batch,time] or [time,batch] dense flattening order} */
    public SequenceAxisOrder axisOrder() { return axisOrder; }
    /** {@return defensive token copy in the selected layout; values do not encode validity} */
    public long[] tokens() { return tokens.clone(); }
    /** {@return defensive retained post-truncation lengths in original batch order} */
    public long[] lengths() { return lengths.clone(); }
    /** {@return sum of retained sequence lengths, equal to true positions in validMask} */
    public long validCount() { return validCount; }

    /**
     * Computes retained-position validity, never comparing token values with the padding value.
     * @return fresh boolean array in exactly the selected token layout
     */
    public boolean[] validMask() {
        boolean[] mask = new boolean[tokens.length];
        for (int row = 0; row < batchSize; row++) {
            int length = (int) lengths[row];
            int start = SequenceRow.validStart(maxLength, length, paddingSide);
            for (int step = start; step < start + length; step++) {
                int index = axisOrder == SequenceAxisOrder.BATCH_MAJOR
                        ? row * maxLength + step : step * batchSize + row;
                mask[index] = true;
            }
        }
        return mask;
    }
}
