package io.github.pho001.synaptik.data.sequence;

/**
 * Dense flattening order shared by tokens and masks, selected explicitly before batching.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
 */
public enum SequenceAxisOrder {
    /**
     * [batch,time], flattened offset {@code batchIndex * timeWidth + timeIndex}.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
     */
    BATCH_MAJOR,
    /**
     * [time,batch], flattened offset {@code timeIndex * batchSize + batchIndex}.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
     */
    TIME_MAJOR
}
