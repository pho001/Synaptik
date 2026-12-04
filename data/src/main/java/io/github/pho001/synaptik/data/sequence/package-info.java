/**
 * Plain-data sequence padding, explicit truncation/layout and metadata-only fixed-width buckets.
 * Validity follows retained positions, never token equality with PAD. LEFT padding requires mask-aware
 * consumers; prefix-length sequence consumers generally require RIGHT padding. Buckets describe fixed
 * signatures rather than implicit dynamic shapes and do not read, truncate or drop samples.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tokenPadding"}
 * @see io.github.pho001.synaptik.data.sequence.LongSequenceBatcher
 */
package io.github.pho001.synaptik.data.sequence;
