/**
 * Explicit fixed-batch tail policy and frozen deterministic sample-level shuffle/cursor semantics.
 * A sampler owns mutable ordering coordinates, not data loading or content identity. It is owner-thread
 * coordinated; execution sources add non-consuming peek and successful-step acknowledgment protocols.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="samplerCursor"}
 * @see io.github.pho001.synaptik.data.sampling.BatchSampler
 */
package io.github.pho001.synaptik.data.sampling;
