/**
 * Streaming strict UTF-8 requested-row GloVe decoding without Tensor/runtime ownership.
 * Requested order and duplicates are preserved, while missing source tokens remain explicitly absent.
 * Callers choose missing-row initialization rather than treating missing rows as zero embeddings.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tinyReaders"}
 * @see io.github.pho001.synaptik.data.embedding.GloveReader
 */
package io.github.pho001.synaptik.data.embedding;
