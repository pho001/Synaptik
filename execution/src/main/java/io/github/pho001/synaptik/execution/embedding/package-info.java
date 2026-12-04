/**
 * Explicit alignment of external GloVe vectors to a frozen target vocabulary.
 *
 * <p>The loader is cold until load, returns detached immutable F32 weights, and retains no runtime. PAD and UNK initialization are independent from missing ordinary-token policy. A requested mean excludes reserved rows and source-only requests and rejects when no ordinary target token was found.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingRows"}
 *
 * @see io.github.pho001.synaptik.execution.embedding.EmbeddingSources
 */
package io.github.pho001.synaptik.execution.embedding;
