package io.github.pho001.synaptik.execution.embedding;

import java.nio.file.Path;

/**
 * Explicit host-side embedding loading; creating a source performs no file or backend access.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingRows"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public final class EmbeddingSources {
    private EmbeddingSources() {}

    /**
     * Creates a selective GloVe text source. Alignment is required; defaults are zero padding,
     * zero unknown, and rejection of missing ordinary vocabulary tokens.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="embeddingRows"}
     * @param path borrowed strict GloVe text source path; loading is deferred until the configured source load call
     * @return a cold caller-coordinated explicit GloVe loading configuration
     */
    public static GloveSource glove(Path path) { return new GloveSource(path); }
}
