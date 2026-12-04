package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.execution.run.RunCheckpoints;
import java.io.IOException;
import java.nio.file.Path;

/**
 * Header-based classification of stored documents, independent of their file names.
 * <p>For UNKNOWN detection and nonmutating path preflight:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pathIdentity"}
 *
 * @see io.github.pho001.synaptik.execution.Execution
 */
public enum StoredDocumentKind {
    /**
     * Recognized frozen-model magic; full loading must still validate version and integrity.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     */
    MODEL,
    /**
     * Recognized run-checkpoint magic; full loading must still validate embedded documents.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     */
    RUN_CHECKPOINT,
    /**
     * Neither complete recognized magic prefix was found, including short files.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pathIdentity"}
     */
    UNKNOWN;

    /**
     * Probes only format magic, not the version, payload or checksums. The corresponding loader
     * must validate the document before use. Short or unrecognized headers return {@link #UNKNOWN};
     * filesystem failures propagate to the caller.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="trainingAndResume"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return MODEL, RUN_CHECKPOINT, or UNKNOWN according to recognized magic only
     * @throws java.io.IOException if the path cannot be opened or its header cannot be read
     */
    public static StoredDocumentKind detect(Path path) throws IOException {
        if (Artifacts.hasHeader(path)) return MODEL;
        if (RunCheckpoints.hasHeader(path)) return RUN_CHECKPOINT;
        return UNKNOWN;
    }
}
