package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import java.util.Objects;

/**
 * Nonnegative encoded-size limits for a run checkpoint and its embedded model document.
 *
 * <p>Consumer example (explicit initialization and ownership):</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 * @param maxFileBytes nonnegative ceiling on total encoded document bytes
 * @param maxStringBytes nonnegative maximum UTF-8 byte length of an individual persisted string
 * @param maxSourceStateBytes nonnegative maximum opaque batch-source payload size
 * @param artifactLimits limits applied to the embedded frozen model program and state document
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public record RunCheckpointLimits(long maxFileBytes, int maxStringBytes, int maxSourceStateBytes,
                                  ArtifactLimits artifactLimits) {
    /**
     * Validates and snapshots the immutable RunCheckpointLimits components described by this record.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param maxFileBytes nonnegative ceiling on total encoded document bytes
     * @param maxStringBytes nonnegative maximum UTF-8 byte length of an individual persisted string
     * @param maxSourceStateBytes nonnegative maximum opaque batch-source payload size
     * @param artifactLimits limits applied to the embedded frozen model program and state document
     * @throws IllegalArgumentException if the documented scalar ranges, schema, count, or cross-field invariants are violated
     */
    public RunCheckpointLimits {
        if (maxFileBytes < 0 || maxStringBytes < 0 || maxSourceStateBytes < 0) {
            throw new IllegalArgumentException("checkpoint limits must be nonnegative");
        }
        Objects.requireNonNull(artifactLimits, "artifactLimits");
    }
    /**
     * 2 GiB envelope, 4 KiB per UTF-8 string, 1 MiB sampler state, default artifact limits.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @return a 2 GiB checkpoint ceiling, 4096 UTF-8 bytes/string, 1 MiB/source payload and default embedded artifact limits
     */
    public static RunCheckpointLimits defaults() {
        return new RunCheckpointLimits(2L << 30, 4096, 1 << 20, ArtifactLimits.defaults());
    }
}
