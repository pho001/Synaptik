package io.github.pho001.synaptik.artifact.checkpoint;

/**
 * Nonnegative resource ceilings, checked on both save and load. maxValueBytes applies separately
 * to each dense payload; maxFileBytes includes metadata and checksum. Cold snapshots additionally
 * require each value to fit Integer.MAX_VALUE - 8 bytes and sufficient aggregate JVM heap.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
 * @param maxEntries maximum named state declarations
 * @param maxRank maximum axes per value
 * @param maxNameBytes maximum strict UTF-8 bytes per exact path
 * @param maxValueBytes maximum raw dense bytes for each value independently
 * @param maxFileBytes maximum complete encoded block including metadata and SHA-256
 */
public record CheckpointLimits(int maxEntries, int maxRank, int maxNameBytes,
        long maxValueBytes, long maxFileBytes) {
    /**
     * Declares ceilings without reserving heap; zero may reject all nonempty files.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
     * @param maxEntries maximum named declarations
     * @param maxRank maximum axes per declaration
     * @param maxNameBytes maximum UTF-8 bytes in one path
     * @param maxValueBytes maximum dense bytes per value
     * @param maxFileBytes maximum complete encoded bytes including checksum
     * @throws IllegalArgumentException if any ceiling is negative
     */
    public CheckpointLimits {
        if (maxEntries < 0 || maxRank < 0 || maxNameBytes < 0
                || maxValueBytes < 0 || maxFileBytes < 0) {
            throw new IllegalArgumentException("Checkpoint limits must be nonnegative");
        }
    }

    /**
     * Default cold-file policy: 10,000 entries, rank 64, 4 KiB names, 256 MiB/value, 1 GiB/file.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
     * @return immutable default resource policy, not a reservation of JVM heap
     */
    public static CheckpointLimits defaults() {
        return new CheckpointLimits(10_000, 64, 4096, 256L << 20, 1L << 30);
    }
}
