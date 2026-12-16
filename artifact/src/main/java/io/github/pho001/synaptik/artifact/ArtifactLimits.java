package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.checkpoint.CheckpointLimits;
import java.util.Objects;

/**
 * Resource ceilings checked during both encoding and decoding. Collection elements and UTF-8
 * string bytes are aggregate budgets across the program and stored values, not merely per-container
 * limits. File bytes include both checksums. State limits bound the embedded checkpoint, and its
 * per-value byte ceiling also applies to each raw sparse index or data vector.
 * These bounds limit cold allocation; sufficient heap for snapshots is still required.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
 * @param maxFileBytes complete artifact bytes including both nested and outer checksums
 * @param maxObjects maximum allowlisted program objects
 * @param maxCollectionElements aggregate elements across program collections
 * @param maxStringBytes maximum UTF-8 bytes in one string
 * @param maxTotalStringBytes aggregate UTF-8 string bytes across the program
 * @param maxDepth maximum nested program encoding depth
 * @param maxRank maximum logical tensor rank in program metadata
 * @param stateLimits independent embedded SYNSTATE checkpoint ceilings
 */
public record ArtifactLimits(long maxFileBytes, int maxObjects, int maxCollectionElements,
                             int maxStringBytes, long maxTotalStringBytes, int maxDepth,
                             int maxRank, CheckpointLimits stateLimits) {
    /**
     * Defines program/file budgets independently of nested raw-state budgets.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
     * @param maxFileBytes complete encoded bytes including nested and outer checksums
     * @param maxObjects allowlisted program-object allowance
     * @param maxCollectionElements aggregate elements across all program collections
     * @param maxStringBytes UTF-8 bytes permitted in one string
     * @param maxTotalStringBytes aggregate program-string byte allowance
     * @param maxDepth nested program-object depth allowance
     * @param maxRank maximum logical tensor rank
     * @param stateLimits nonnull embedded checkpoint ceilings
     * @throws IllegalArgumentException if any numeric ceiling is negative
     */
    public ArtifactLimits {
        if (maxFileBytes < 0 || maxObjects < 0 || maxCollectionElements < 0 || maxStringBytes < 0
                || maxTotalStringBytes < 0 || maxDepth < 0 || maxRank < 0) {
            throw new IllegalArgumentException("artifact limits must be nonnegative");
        }
        Objects.requireNonNull(stateLimits, "stateLimits");
    }

    /**
     * Uses 1 GiB/file, one million objects, four million elements, 1 MiB/string, 16 MiB strings,
     * depth 256, rank 64 and default checkpoint limits.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="resourcePolicies"}
     * @return immutable policy; callers still need enough heap for detached snapshots
     */
    public static ArtifactLimits defaults() {
        return new ArtifactLimits(1L << 30, 1_000_000, 4_000_000, 1 << 20, 16L << 20,
                256, 64, CheckpointLimits.defaults());
    }
}
