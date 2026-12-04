package io.github.pho001.synaptik.data;

import java.util.SplittableRandom;

/**
 * Immutable stage-local augmentation coordinates; no mutable RNG is checkpointed.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="deterministicTransforms"}
 * @param seed run seed; every signed-long bit pattern is permitted
 * @param epoch nonnegative epoch number, independent of worker scheduling
 * @param index nonnegative index in the dataset stage receiving this context
 */
public record SampleContext(long seed, long epoch, int index) {
    /**
     * Declares immutable augmentation coordinates.
     * @param seed unrestricted signed-long run seed
     * @param epoch nonnegative epoch number, not a worker-progress counter
     * @param index nonnegative index in the receiving dataset stage
     * @throws IllegalArgumentException if epoch or index is negative
     */
    public SampleContext {
        if (epoch < 0) throw new IllegalArgumentException("negative epoch");
        if (index < 0) throw new IllegalArgumentException("negative sample index");
    }

    /**
     * Returns a fresh deterministic stream (samplecontext.v1). With Java long wraparound, let
     * M(z) be the SplitMix64 finalizer: z=(z^(z>>>30))*0xbf58476d1ce4e5b9,
     * z=(z^(z>>>27))*0x94d049bb133111eb, then z^(z>>>31). The generator seed is
     * M(M(M(M(seed+0x9e3779b97f4a7c15)^epoch)^index)^stream).
     * Each call starts anew, independent of access order, threads, and other streams.
     * @param stream independent caller-chosen augmentation stream identifier; any long is valid
     * @return fresh generator restarted at this context/stream's deterministic beginning
     */
    public SplittableRandom random(long stream) {
        long value = mix(seed + 0x9e3779b97f4a7c15L);
        value = mix(value ^ epoch);
        value = mix(value ^ index);
        return new SplittableRandom(mix(value ^ stream));
    }

    private static long mix(long value) {
        value = (value ^ (value >>> 30)) * 0xbf58476d1ce4e5b9L;
        value = (value ^ (value >>> 27)) * 0x94d049bb133111ebL;
        return value ^ (value >>> 31);
    }
}
