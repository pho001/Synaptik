package io.github.pho001.synaptik.data.sequence;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

/**
 * Pure metadata planning: no sample reads, dropping, padding or implicit truncation.
 * Each sample goes to the smallest fitting width, preserving dataset order within a bucket.
 * Inputs must not be mutated during partitioning; no input arrays are retained.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="lengthBucketPlans"}
 * Include the selected width in transform identity.
 * Each width requires a separately compiled native program and fixed-signature source;
 * this is not dynamic-shape dispatch. Explicitly hand off the full training snapshot
 * between bucket programs to preserve optimizer, scaler and RNG state. Resume within
 * a bucket must use that same fixed source plan.
 */
public final class LengthBuckets {
    private LengthBuckets() { }

    /**
     * Plans only nonempty buckets in increasing boundary order, without reading samples.
     * For lengths {@code [3,1,5,2]} and boundaries {@code [2,4,8]}, indices are
     * {@code [1,3]}, {@code [0]}, {@code [2]} respectively.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="lengthBucketPlans"}
     * @param sampleLengths nonnegative metadata in original sample order; not retained
     * @param maximumLengths at least one nonnegative strictly increasing width; every sample must fit
     * @return immutable nonempty plans preserving sample order inside each bucket
     * @throws IllegalArgumentException if lengths or boundaries are invalid or any sample is too long
     */
    public static List<LengthBucket> partition(int[] sampleLengths, int... maximumLengths) {
        Objects.requireNonNull(sampleLengths, "sampleLengths");
        Objects.requireNonNull(maximumLengths, "maximumLengths");
        int[] boundaries = maximumLengths.clone();
        if (boundaries.length == 0) {
            throw new IllegalArgumentException("At least one maximum length is required");
        }
        for (int bucket = 0; bucket < boundaries.length; bucket++) {
            if (boundaries[bucket] < 0 || (bucket > 0 && boundaries[bucket] <= boundaries[bucket - 1])) {
                throw new IllegalArgumentException("Maximum lengths must be nonnegative and strictly increasing");
            }
        }
        int[] counts = new int[boundaries.length];
        for (int length : sampleLengths) {
            if (length < 0 || length > boundaries[boundaries.length - 1]) {
                throw new IllegalArgumentException("Sample length is outside bucket boundaries: " + length);
            }
            int bucket = smallestFit(boundaries, length);
            counts[bucket] = Math.incrementExact(counts[bucket]);
        }
        int[][] indices = new int[boundaries.length][];
        int nonempty = 0;
        for (int bucket = 0; bucket < boundaries.length; bucket++) {
            if (counts[bucket] != 0) {
                indices[bucket] = new int[counts[bucket]];
                nonempty++;
            }
        }
        Arrays.fill(counts, 0);
        for (int index = 0; index < sampleLengths.length; index++) {
            int bucket = smallestFit(boundaries, sampleLengths[index]);
            indices[bucket][counts[bucket]++] = index;
        }
        List<LengthBucket> result = new ArrayList<>(nonempty);
        for (int bucket = 0; bucket < boundaries.length; bucket++) {
            if (indices[bucket] != null) {
                result.add(new LengthBucket(boundaries[bucket], indices[bucket]));
            }
        }
        return List.copyOf(result);
    }

    private static int smallestFit(int[] boundaries, int length) {
        int position = Arrays.binarySearch(boundaries, length);
        return position >= 0 ? position : -position - 1;
    }
}
