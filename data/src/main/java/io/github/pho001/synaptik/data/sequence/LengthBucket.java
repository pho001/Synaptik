package io.github.pho001.synaptik.data.sequence;

/**
 * Immutable nonempty fixed-width metadata plan, created by {@link LengthBuckets#partition}.
 * No sample data is retained by this plan.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="lengthBucketPlans"}
 */
public final class LengthBucket {
    private final int length;
    private final int[] indices;

    /** Transfers an exclusively owned, validated array from LengthBuckets. */
    LengthBucket(int length, int[] indices) {
        this.length = length;
        this.indices = indices;
    }

    /** {@return nonnegative maximum sequence width selected for this bucket} */
    public int length() { return length; }
    /** {@return number of original samples assigned to this nonempty bucket} */
    public int size() { return indices.length; }
    /** {@return defensive copy of original dataset indices, in original relative order} */
    public int[] indices() { return indices.clone(); }
}
