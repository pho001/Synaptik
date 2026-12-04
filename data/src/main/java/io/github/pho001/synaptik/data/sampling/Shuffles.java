package io.github.pho001.synaptik.data.sampling;

/**
 * Deterministic sample permutations using the frozen SplitMix64/Fisher-Yates v1 algorithm.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="shuffleAndMemory"}
 */
public final class Shuffles {
    private static final long GOLDEN_GAMMA = 0x9e3779b97f4a7c15L;
    private static final int MAX_ARRAY_LENGTH = Integer.MAX_VALUE - 8;

    private Shuffles() {}

    /**
     * Produces a caller-owned frozen-v1 sample permutation.
     * The same intentional wrapping seed arithmetic defines fixed-batch file source v1 order.
     * Count must fit the ordinary JVM array ceiling and callers must provide enough heap.
     * For example, compare {@code Arrays.equals(Shuffles.permutation(8, 42, 0),
     * Shuffles.permutation(8, 42, 0))}; equality does not depend on scheduling.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="shuffleAndMemory"}
     * @param count nonnegative sample count fitting the JVM array ceiling
     * @param seed unrestricted signed-long seed, using intentional wrapping arithmetic
     * @param epoch nonnegative epoch coordinate
     * @return fresh permutation of every integer from zero inclusive to count exclusive
     * @throws IllegalArgumentException if count exceeds array bounds or epoch is negative
     */
    public static int[] permutation(int count, long seed, long epoch) {
        if (count < 0 || count > MAX_ARRAY_LENGTH) {
            throw new IllegalArgumentException("Sample count exceeds permutation array bounds");
        }
        if (epoch < 0) throw new IllegalArgumentException("Epoch must be nonnegative");
        int[] result = new int[count];
        for (int index = 0; index < count; index++) result[index] = index;
        long state = seed + GOLDEN_GAMMA * epoch;
        for (int index = count - 1; index > 0; index--) {
            int bound = index + 1;
            long bits, value;
            do {
                long mixed = (state += GOLDEN_GAMMA);
                mixed = (mixed ^ (mixed >>> 30)) * 0xbf58476d1ce4e5b9L;
                mixed = (mixed ^ (mixed >>> 27)) * 0x94d049bb133111ebL;
                bits = (mixed ^ (mixed >>> 31)) >>> 1;
                value = bits % bound;
            } while (bits - value + (bound - 1L) < 0);
            int selected = (int) value;
            int swap = result[index];
            result[index] = result[selected];
            result[selected] = swap;
        }
        return result;
    }
}
