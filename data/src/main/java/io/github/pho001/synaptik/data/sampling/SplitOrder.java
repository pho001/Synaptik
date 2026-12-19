package io.github.pho001.synaptik.data.sampling;

import java.util.BitSet;
import java.util.Random;

/**
 * Selects validation samples by index without reordering either partition.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
 */
public enum SplitOrder {
    /** Select a reproducible subset without replacement. */
    RANDOM,
    /** Select the last requested samples. */
    ORDERED;

    /**
     * Chooses sample membership independently of shuffling within each epoch.
     * @param total number of samples in the original order
     * @param count number of indices to select, from zero through total
     * @param seed random membership seed, ignored for ordered selection
     * @return a fresh set of selected indices
     * @throws IllegalArgumentException if the count or total is invalid
     */
    public BitSet select(int total, int count, long seed) {
        if (count < 0 || count > total) throw new IllegalArgumentException("Invalid split count " + count + " of " + total);
        if (count == 0) return new BitSet();
        var selected = new BitSet(total);
        if (this == ORDERED) {
            selected.set(total - count, total);
            return selected;
        }
        var random = new Random(seed);
        for (int i = 0; i < total && count > 0; i++) {
            if (random.nextInt(total - i) < count) {
                selected.set(i);
                count--;
            }
        }
        return selected;
    }
}
