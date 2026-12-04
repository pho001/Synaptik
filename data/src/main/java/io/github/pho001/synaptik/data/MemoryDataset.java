package io.github.pho001.synaptik.data;

import java.util.List;

/**
 * An immutable outer-list snapshot, created with {@link Datasets#memory(List)}.
 * Samples are retained by reference, not deep-copied; mutable sample objects remain mutable.
 * <p>For example, {@code Datasets.memory(List.of(2, 3)).get(0)} returns {@code 2}.
 * Unlike addressed file/indexed providers, this dataset does not declare an identity.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="shuffleAndMemory"}
 * @param <T> retained sample element type
 */
public final class MemoryDataset<T> implements Dataset<T> {
    private final List<T> values;

    MemoryDataset(List<? extends T> values) {
        this.values = List.copyOf(values);
    }

    /** {@return number of addressable samples in this immutable index domain} */
    @Override public int size() { return values.size(); }

    @Override public T get(int index) { return values.get(index); }
}
