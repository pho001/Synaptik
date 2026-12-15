package io.github.pho001.synaptik.data;

import java.io.IOException;
import java.util.Optional;

/**
 * An indexed collection of samples, including an empty collection.
 * Implementations own and close any resources needed by an individual {@link #get(int)} call;
 * a dataset itself has no retained-resource lifecycle.
 * <p>For a deterministic indexed provider and lazy selection:
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="deterministicTransforms"}
 * @param <T> fully materialized CPU sample type, independent of tensors and native lifetimes
 */
public interface Dataset<T> {
    /** {@return number of addressable samples; zero is valid} */
    int size();

    /**
     * Reads one sample using provider-default augmentation coordinates.
     * @param index zero-based position, strictly less than {@link #size()}
     * @return materialized sample; mutable samples are not implicitly copied
     * @throws IOException if sample loading or decoding fails
     * @throws IndexOutOfBoundsException if the position is outside the dataset
     */
    T get(int index) throws IOException;

    /**
     * Declares content/configuration compatibility for resumable lazy sources.
     * @return a stable, nonblank, well-formed Unicode provider identity, or empty when none can be promised
     */
    default Optional<String> identity() {
        return Optional.empty();
    }

    /**
     * Reads with explicit deterministic coordinates; the default implementation ignores context.
     * @param index zero-based dataset position
     * @param context seed, epoch and stage-local sample coordinates supplied by the source
     * @return materialized sample after context-aware preprocessing, if supported
     * @throws IOException if loading or decoding fails
     */
    default T get(int index, SampleContext context) throws IOException {
        return get(index);
    }

    /**
     * Lazily transforms each requested sample. Change the ID whenever transform code or configuration
     * changes; it is a compatibility declaration, not proof of callback purity.
     * @param <R> transformed CPU sample type
     * @param transformId nonblank, well-formed Unicode identity covering transform code and configuration
     * @param transform deterministic, thread-compatible callback evaluated on each access
     * @return lazy same-sized view; identity is available only if the parent supplies one
     */
    default <R> Dataset<R> map(String transformId, SampleTransform<? super T, ? extends R> transform) {
        return Datasets.map(this, transformId, transform);
    }

    /**
     * A lazy, ordered view; indices are copied and may contain duplicates. Inner stages receive
     * a new context with the parent index and unchanged seed/epoch; maps outside this selection
     * retain the selected-view index. Context-free get uses seed/epoch zero.
     * @param indices ordered parent positions; copied, validated and allowed to repeat
     * @return lazy view whose size is the number of supplied positions
     */
    default Dataset<T> select(int[] indices) {
        return Datasets.select(this, indices);
    }
}
