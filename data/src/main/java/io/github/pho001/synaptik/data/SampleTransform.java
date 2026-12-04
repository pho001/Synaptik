package io.github.pho001.synaptik.data;

import java.io.IOException;

/**
 * CPU/JDK-only sample transformation. Resumable callers must provide deterministic,
 * thread-compatible code/configuration and an ID that identifies both; captured mutable RNG
 * or other external state is not serialized. Results must not retain borrowed resources.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="deterministicTransforms"}
 * @param <T> parent sample type
 * @param <R> transformed materialized CPU sample type
 */
@FunctionalInterface
public interface SampleTransform<T, R> {
    /**
     * Applies one preprocessing stage; for example {@code (sample, c) -> sample.toUpperCase(Locale.ROOT)}.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="deterministicTransforms"}
     * @param sample result of the parent dataset at this stage
     * @param context stage-local coordinates; use separate {@link SampleContext#random(long)} streams
     * @return transformed CPU sample, not a borrowed stream or native allocation
     * @throws IOException if preprocessing fails
     */
    R apply(T sample, SampleContext context) throws IOException;
}
