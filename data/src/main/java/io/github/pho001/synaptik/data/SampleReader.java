package io.github.pho001.synaptik.data;

import java.io.IOException;

/**
 * Lazy immutable-index provider. The caller owns determinism, thread compatibility, resource
 * closure, and an identity covering all data/code/configuration; arbitrary callback state is
 * neither inspected nor checkpointed. Return fully materialized CPU/JDK data.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="deterministicTransforms"}
 * @param <T> detached sample type, for example {@code String} or a primitive array
 */
@FunctionalInterface
public interface SampleReader<T> {
    /**
     * Loads an immutable-indexed sample. For example, {@code (i, c) -> i * 2} needs no I/O.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="deterministicTransforms"}
     * @param index zero-based provider position validated by the enclosing dataset
     * @param context immutable run seed, epoch and sample coordinates for deterministic augmentation
     * @return fully materialized CPU sample, with any opened resources already released
     * @throws IOException if the sample cannot be loaded
     */
    T read(int index, SampleContext context) throws IOException;
}
