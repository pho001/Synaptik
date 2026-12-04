package io.github.pho001.synaptik.data;

import java.io.IOException;
import java.io.InputStream;

/**
 * Decodes fully materialized CPU/JDK data from a borrowed stream. Do not retain the stream or
 * resources backed by it. The dataset owns closure and verifies all bytes, including unread
 * trailers, before returning a result. Implementations must be deterministic and thread-compatible;
 * decoder IDs supplied to {@link Datasets#files} must cover code and configuration.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textReadOverloads"}
 * @param <T> detached CPU result type; no stream-backed lazy results are permitted
 */
@FunctionalInterface
public interface FileDecoder<T> {
    /**
     * Decodes a sample before its borrowed stream is closed by the dataset.
     * For example, {@code input -> TextReaders.read(input)} performs bounded UTF-8 decoding.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textReadOverloads"}
     * @param input verified forward-only stream; unread trailers are drained and verified afterward
     * @return fully materialized sample
     * @throws IOException if decoding cannot produce a valid sample
     */
    T decode(InputStream input) throws IOException;
}
