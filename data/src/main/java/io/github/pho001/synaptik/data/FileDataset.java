package io.github.pho001.synaptik.data;

import io.github.pho001.synaptik.data.internal.DatasetIdentities;
import io.github.pho001.synaptik.data.internal.FileSamples;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Lazy files addressed by ordered byte lengths, SHA-256 digests, and decoder configuration.
 * Paths are deliberately excluded from identity. Construction streams each file once without
 * decoding; each get decodes the actual verified stream once, without caching samples.
 * Identity establishes resume compatibility, not authentication or callback purity.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tinyReaders"}
 * @param <T> materialized CPU decoder result
 */
public final class FileDataset<T> implements Dataset<T> {
    private final FileSamples samples;
    private final FileDecoder<T> decoder;
    private final Optional<String> identity;

    FileDataset(List<Path> paths, String decoderId, FileDecoder<T> decoder) throws IOException {
        var ordered = List.copyOf(paths);
        DatasetIdentities.requireId(decoderId, "decoderId");
        this.decoder = Objects.requireNonNull(decoder, "decoder");
        samples = FileSamples.capture(ordered);
        identity = samples.identity(decoderId);
    }

    /** {@return number of addressable samples in this immutable index domain} */
    @Override public int size() { return samples.size(); }

    @Override public Optional<String> identity() { return identity; }

    @Override public T get(int index) throws IOException { return samples.decode(index, decoder); }
}
