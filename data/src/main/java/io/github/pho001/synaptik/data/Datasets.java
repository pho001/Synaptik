package io.github.pho001.synaptik.data;

import io.github.pho001.synaptik.data.image.ImageData;
import io.github.pho001.synaptik.data.image.ImageReadLimits;
import io.github.pho001.synaptik.data.image.ImageReaders;
import io.github.pho001.synaptik.data.internal.DatasetIdentities;
import io.github.pho001.synaptik.data.text.TextReadLimits;
import io.github.pho001.synaptik.data.text.TextReaders;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

/**
 * Factories for generic sample datasets, independent of execution and tensor representations.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="shuffleAndMemory"}
 */
public final class Datasets {
    private Datasets() {}

    /**
     * Snapshots the outer list, rejecting null samples without copying sample objects.
     * For example, {@code Datasets.memory(List.of("red", "blue")).get(1)} returns {@code "blue"}.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="shuffleAndMemory"}
     * @param <T> CPU sample type
     * @param values ordered, nonnull samples; mutable elements remain shared
     * @return immutable outer-list dataset without a declared content identity
     */
    public static <T> MemoryDataset<T> memory(List<? extends T> values) {
        return new MemoryDataset<>(values);
    }

    /**
     * Creates a lazy immutable-index provider. Identity and deterministic/thread-compatible
     * callbacks are caller obligations; no callback state is serialized.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="deterministicTransforms"}
     * @param <T> materialized CPU sample type
     * @param size nonnegative immutable index-domain size
     * @param identity nonblank, well-formed Unicode declaration covering data, callback code and configuration
     * @param reader callback owning resources opened for each requested index
     * @return lazy provider with an identity derived from size and the supplied declaration
     */
    public static <T> Dataset<T> indexed(int size, String identity, SampleReader<T> reader) {
        if (size < 0) throw new IllegalArgumentException("negative dataset size");
        DatasetIdentities.requireId(identity, "identity");
        Objects.requireNonNull(reader, "reader");
        String addressed = DatasetIdentities.hash("synaptik.indexed.v1", output -> {
            output.writeInt(size);
            DatasetIdentities.text(output, identity);
        });
        return new Indexed<>(size, Optional.of(addressed), reader);
    }

    /**
     * Hashes an ordered content manifest without decoding or retaining file payloads.
     * Each read verifies the entire stream, including skipped and unread bytes, before returning a sample.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="textReadOverloads"}
     * @param <T> fully materialized decoder result type
     * @param paths ordered files; order and contents affect identity, path spelling does not
     * @param decoderId nonblank, well-formed Unicode decoder-code/configuration identity, including limits
     * @param decoder callback borrowing each input stream for decoding; must not retain resources
     * @return lazy provider that verifies the decoded stream against its construction manifest
     * @throws IOException if any manifest file cannot be read
     */
    public static <T> Dataset<T> files(List<Path> paths, String decoderId, FileDecoder<T> decoder)
            throws IOException {
        return new FileDataset<>(paths, decoderId, decoder);
    }

    /**
     * Creates lazy strict UTF-8 decoding using default byte/character limits.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tinyReaders"}
     * @param paths ordered text files, hashed immediately but decoded only on access
     * @return content-addressed, untrimmed string samples
     * @throws IOException if manifest construction cannot read a file
     * @see io.github.pho001.synaptik.data.text.TextReaders
     */
    public static Dataset<String> texts(List<Path> paths) throws IOException {
        var limits = TextReadLimits.defaults();
        String id = "synaptik.text.utf8.strict.v1:bytes=" + limits.maxBytes() + ":chars=" + limits.maxChars();
        return files(paths, id, input -> TextReaders.read(input));
    }

    /**
     * Creates lazy frame-zero ImageIO decoding using default byte/pixel limits.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="tinyReaders"}
     * @param paths ordered encoded images, hashed now and decoded on demand
     * @return content-addressed ARGB8/sRGB samples without resize or normalization
     * @throws IOException if manifest construction cannot read a file
     * @see io.github.pho001.synaptik.data.image.ImageReaders
     */
    public static Dataset<ImageData> images(List<Path> paths) throws IOException {
        var limits = ImageReadLimits.defaults();
        String id = "synaptik.image.imageio.frame0.argb.v1:bytes=" + limits.maxBytes()
                + ":pixels=" + limits.maxPixels();
        return files(paths, id, input -> ImageReaders.read(input));
    }

    static <T, R> Dataset<R> map(Dataset<T> parent, String id,
                                SampleTransform<? super T, ? extends R> transform) {
        DatasetIdentities.requireId(id, "transformId");
        Objects.requireNonNull(transform, "transform");
        Optional<String> identity = parent.identity().map(value ->
                DatasetIdentities.hash("synaptik.map.v1", output -> {
                    DatasetIdentities.text(output, DatasetIdentities.requireId(value, "parent identity"));
                    DatasetIdentities.text(output, id);
                }));
        return new Mapped<>(parent, transform, identity);
    }

    static <T> Dataset<T> select(Dataset<T> parent, int[] indices) {
        int[] owned = Objects.requireNonNull(indices, "indices").clone();
        for (int index : owned) Objects.checkIndex(index, parent.size());
        Optional<String> identity = parent.identity().map(value ->
                DatasetIdentities.hash("synaptik.select.v1", output -> {
                    DatasetIdentities.text(output, DatasetIdentities.requireId(value, "parent identity"));
                    output.writeInt(owned.length);
                    for (int index : owned) output.writeInt(index);
                }));
        return new Selected<>(parent, owned, identity);
    }

    private record Indexed<T>(int size, Optional<String> identity, SampleReader<T> reader) implements Dataset<T> {

        @Override public T get(int index) throws IOException {
            return get(index, new SampleContext(0, 0, Objects.checkIndex(index, size)));
        }

        @Override public T get(int index, SampleContext context) throws IOException {
            Objects.checkIndex(index, size);
            return reader.read(index, Objects.requireNonNull(context, "context"));
        }
    }

    private record Mapped<T, R>(Dataset<T> parent, SampleTransform<? super T, ? extends R> transform,
                                 Optional<String> identity) implements Dataset<R> {
        @Override public int size() { return parent.size(); }

        @Override public R get(int index) throws IOException {
            return get(index, new SampleContext(0, 0, Objects.checkIndex(index, size())));
        }

        @Override public R get(int index, SampleContext context) throws IOException {
            Objects.checkIndex(index, size());
            Objects.requireNonNull(context, "context");
            return transform.apply(parent.get(index, context), context);
        }
    }

    private record Selected<T>(Dataset<T> parent, int[] indices, Optional<String> identity)
            implements Dataset<T> {
        @Override public int size() { return indices.length; }

        @Override public T get(int index) throws IOException {
            return get(index, new SampleContext(0, 0, Objects.checkIndex(index, size())));
        }

        @Override public T get(int index, SampleContext context) throws IOException {
            Objects.checkIndex(index, size());
            Objects.requireNonNull(context, "context");
            int parentIndex = indices[index];
            return parent.get(parentIndex, new SampleContext(context.seed(), context.epoch(), parentIndex));
        }
    }
}
