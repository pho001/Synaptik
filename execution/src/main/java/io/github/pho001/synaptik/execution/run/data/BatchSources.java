package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.Dataset;
import io.github.pho001.synaptik.data.sampling.BatchSampler;
import io.github.pho001.synaptik.data.sampling.LastBatch;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.security.DigestOutputStream;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.List;
import java.util.Objects;

/**
 * Cold adapters from individual typed samples to declared batch signatures and global bucket epochs.
 *
 * <p>Eager sources capture immutable sample slots without retaining the dataset. Lazy sources require stable identity and deterministic indexed CPU-worker-safe callbacks and borrow the dataset. Bucket sources instead take ownership of pristine children, interleave one global epoch and preserve within-child order. Last-batch behavior is explicit, never implicit padding.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class BatchSources {
    private BatchSources() {}

    /**
     * Composes owned children into one global epoch without changing within-child order.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @param children nonempty distinct pristine child sources transferred to the composite, preserving each child's within-source order
     * @return a builder transferring pristine children into one global deterministic source schedule
     */
    public static BucketBuilder bucketed(List<? extends io.github.pho001.synaptik.execution.run.BatchSource> children) {
        return new BucketBuilder(children);
    }

    /**
     * Configures one owned global schedule over pristine children; scheduling does not reorder a child's batches.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    public static final class BucketBuilder {
        private final List<? extends io.github.pho001.synaptik.execution.run.BatchSource> children;
        private boolean shuffle;
        private long seed;

        private BucketBuilder(List<? extends io.github.pho001.synaptik.execution.run.BatchSource> children) {
            this.children = List.copyOf(children);
        }

        /**
         * Selects deterministic seeded permutation while preserving each bucket child's internal order.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param seed explicit deterministic source/sampler seed, independent of native graph RNG state
         * @return this builder with deterministic shuffling enabled and the supplied seed recorded
         */
        public BucketBuilder shuffle(long seed) { this.shuffle = true; this.seed = seed; return this; }
        /**
         * Selects original sample/child order instead of shuffled membership scheduling.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @return this builder with shuffling disabled
         */
        public BucketBuilder ordered() { this.shuffle = false; return this; }
        /**
         * Changes the reproducibility seed without implicitly enabling shuffling.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param seed explicit deterministic source/sampler seed, independent of native graph RNG state
         * @return this builder with the new reproducibility seed and unchanged shuffle enablement
         */
        public BucketBuilder seed(long seed) { this.seed = seed; return this; }
        /**
         * Validates required batching declarations and publishes the configured source, with ownership as documented by the builder.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @return an owned global bucket source, taking ownership of its pristine children
         */
        public BucketBatchSource build() { return new BucketBatchSource(children, shuffle, seed); }
    }

    /**
     * Each sample lists transient inputs in model order, with a target last for simple training.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @param dataset borrowed indexed sample provider; each row lists transient inputs in model order and the simple target last
     * @return a cold eager-capture builder borrowing the indexed sample dataset
     */
    public static Builder from(Dataset<? extends List<HostValue>> dataset) {
        return new Builder(Objects.requireNonNull(dataset, "dataset"));
    }

    /**
     * Builds an addressed, lazy sample source. Descriptors are declared without decoding a row;
     * dataset callbacks must be deterministic, immutable-indexed and safe on a CPU worker.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     * @param dataset borrowed indexed sample provider; each row lists transient inputs in model order and the simple target last
     * @return a cold addressed-source builder borrowing the indexed dataset
     */
    public static LazyBuilder lazy(Dataset<? extends List<HostValue>> dataset) {
        return new LazyBuilder(Objects.requireNonNull(dataset, "dataset"));
    }

    /**
     * Eagerly captures immutable sample slots with an explicit full-batch size and tail policy.
     * The dataset is borrowed only during build and is never closed by the resulting source.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    public static final class Builder {
        private final Dataset<? extends List<HostValue>> dataset;
        private int batchSize;
        private LastBatch lastBatch;
        private long seed;
        private boolean shuffled;

        private Builder(Dataset<? extends List<HostValue>> dataset) { this.dataset = dataset; }

        /**
         * Configures or exposes the positive number of individual samples collated into each full batch.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param batchSize positive number of individual samples collated into a full batch
         * @return this builder with the positive full-batch sample count recorded
         */
        public Builder batchSize(int batchSize) {
            if (batchSize <= 0) throw new IllegalArgumentException("batchSize must be positive");
            this.batchSize = batchSize;
            return this;
        }

        /**
         * Sets the explicit incomplete-tail policy; no implicit padding or partial-batch contract is introduced.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param lastBatch explicit policy for incomplete tails: require divisibility or drop them; no implicit padding is introduced
         * @return this builder with the explicit incomplete-tail policy recorded
         */
        public Builder lastBatch(LastBatch lastBatch) {
            this.lastBatch = Objects.requireNonNull(lastBatch, "lastBatch");
            return this;
        }

        /**
         * Selects deterministic seeded permutation while preserving each bucket child's internal order.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param seed explicit deterministic source/sampler seed, independent of native graph RNG state
         * @return this builder with deterministic shuffling enabled and the supplied seed recorded
         */
        public Builder shuffle(long seed) { this.seed = seed; shuffled = true; return this; }
        /**
         * Selects original sample/child order instead of shuffled membership scheduling.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @return this builder with shuffling disabled
         */
        public Builder ordered() { shuffled = false; return this; }

        /**
         * Captures all samples as immutable slot lists, retaining their already immutable values.
         * Both batchSize and lastBatch are required. Dataset access/IO ends before publication;
         * the source neither retains nor closes the caller's dataset.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @return a source with required sample declarations, batching and deterministic sampler metadata admitted
         * @throws java.io.IOException if the documented bounded input/output operation fails
         */
        public MemoryBatchSource build() throws IOException {
            if (batchSize == 0 || lastBatch == null) {
                throw new IllegalStateException("A batch source requires batchSize and lastBatch");
            }
            int count = dataset.size();
            var sampler = new BatchSampler(count, batchSize, lastBatch, seed, shuffled);
            var rows = new ArrayList<List<HostValue>>(count);
            List<TensorDescriptor> sampleDescriptors = null;
            List<TensorDescriptor> batchDescriptors = null;
            for (int index = 0; index < count; index++) {
                List<HostValue> row = List.copyOf(dataset.get(index));
                if (sampleDescriptors == null) {
                    sampleDescriptors = row.stream().map(HostValue::descriptor).toList();
                    batchDescriptors = batchDescriptors(sampleDescriptors, batchSize);
                } else {
                    if (row.size() != sampleDescriptors.size()) throw new IllegalArgumentException("Sample input count differs at " + index);
                    for (int slot = 0; slot < row.size(); slot++) {
                        if (!sampleDescriptors.get(slot).equals(row.get(slot).descriptor())) {
                            throw new IllegalArgumentException("Sample descriptor differs at row " + index + ", input " + slot);
                        }
                    }
                }
                rows.add(row);
            }
            List<List<HostValue>> samples = List.copyOf(rows);
            String identity = identity(samples, sampleDescriptors, batchSize, lastBatch);
            return new MemoryBatchSource(samples, batchDescriptors, identity, sampler);
        }
    }

    /**
     * Declares fixed sample geometry and bounded CPU prefetch without decoding during construction.
     * Indexed callbacks and their dataset remain borrowed for the source lifetime.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
     */
    public static final class LazyBuilder {
        private final Dataset<? extends List<HostValue>> dataset;
        private List<TensorDescriptor> sampleDescriptors;
        private int batchSize;
        private LastBatch lastBatch;
        private long seed;
        private boolean shuffled;
        private int ahead;

        private LazyBuilder(Dataset<? extends List<HostValue>> dataset) { this.dataset = dataset; }

        /**
         * Declares concrete sample-slot dtypes/shapes without decoding a row, enabling metadata-only lazy construction.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param descriptors ordered unbatched sample-slot logical dtypes and concrete shapes, declared without decoding a row
         * @return this builder with fixed concrete sample declarations recorded
         */
        public LazyBuilder sampleDescriptors(List<TensorDescriptor> descriptors) {
            var copy = List.copyOf(descriptors);
            if (copy.isEmpty()) throw new IllegalArgumentException("Sample descriptors must be nonempty");
            for (var descriptor : copy) {
                if (!descriptor.shape().isFullyStatic()) {
                    throw new IllegalArgumentException("Sample descriptors must have concrete fixed shapes");
                }
            }
            sampleDescriptors = copy;
            return this;
        }

        /**
         * Configures or exposes the positive number of individual samples collated into each full batch.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param batchSize positive number of individual samples collated into a full batch
         * @return this builder with the positive full-batch sample count recorded
         */
        public LazyBuilder batchSize(int batchSize) {
            if (batchSize <= 0) throw new IllegalArgumentException("batchSize must be positive");
            this.batchSize = batchSize;
            return this;
        }

        /**
         * Sets the explicit incomplete-tail policy; no implicit padding or partial-batch contract is introduced.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param lastBatch explicit policy for incomplete tails: require divisibility or drop them; no implicit padding is introduced
         * @return this builder with the explicit incomplete-tail policy recorded
         */
        public LazyBuilder lastBatch(LastBatch lastBatch) {
            this.lastBatch = Objects.requireNonNull(lastBatch, "lastBatch");
            return this;
        }

        /**
         * Selects deterministic seeded permutation while preserving each bucket child's internal order.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param seed explicit deterministic source/sampler seed, independent of native graph RNG state
         * @return this builder with deterministic shuffling enabled and the supplied seed recorded
         */
        public LazyBuilder shuffle(long seed) { this.seed = seed; shuffled = true; return this; }
        /**
         * Selects original sample/child order instead of shuffled membership scheduling.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @return this builder with shuffling disabled
         */
        public LazyBuilder ordered() { shuffled = false; return this; }
        /**
         * Changes the reproducibility seed without implicitly enabling shuffling.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param seed explicit deterministic source/sampler seed, independent of native graph RNG state
         * @return this builder with the new reproducibility seed and unchanged shuffle enablement
         */
        public LazyBuilder seed(long seed) { this.seed = seed; return this; }

        /**
         * Number of future batches, in addition to the current batch; zero uses the owner thread.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @param ahead nonnegative number of future CPU-prepared batches beyond the current batch; zero uses the numerical owner thread
         * @return this builder with the bounded-ahead CPU preparation policy recorded
         */
        public LazyBuilder prefetch(int ahead) {
            if (ahead < 0) throw new IllegalArgumentException("prefetch must be nonnegative");
            this.ahead = ahead;
            return this;
        }

        /**
         * Captures metadata only, without reading a sample, starting a worker or owning the dataset.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="sourceAdapters"}
         * @return a source with required sample declarations, batching and deterministic sampler metadata admitted
         * @throws java.io.IOException if the documented bounded input/output operation fails
         */
        public LazyBatchSource build() throws IOException {
            if (batchSize == 0 || lastBatch == null || sampleDescriptors == null) {
                throw new IllegalStateException("A lazy source requires sampleDescriptors, batchSize and lastBatch");
            }
            String datasetIdentity = dataset.identity()
                    .orElseThrow(() -> new IllegalArgumentException("Lazy datasets require a stable identity"));
            if (datasetIdentity.isBlank()) throw new IllegalArgumentException("Dataset identity must be nonblank");
            if (!StandardCharsets.UTF_8.newEncoder().canEncode(datasetIdentity))
                throw new IllegalArgumentException("Dataset identity contains an unpaired surrogate");
            int count = dataset.size();
            var sampler = new BatchSampler(count, batchSize, lastBatch, seed, shuffled);
            var descriptors = batchDescriptors(sampleDescriptors, batchSize);
            String identity = lazyIdentity(datasetIdentity, count, sampleDescriptors, batchSize, lastBatch);
            return new LazyBatchSource(dataset, sampleDescriptors, descriptors, identity, sampler, ahead);
        }
    }

    private static String lazyIdentity(String dataset, int count, List<TensorDescriptor> descriptors,
                                       int batchSize, LastBatch lastBatch) throws IOException {
        var digest = BatchFiles.sha256();
        var output = new DataOutputStream(new DigestOutputStream(OutputStream.nullOutputStream(), digest));
        output.writeUTF("synaptik.lazy-samples.v1");
        byte[] encoded = dataset.getBytes(StandardCharsets.UTF_8);
        output.writeInt(encoded.length);
        output.write(encoded);
        output.writeInt(count);
        output.writeInt(batchSize);
        output.writeInt(switch (lastBatch) { case REQUIRE_FULL -> 1; case DROP -> 2; });
        output.writeInt(descriptors.size());
        for (var descriptor : descriptors) {
            output.writeUTF(elementTypeName(descriptor));
            output.writeInt(descriptor.shape().rank());
            for (long dimension : descriptor.shape().toLongArray()) output.writeLong(dimension);
        }
        output.flush();
        return HexFormat.of().formatHex(digest.digest());
    }

    private static String elementTypeName(TensorDescriptor descriptor) {
        if (descriptor.encodedDataType().isPresent()) return descriptor.encodedDataType().orElseThrow().name();
        if (descriptor.narrowInteger().isPresent()) return descriptor.narrowInteger().orElseThrow().name();
        return descriptor.dataType().name();
    }

    /**
     * Declares the concrete geometry used to collate sample slots into full batches.
     * Each descriptor gains a leading batch dimension; slot order and element types are preserved.
     * @param samples unbatched descriptors in slot order
     * @param batchSize positive full-batch sample count
     * @return immutable full-batch descriptors in the same slot order
     * @throws IllegalArgumentException if the batch size is not positive or a collated value exceeds the Java byte-array ceiling
     */
    public static List<TensorDescriptor> batchDescriptors(List<TensorDescriptor> samples, int batchSize) {
        if (batchSize <= 0) throw new IllegalArgumentException("batchSize must be positive");
        var descriptors = new ArrayList<TensorDescriptor>(samples.size());
        var batchDimension = new StaticDimension(batchSize);
        for (var sample : samples) {
            var dimensions = new Dimension[sample.shape().rank() + 1];
            dimensions[0] = batchDimension;
            for (int axis = 0; axis < sample.shape().rank(); axis++) dimensions[axis + 1] = sample.shape().dimension(axis);
            var descriptor = sample.withShape(Shape.ofDimensions(dimensions));
            long bytes = Math.multiplyExact(descriptor.shape().elementCount(), descriptor.dataType().bitWidth() / Byte.SIZE);
            if (bytes > Integer.MAX_VALUE - 8) throw new IllegalArgumentException("Collated value exceeds the Java byte-array ceiling");
            descriptors.add(descriptor);
        }
        return List.copyOf(descriptors);
    }

    private static String identity(List<List<HostValue>> rows, List<TensorDescriptor> descriptors,
                                   int batchSize, LastBatch lastBatch) throws IOException {
        var digest = BatchFiles.sha256();
        var output = new DataOutputStream(new DigestOutputStream(OutputStream.nullOutputStream(), digest));
        output.writeUTF("synaptik.memory-samples.v1");
        output.writeInt(rows.size());
        output.writeInt(batchSize);
        output.writeInt(switch (lastBatch) { case REQUIRE_FULL -> 1; case DROP -> 2; });
        output.writeInt(descriptors.size());
        for (var descriptor : descriptors) {
            output.writeUTF(elementTypeName(descriptor));
            output.writeInt(descriptor.shape().rank());
            for (long dimension : descriptor.shape().toLongArray()) output.writeLong(dimension);
        }
        byte[] chunk = new byte[64 * 1024];
        MemorySegment target = MemorySegment.ofArray(chunk);
        for (var row : rows) {
            for (var value : row) {
                MemorySegment source = value.data();
                int width = value.descriptor().dataType().bitWidth() / Byte.SIZE;
                for (long offset = 0; offset < source.byteSize();) {
                    int size = (int) Math.min(chunk.length, source.byteSize() - offset);
                    MemorySegment.copy(source, offset, target, 0, size);
                    BatchFiles.canonicalize(chunk, size, width);
                    output.write(chunk, 0, size);
                    offset += size;
                }
            }
        }
        output.flush();
        return HexFormat.of().formatHex(digest.digest());
    }
}
