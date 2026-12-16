package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.data.sampling.BatchSampler;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.io.DataOutputStream;
import java.io.IOException;
import java.io.OutputStream;
import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.security.DigestOutputStream;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Properties;
import java.util.Random;
import java.util.TreeMap;
import java.util.concurrent.CancellationException;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Physical, sample-level partitions. Only a complete pair is published; originals are borrowed.
 *
 * <p>Planning selects the actual member indices and checks that every nonempty partition and bucket
 * retains its selected samples in complete batches. Creation uses that selection, checks the staged
 * contents against the review, and rechecks the source before publishing the complete pair.
 * Random membership uses an explicit seed; ordered membership selects the trailing validation samples.
 * Original files are borrowed and unchanged.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class DataSplits {
    private DataSplits() {}
    /**
     * Sample-membership selection, independent of subsequent per-epoch source shuffling.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     */
    public enum Order {
        /**
         * Select the reviewed validation count with the request's seeded random membership.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
         */
        RANDOM,
        /**
         * Select trailing samples as validation while preserving original within-partition order.
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
         */
        ORDERED
    }
    /**
     * Immutable sample-level physical split request; source/destination paths are normalized, not opened by construction.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @param source existing pipeline-properties or fixed-batch input file to partition at individual-sample boundaries
     * @param pipeline whether the source is a properties pipeline (true) rather than a fixed-batch file (false)
     * @param destination new split directory; its parent must exist and the destination must remain unused until publication
     * @param validationFraction finite desired validation membership fraction strictly between zero and one; planning exposes actual rounded counts
     * @param seed explicit reproducibility seed for sample-level split membership; it does not change the original source
     * @param order RANDOM seeded sample membership or ORDERED trailing validation membership
     * @param sampleAxes one explicit example-axis index per fixed-batch input, or empty to require unambiguous inference
     */
    public record Request(Path source, boolean pipeline, Path destination, double validationFraction,
                          long seed, Order order, List<Integer> sampleAxes) {
        /**
         * Validates and snapshots the immutable Request components described by this record.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
         * @param source existing pipeline-properties or fixed-batch input file to partition at individual-sample boundaries
         * @param pipeline whether the source is a properties pipeline (true) rather than a fixed-batch file (false)
         * @param destination new split directory; its parent must exist and the destination must remain unused until publication
         * @param validationFraction finite desired validation membership fraction strictly between zero and one; planning exposes actual rounded counts
         * @param seed explicit reproducibility seed; host factories use a fresh java.util.Random and do not share graph RNG state
         * @param order RANDOM seeded sample membership or ORDERED trailing validation membership
         * @param sampleAxes one explicit example-axis index per fixed-batch input, or empty to require unambiguous inference
         */
        public Request { source = source.toAbsolutePath().normalize(); destination = destination.toAbsolutePath().normalize(); sampleAxes = List.copyOf(sampleAxes); }
    }
    /**
     * Reviewed source identity/geometry and actual rounded membership counts checked again before split publication.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * Create plans with {@link DataSplits#plan(Request)}, which captures actual membership once.
     */
    public static final class Plan {
        private final Request request;
        private final int samples;
        private final int batchSize;
        private final int validationSamples;
        private final List<Integer> sampleAxes;
        private final List<TensorDescriptor> descriptors;
        private final String identity;
        private final long sourceBytes;
        private final BitSet validation;
        private final ReviewedPipeline pipeline;

        private Plan(Request request, int samples, int batchSize, int validationSamples, List<Integer> sampleAxes,
                     List<TensorDescriptor> descriptors, String identity, long sourceBytes, BitSet validation,
                     ReviewedPipeline pipeline) {
            this.request = request;
            this.samples = samples;
            this.batchSize = batchSize;
            this.validationSamples = validationSamples;
            this.sampleAxes = List.copyOf(sampleAxes);
            this.descriptors = List.copyOf(descriptors);
            this.identity = identity;
            this.sourceBytes = sourceBytes;
            this.validation = validation;
            this.pipeline = pipeline;
        }

        /** {@return the immutable reviewed request} */
        public Request request() { return request; }
        /** {@return total number of selected samples across both partitions} */
        public int samples() { return samples; }
        /** {@return number of samples in a full batch} */
        public int batchSize() { return batchSize; }
        /** {@return number of selected validation members, after any fixed-batch rounding} */
        public int validationSamples() { return validationSamples; }
        /** {@return selected lane axis per fixed-batch port, or empty for a raw pipeline} */
        public List<Integer> sampleAxes() { return sampleAxes; }
        /** {@return representative batch descriptors in port order} */
        public List<TensorDescriptor> descriptors() { return descriptors; }
        /** {@return reviewed source content and configuration identity} */
        public String identity() { return identity; }
        /** {@return total bytes in the original sample files or original batch file} */
        public long sourceBytes() { return sourceBytes; }
        /** {@return reviewed normalized properties, or empty for a fixed batch file} */
        public Map<String, String> configuration() { return pipeline == null ? Map.of() : pipeline.properties(); }

        /**
         * Returns the planned individual training membership count, excluding validation members.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
         * @return the total sample count minus planned validation membership
         */
        public int trainingSamples() { return samples - validationSamples; }
        /**
         * Returns the planned training entry-point path under the new destination directory.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
         * @return the planned training entry-point path under the new destination
         */
        public Path training() { return request.destination().resolve("train").resolve(request.pipeline() ? "pipeline.properties" : "data.synbatch"); }
        /**
         * Returns the planned validation entry-point path under the new destination directory.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
         * @return the planned validation entry-point path under the new destination
         */
        public Path validation() { return request.destination().resolve("validation").resolve(request.pipeline() ? "pipeline.properties" : "data.synbatch"); }
    }
    private record ReviewedPipeline(Map<String, String> properties, List<PipelineConfig.Sample> rows,
                                    PipelineConfig.SplitInspection inspection) {}

    /**
     * Detached physical split progress with units explained by its message.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @param completed completed preparation work in the units described by the progress message
     * @param total total preparation work in the units described by the progress message
     * @param message human-readable preparation status explaining the current work item
     */
    public record Progress(long completed, long total, String message) {}
    /**
     * Detached result of the enclosing preparation operation with immutable recorded provenance.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @param training published training partition entry-point file
     * @param validation published validation partition entry-point file
     * @param pipeline whether the source is a properties pipeline (true) rather than a fixed-batch file (false)
     * @param files number of regular files in the published split pair
     * @param trainingSamples actual individual training membership count after planning
     * @param validationSamples actual individual validation membership count after planning and batch compatibility rounding
     */
    public record Result(Path training, Path validation, boolean pipeline, long files, int trainingSamples, int validationSamples) {}

    /**
     * Reviews source content/geometry and actual rounded sample-level partition counts before publishing any split output.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @param request immutable reviewed split request, including source, destination and membership policy
     * @return a reviewed immutable identity/geometry/count plan without published split outputs
     * @throws java.io.IOException if source/geometry review fails or the complete new split pair cannot be safely published
     */
    public static Plan plan(Request request) throws IOException {
        if (!Double.isFinite(request.validationFraction()) || request.validationFraction() <= 0 || request.validationFraction() >= 1)
            throw new IllegalArgumentException("Validation fraction must be between 0 and 1");
        if (Files.exists(request.destination())) throw new IOException("Destination already exists: " + request.destination());
        if (!Files.isDirectory(request.destination().getParent())) throw new IOException("Choose an existing parent directory");
        if (request.pipeline()) {
            var pipeline = PipelineConfig.load(request.source());
            int samples = pipeline.sampleRows().size();
            int valid = validationCount(request, samples, pipeline.batchSize());
            var selected = membership(samples, valid, request.seed(), request.order());
            var inspection = pipeline.inspectForSplit(() -> false);
            verifyBatchCoverage(pipeline, inspection, selected);
            var reviewed = new ReviewedPipeline(pipeline.configuration(), pipeline.sampleRows(), inspection);
            return new Plan(request, samples, pipeline.batchSize(), valid, List.of(), inspection.descriptors(),
                    pipelineIdentity(reviewed), inspection.sourceBytes(), selected, reviewed);
        }

        int samples, batchSize;
        long bytes;
        String identity;
        List<Integer> axes = new ArrayList<>();
        List<TensorDescriptor> descriptors;
        try (var source = BatchFiles.openReviewed(request.source())) {
            var signatures = source.inputSignatures();
            if (signatures.size() != 1) {
                throw new IOException("Splitting requires one fixed batch signature; split raw samples before batching instead");
            }
            batchSize = Math.toIntExact(source.peek().examples());
            if (batchSize <= 0) throw new IOException("Cannot split batches without a positive example count");
            samples = Math.toIntExact(source.examplesPerEpoch());
            if (samples != Math.multiplyExact(source.batchesPerEpoch(), batchSize)) throw new IOException("Splitting requires a fixed full batch size; use a raw pipeline for partial batches");
            descriptors = signatures.getFirst(); identity = source.snapshot().identity(); bytes = source.fileBytes();
            if (!request.sampleAxes().isEmpty() && request.sampleAxes().size() != descriptors.size()) throw new IOException("Specify one sample axis per input tensor");
            for (int slot = 0; slot < descriptors.size(); slot++) {
                long[] dims = descriptors.get(slot).shape().toLongArray();
                int axis = request.sampleAxes().isEmpty() ? -1 : request.sampleAxes().get(slot);
                if (request.sampleAxes().isEmpty()) for (int candidate = 0; candidate < dims.length; candidate++) if (dims[candidate] == batchSize) {
                    if (axis >= 0) throw new IOException("Ambiguous sample axis for input " + slot + ". Enter sample axes explicitly (e.g. 0,0 or 1,0).");
                    axis = candidate;
                }
                if (axis < 0 || axis >= dims.length || dims[axis] != batchSize) throw new IOException("Input " + slot + " has no selected axis of size " + batchSize);
                axes.add(axis);
            }
            for (TrainingBatch batch; (batch = source.peek()) != null; source.advance()) {
                if (batch.examples() != batchSize) throw new IOException("Mixed or partial batch example counts; split raw samples before batching instead");
            }
        }
        int valid = validationCount(request, samples, batchSize);
        return new Plan(request, samples, batchSize, valid, axes, descriptors, identity, bytes,
                membership(samples, valid, request.seed(), request.order()), null);
    }

    private static int validationCount(Request request, int samples, int batchSize) throws IOException {
        int valid = (int) Math.round(samples * request.validationFraction());
        // Native fixed-shape files retain their signature; expose rounding before the user commits.
        if (!request.pipeline()) valid = (int) (Math.round((double) valid / batchSize) * batchSize);
        if (valid <= 0 || valid >= samples) throw new IOException("Each data set must contain at least one complete batch / sample");
        return valid;
    }

    private static void verifyBatchCoverage(PipelineConfig pipeline, PipelineConfig.SplitInspection inspection, BitSet validation)
            throws IOException {
        var counts = new TreeMap<Integer, int[]>();
        for (int i = 0; i < pipeline.sampleRows().size(); i++) {
            counts.computeIfAbsent(inspection.width(i), ignored -> new int[2])[validation.get(i) ? 1 : 0]++;
        }
        for (var group : counts.entrySet()) {
            for (int partition = 0; partition < 2; partition++) {
                int selected = group.getValue()[partition];
                if (selected == 0) continue;
                String role = partition == 0 ? "training" : "validation";
                String scope = group.getKey() == 0 ? role : role + " bucket width " + group.getKey();
                int used;
                try {
                    used = BatchSampler.usedSamples(selected, pipeline.batchSize(), pipeline.lastBatch());
                } catch (IllegalArgumentException failure) {
                    throw new IOException(scope + " has " + selected + " selected samples for batch size "
                            + pipeline.batchSize() + " with " + pipeline.lastBatch() + ": " + failure.getMessage(), failure);
                }
                if (used != selected) {
                    throw new IOException(scope + " has " + selected + " selected samples but "
                            + pipeline.lastBatch() + " would use only " + used + " at batch size " + pipeline.batchSize());
                }
            }
        }
    }

    private static String pipelineIdentity(ReviewedPipeline pipeline) throws IOException {
        var digest = BatchFiles.sha256();
        try (var output = new DataOutputStream(new DigestOutputStream(OutputStream.nullOutputStream(), digest))) {
            writeIdentityText(output, "synaptik.split-pipeline.v1");
            var properties = new TreeMap<>(pipeline.properties());
            output.writeInt(properties.size());
            for (var property : properties.entrySet()) {
                writeIdentityText(output, property.getKey());
                writeIdentityText(output, property.getValue());
            }
            writeIdentityText(output, pipeline.inspection().vocabularyIdentity());
            writeIdentityText(output, pipeline.inspection().contentIdentity());
            output.writeInt(pipeline.rows().size());
            for (int i = 0; i < pipeline.rows().size(); i++) {
                var sample = pipeline.rows().get(i);
                writeIdentityText(output, sample.path().toString());
                writeIdentityText(output, sample.targetValues());
                output.writeInt(pipeline.inspection().width(i));
            }
        }
        return HexFormat.of().formatHex(digest.digest());
    }

    private static void writeIdentityText(DataOutputStream output, String text) throws IOException {
        byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
        output.writeInt(bytes.length);
        output.write(bytes);
    }

    /**
     * Rechecks the reviewed source plan, writes both physical partitions in staging, and publishes only the complete pair without replacing an existing destination.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
     * @param plan reviewed immutable split geometry, identity and counts; publication revalidates the source against it
     * @param cancelled cooperative cancellation predicate checked between preparation steps; native work already in progress is not forcibly interrupted
     * @param progress synchronous observer receiving detached completed/total work and copy/write status
     * @return the completely published training/validation pair with actual file and sample counts
     * @throws java.io.IOException if source/geometry review fails or the complete new split pair cannot be safely published
     */
    public static Result create(Plan plan, BooleanSupplier cancelled, Consumer<Progress> progress) throws IOException {
        Request request = plan.request();
        check(cancelled);
        if (Files.exists(request.destination())) throw new IOException("Destination already exists: " + request.destination());
        Path staging = Files.createTempDirectory(request.destination().getParent(), ".synaptik-split-");
        boolean published = false;
        try {
            Files.createDirectory(staging.resolve("train")); Files.createDirectory(staging.resolve("validation"));
            if (request.pipeline()) copyPipeline(plan, staging, cancelled, progress);
            else try (var source = BatchFiles.openReviewed(request.source())) {
                if (!source.snapshot().identity().equals(plan.identity()))
                    throw new IOException("Source changed since split review; review again");
                writeBatches(plan, source, staging.resolve("train/data.synbatch"), false, cancelled, progress);
                source.rewindEpoch();
                writeBatches(plan, source, staging.resolve("validation/data.synbatch"), true, cancelled, progress);
            }
            long files;
            try (var paths = Files.walk(staging)) { files = paths.filter(Files::isRegularFile).count(); }
            verifySource(plan, cancelled);
            check(cancelled);
            // No REPLACE_EXISTING. The destination must remain unused throughout the operation.
            if (Files.exists(request.destination())) throw new IOException("Destination was created by another operation");
            Files.move(staging, request.destination(), StandardCopyOption.ATOMIC_MOVE);
            published = true;
            return new Result(plan.training(), plan.validation(), request.pipeline(), files, plan.trainingSamples(), plan.validationSamples());
        } finally {
            if (!published) try (var paths = Files.walk(staging)) {
                for (var path : paths.sorted(java.util.Comparator.reverseOrder()).toList()) Files.deleteIfExists(path);
            }
        }
    }

    static BitSet membership(int total, int valid, long seed, Order order) {
        BitSet selected = new BitSet(total);
        if (order == Order.ORDERED) { selected.set(total - valid, total); return selected; }
        // Random selection is bounded to one bit per example; keep that selection until publication.
        Random random = new Random(seed); int needed = valid;
        for (int i = 0; i < total; i++) if (random.nextInt(total - i) < needed) { selected.set(i); needed--; }
        return selected;
    }
    private static void copyPipeline(Plan plan, Path staging, BooleanSupplier cancelled, Consumer<Progress> progress) throws IOException {
        Path training = staging.resolve("train");
        Path validation = staging.resolve("validation");
        Files.createDirectory(training.resolve("samples"));
        Files.createDirectory(validation.resolve("samples"));
        byte[] buffer = new byte[64 * 1024];
        try (var trainRows = Files.newBufferedWriter(training.resolve("manifest.tsv"));
             var validRows = Files.newBufferedWriter(validation.resolve("manifest.tsv"))) {
            for (int index = 0; index < plan.samples(); index++) {
                check(cancelled);
                var sample = plan.pipeline.rows().get(index);
                boolean valid = plan.validation.get(index);
                var relative = splitSamplePath(index, sample);
                copy(sample.path(), (valid ? validation : training).resolve(relative),
                        plan.pipeline.inspection().sampleBytes(index), buffer, cancelled);
                var output = valid ? validRows : trainRows;
                output.write(relative);
                output.write('\t');
                output.write(sample.targetValues());
                output.write('\n');
                progress.accept(new Progress(index + 1, plan.samples(), "Copying raw samples: " + (valid ? "validation" : "train")));
            }
        }
        var vocabulary = plan.configuration().get("text.vocabulary");
        if (vocabulary != null) {
            Path source = plan.request().source().getParent().resolve(vocabulary).normalize();
            int bytes = plan.pipeline.inspection().vocabularyBytes();
            copy(source, training.resolve("vocabulary.txt"), bytes, buffer, cancelled);
            copy(source, validation.resolve("vocabulary.txt"), bytes, buffer, cancelled);
        }
        verifyPartition(plan, training, false, cancelled);
        verifyPartition(plan, validation, true, cancelled);
    }

    private static String splitSamplePath(int index, PipelineConfig.Sample sample) {
        // Retain extension for readers that use the filename; ordinal avoids basename collisions.
        return "samples/" + index + "-" + sample.path().getFileName();
    }

    private static void verifyPartition(Plan plan, Path directory, boolean valid, BooleanSupplier cancelled) throws IOException {
        var expectedProperties = new HashMap<>(plan.configuration());
        expectedProperties.put("manifest", "manifest.tsv");
        if (expectedProperties.containsKey("text.vocabulary")) expectedProperties.put("text.vocabulary", "vocabulary.txt");
        if (valid) {
            expectedProperties.put("shuffle", "false");
            if (expectedProperties.get("reader").equals("image")) expectedProperties.put("image.flip.horizontal", "0");
        }
        Properties properties = new Properties();
        properties.putAll(expectedProperties);
        Path entryPoint = directory.resolve("pipeline.properties");
        try (var writer = Files.newBufferedWriter(entryPoint, StandardCharsets.UTF_8)) {
            properties.store(writer, "Fixed physical data split; originals preserved");
        }
        var staged = PipelineConfig.load(entryPoint);
        var actual = staged.inspectForSplit(cancelled);
        if (!expectedProperties.equals(staged.configuration())
                || !actual.vocabularyIdentity().equals(plan.pipeline.inspection().vocabularyIdentity())
                || staged.sampleRows().size() != (valid ? plan.validationSamples() : plan.trainingSamples())) {
            throw new IOException("Prepared " + directory.getFileName() + " pipeline differs from split review");
        }
        int position = 0;
        for (int index = 0; index < plan.samples(); index++) {
            if (plan.validation.get(index) != valid) continue;
            var expected = plan.pipeline.rows().get(index);
            var found = staged.sampleRows().get(position);
            if (!directory.resolve(splitSamplePath(index, expected)).equals(found.path())
                    || !expected.targetValues().equals(found.targetValues())
                    || !plan.pipeline.inspection().sameSample(index, actual, position)) {
                throw new IOException("Prepared " + directory.getFileName() + " sample " + index + " differs from split review");
            }
            position++;
        }
    }

    private static void verifySource(Plan plan, BooleanSupplier cancelled) throws IOException {
        check(cancelled);
        if (plan.pipeline != null) {
            var pipeline = PipelineConfig.load(plan.request().source());
            var inspection = pipeline.inspectForSplit(cancelled);
            if (pipelineIdentity(new ReviewedPipeline(pipeline.configuration(), pipeline.sampleRows(), inspection))
                    .equals(plan.identity())) return;
        } else {
            try (var source = BatchFiles.open(plan.request().source())) {
                if (source.snapshot().identity().equals(plan.identity())) return;
            }
        }
        throw new IOException("Source changed since split review; review again");
    }

    private static void copy(Path source, Path target, int reviewedBytes, byte[] buffer, BooleanSupplier cancelled) throws IOException {
        try (var input = Files.newInputStream(source); var output = Files.newOutputStream(target, java.nio.file.StandardOpenOption.CREATE_NEW)) {
            int remaining = reviewedBytes;
            while (remaining > 0) {
                check(cancelled);
                int read = input.read(buffer, 0, Math.min(remaining, buffer.length));
                if (read < 0) throw new IOException("Source shrank since split review: " + source);
                output.write(buffer, 0, read);
                remaining -= read;
            }
            check(cancelled);
            if (input.read() != -1) throw new IOException("Source grew since split review: " + source);
        }
    }
    private static void writeBatches(Plan plan, FileBatchSource source, Path target, boolean valid,
                                     BooleanSupplier cancelled, Consumer<Progress> progress) throws IOException {
        long count = (valid ? plan.validationSamples() : plan.trainingSamples()) / plan.batchSize();
        Iterable<TrainingBatch> batches = () -> new Iterator<>() {
            int global, lane; long emitted;
            @Override public boolean hasNext() { return emitted < count; }
            @Override public TrainingBatch next() {
                if (!hasNext()) throw new NoSuchElementException();
                var buffers = new ArrayList<byte[]>();
                for (var descriptor : plan.descriptors()) buffers.add(new byte[Math.toIntExact(Math.multiplyExact(descriptor.shape().elementCount(), descriptor.dataType().bitWidth() / 8))]);
                int filled = 0;
                try {
                    while (filled < plan.batchSize()) {
                        check(cancelled);
                        var batch = source.peek();
                        if (batch == null) throw new IOException("Source ended before all split samples were read");
                        if (plan.validation.get(global) == valid) {
                            for (int slot = 0; slot < buffers.size(); slot++) copyLane(batch.inputs().get(slot), lane, MemorySegment.ofArray(buffers.get(slot)), filled, plan.sampleAxes().get(slot), plan.batchSize());
                            filled++;
                        }
                        lane++; global++;
                        if (lane == plan.batchSize()) { source.advance(); lane = 0; }
                    }
                    emitted++;
                    progress.accept(new Progress(emitted * plan.batchSize(), count * plan.batchSize(), "Writing " + (valid ? "validation" : "training") + " samples"));
                    var values = new ArrayList<HostValue>();
                    for (int slot = 0; slot < buffers.size(); slot++) values.add(HostValue.copyOf(plan.descriptors().get(slot), buffers.get(slot)));
                    return new TrainingBatch(values, plan.batchSize());
                } catch (IOException failure) { throw new UncheckedIOException(failure); }
            }
        };
        try { BatchFiles.write(target, plan.descriptors(), count, batches); }
        catch (UncheckedIOException failure) { throw failure.getCause(); }
    }
    private static void copyLane(HostValue value, int sourceLane, MemorySegment target, int targetLane, int axis, int batchSize) {
        long[] dims = value.descriptor().shape().toLongArray();
        long outer = 1, inner = value.descriptor().dataType().bitWidth() / 8;
        for (int i = 0; i < axis; i++) outer = Math.multiplyExact(outer, dims[i]);
        for (int i = axis + 1; i < dims.length; i++) inner = Math.multiplyExact(inner, dims[i]);
        for (long i = 0; i < outer; i++) MemorySegment.copy(value.data(), (i * batchSize + sourceLane) * inner, target, (i * batchSize + targetLane) * inner, inner);
    }
    private static void check(BooleanSupplier cancelled) { if (cancelled.getAsBoolean()) throw new CancellationException("Data split cancelled; no output data sets published"); }
}
