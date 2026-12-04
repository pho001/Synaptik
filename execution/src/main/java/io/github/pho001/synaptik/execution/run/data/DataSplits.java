package io.github.pho001.synaptik.execution.run.data;

import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.execution.run.TrainingBatch;
import io.github.pho001.synaptik.execution.run.data.pipeline.PipelineConfig;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.lang.foreign.MemorySegment;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.Properties;
import java.util.Random;
import java.util.concurrent.CancellationException;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Physical, sample-level partitions. Only a complete pair is published; originals are borrowed.
 *
 * <p>Planning exposes actual rounded membership counts and checks full-batch/sample-axis compatibility. Creation revalidates source identity, stages both partitions, then atomically publishes a new complete destination without replacing existing output. Random membership uses an explicit seed; ordered membership selects the trailing validation samples. Original files are borrowed and unchanged.</p>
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
     * @param request immutable reviewed split request, including source, destination and membership policy
     * @param samples total individual samples in the reviewed input
     * @param validationSamples actual individual validation membership count after planning and batch compatibility rounding
     * @param batchSize positive number of individual samples collated into a full batch
     * @param sampleAxes one explicit example-axis index per fixed-batch input, or empty to require unambiguous inference
     * @param descriptors ordered concrete sample/input declarations used to validate later values without inference from decoded data
     * @param identity stable nonblank content/batching identity; a changed source must not masquerade as the same continuation
     * @param sourceBytes reviewed source byte total for the planned split
     * @param configuration reviewed normalized source pipeline properties retained for physical split creation
     */
    public record Plan(Request request, int samples, int validationSamples, int batchSize,
                       List<Integer> sampleAxes, List<TensorDescriptor> descriptors, String identity, long sourceBytes, java.util.Map<String, String> configuration) {
        /**
         * Validates and snapshots the immutable Plan components described by this record.
         *
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="pipelineAndSplit"}
         * @param request immutable reviewed split request, including source, destination and membership policy
         * @param samples total individual samples in the reviewed input
         * @param validationSamples actual individual validation membership count after planning and batch compatibility rounding
         * @param batchSize positive number of individual samples collated into a full batch
         * @param sampleAxes one explicit example-axis index per fixed-batch input, or empty to require unambiguous inference
         * @param descriptors ordered concrete sample/input declarations used to validate later values without inference from decoded data
         * @param identity stable nonblank content/batching identity; a changed source must not masquerade as the same continuation
         * @param sourceBytes reviewed source byte total for the planned split
         * @param configuration reviewed normalized source pipeline properties retained for physical split creation
         */
        public Plan { sampleAxes = List.copyOf(sampleAxes); descriptors = List.copyOf(descriptors); configuration = java.util.Map.copyOf(configuration); }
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
        java.util.Map<String, String> configuration = java.util.Map.of();
        int samples, batchSize; long bytes; String identity; List<Integer> axes = new ArrayList<>(); List<TensorDescriptor> descriptors;
        if (request.pipeline()) {
            var pipeline = PipelineConfig.load(request.source());
            configuration = pipeline.configuration();
            samples = pipeline.sampleRows().size(); batchSize = pipeline.batchSize();
            bytes = 0;
            for (var row : pipeline.sampleRows()) bytes = Math.addExact(bytes, Files.size(row.path()));
            try (var source = pipeline.open()) { identity = source.snapshot().identity(); descriptors = source.inputDescriptors(); }
        } else {
            try (var source = BatchFiles.open(request.source())) {
                if (source.inputSignatures().size() != 1) {
                    throw new IOException("Splitting requires one fixed batch signature; split raw samples before batching instead");
                }
                batchSize = Math.toIntExact(source.peek().examples());
                if (batchSize <= 0) throw new IOException("Cannot split batches without a positive example count");
                samples = Math.toIntExact(source.examplesPerEpoch());
                if (samples != Math.multiplyExact(source.batchesPerEpoch(), batchSize)) throw new IOException("Splitting requires a fixed full batch size; use a raw pipeline for partial batches");
                descriptors = source.inputDescriptors(); identity = source.snapshot().identity(); bytes = Files.size(request.source());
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
                while (source.peek() != null) {
                    if (source.peek().examples() != batchSize) throw new IOException("Mixed or partial batch example counts; split raw samples before batching instead");
                    source.advance();
                }
            }
        }
        int valid = (int) Math.round(samples * request.validationFraction());
        // Native fixed-shape files retain their signature; expose rounding before the user commits.
        if (!request.pipeline()) valid = (int) (Math.round((double) valid / batchSize) * batchSize);
        if (valid <= 0 || valid >= samples) throw new IOException("Each data set must contain at least one complete batch / sample");
        if (request.pipeline()) {
            var p = PipelineConfig.load(request.source()).configuration();
            if (p.get("batch.last").equals("REQUIRE_FULL") && (valid % batchSize != 0 || (samples - valid) % batchSize != 0))
                throw new IOException("REQUIRE_FULL requires both sample counts to be divisible by batch size " + batchSize);
            if (p.get("batch.last").equals("DROP") && Math.min(valid, samples - valid) < batchSize)
                throw new IOException("DROP would produce an empty data set; increase the data set or reduce batch size");
        }
        return new Plan(request, samples, valid, batchSize, axes, descriptors, identity, bytes, configuration);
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
        if (!plan.equals(plan(request))) throw new IOException("Source changed since split review; review again");
        check(cancelled);
        BitSet validation = membership(plan.samples(), plan.validationSamples(), request.seed(), request.order());
        Path staging = Files.createTempDirectory(request.destination().getParent(), ".synaptik-split-");
        boolean published = false;
        try {
            Files.createDirectory(staging.resolve("train")); Files.createDirectory(staging.resolve("validation"));
            if (request.pipeline()) copyPipeline(plan, staging, validation, cancelled, progress);
            else {
                writeBatches(plan, staging.resolve("train/data.synbatch"), validation, false, cancelled, progress);
                writeBatches(plan, staging.resolve("validation/data.synbatch"), validation, true, cancelled, progress);
            }
            check(cancelled);
            long files;
            try (var paths = Files.walk(staging)) { files = paths.filter(Files::isRegularFile).count(); }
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
        // Reservoir selection, bounded to one bit per example; never saved as a membership catalog.
        Random random = new Random(seed); int needed = valid;
        for (int i = 0; i < total; i++) if (random.nextInt(total - i) < needed) { selected.set(i); needed--; }
        return selected;
    }
    private static void copyPipeline(Plan plan, Path staging, BitSet validation, BooleanSupplier cancelled, Consumer<Progress> progress) throws IOException {
        var original = PipelineConfig.load(plan.request().source());
        var trainRows = new StringBuilder(); var validRows = new StringBuilder();
        for (String role : List.of("train", "validation")) Files.createDirectory(staging.resolve(role).resolve("samples"));
        for (int index = 0; index < original.sampleRows().size(); index++) {
            check(cancelled);
            var sample = original.sampleRows().get(index);
            String role = validation.get(index) ? "validation" : "train";
            // Retain extension for readers that use the filename; ordinal avoids basename collisions.
            String relative = "samples/" + index + "-" + sample.path().getFileName();
            copy(sample.path(), staging.resolve(role).resolve(relative), cancelled);
            (validation.get(index) ? validRows : trainRows).append(relative).append('\t').append(sample.targetValues()).append('\n');
            progress.accept(new Progress(index + 1, plan.samples(), "Copying raw samples: " + role));
        }
        for (String role : List.of("train", "validation")) {
            Path directory = staging.resolve(role);
            Files.writeString(directory.resolve("manifest.tsv"), role.equals("train") ? trainRows : validRows);
            Properties properties = new Properties(); properties.putAll(original.configuration());
            properties.setProperty("manifest", "manifest.tsv");
            if (role.equals("validation")) {
                properties.setProperty("shuffle", "false");
                if (properties.getProperty("reader").equals("image")) properties.setProperty("image.flip.horizontal", "0");
            }
            String vocab = properties.getProperty("text.vocabulary");
            if (vocab != null) {
                Path source = original.configurationPath().getParent().resolve(vocab).normalize();
                copy(source, directory.resolve("vocabulary.txt"), cancelled); properties.setProperty("text.vocabulary", "vocabulary.txt");
            }
            try (var writer = Files.newBufferedWriter(directory.resolve("pipeline.properties"), StandardCharsets.UTF_8)) { properties.store(writer, "Fixed physical data split; originals preserved"); }
            try (var source = PipelineConfig.load(directory.resolve("pipeline.properties")).open()) {
                if (source.batchesPerEpoch() <= 0) throw new IOException("Split creates an empty pipeline: " + role);
                long expected = role.equals("train") ? plan.trainingSamples() : plan.validationSamples();
                if (source.examplesPerEpoch() != expected) throw new IOException("Batch tail policy would discard samples in " + role + "; choose a ratio divisible by each pipeline batch/bucket size");
            }
        }
    }
    private static void copy(Path source, Path target, BooleanSupplier cancelled) throws IOException {
        try (var input = Files.newInputStream(source); var output = Files.newOutputStream(target, java.nio.file.StandardOpenOption.CREATE_NEW)) {
            byte[] buffer = new byte[64 * 1024]; int read;
            while ((read = input.read(buffer)) >= 0) { check(cancelled); output.write(buffer, 0, read); }
        }
    }
    private static void writeBatches(Plan plan, Path target, BitSet validation, boolean valid, BooleanSupplier cancelled, Consumer<Progress> progress) throws IOException {
        try (var source = BatchFiles.open(plan.request().source())) {
            if (!source.snapshot().identity().equals(plan.identity())) throw new IOException("Source changed");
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
                            if (validation.get(global) == valid) {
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
