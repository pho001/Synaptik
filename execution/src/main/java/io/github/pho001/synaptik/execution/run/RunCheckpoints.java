package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.FilterInputStream;
import java.io.FilterOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.channels.Channels;
import java.nio.channels.FileChannel;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.security.DigestInputStream;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.Objects;
import java.util.ArrayList;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalLong;

/**
 * SYNAPRUN V7: V5 source/progress/metric/monitor/LR/plateau/accumulation prefix, V6 configuration map,
 * bounded epoch loss history and
 * optional exact accumulation progress, one complete SYNMODEL artifact, then SHA-256.
 * V1–V5 imports have no launch configuration. V1–V4 default to one microbatch and no accumulation progress.
 * V1–V3 have no LR/plateau metadata; V1 has empty metrics and V1/V2 no monitor history.
 * Integers are big-endian and optional tags canonical.
 * No artifact staging/copy or sidecar is used. Saves require atomic replacement; checksums detect
 * corruption, not malicious replacement. Parent-directory power-loss durability is not claimed.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
 *
 * @see io.github.pho001.synaptik.execution.run.TrainingRunner
 */
public final class RunCheckpoints {
    private static final long MAGIC = 0x53594e415052554eL;
    private static final int VERSION = 7;
    private static final int DIGEST_BYTES = 32;
    private RunCheckpoints() {}

    /**
     * Probes only the magic header; {@link #load(Path)} performs full format validation.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return true only when the complete recognized magic prefix is present
     * @throws java.io.IOException if the input cannot be opened or its header read
     */
    public static boolean hasHeader(Path path) throws IOException {
        try (var input = new DataInputStream(Files.newInputStream(path))) {
            try {
                return input.readLong() == MAGIC;
            } catch (EOFException truncated) {
                return false;
            }
        }
    }

    /**
     * Publishes a bounded document using current detached program/state; default-limits overloads delegate to their explicit-limits form.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param checkpoint complete detached run continuation document with frozen model, cursors, plan and observed histories
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public static void save(Path path, RunCheckpoint checkpoint) throws IOException {
        save(path, checkpoint, RunCheckpointLimits.defaults());
    }

    /**
     * Publishes a bounded document using current detached program/state; default-limits overloads delegate to their explicit-limits form.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param checkpoint complete detached run continuation document with frozen model, cursors, plan and observed histories
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @throws java.io.IOException if bounded serialization or filesystem publication fails
     */
    public static void save(Path path, RunCheckpoint checkpoint, RunCheckpointLimits limits) throws IOException {
        Objects.requireNonNull(checkpoint, "checkpoint");
        Objects.requireNonNull(limits, "limits");
        Path target = path.toAbsolutePath();
        Path temporary = Files.createTempFile(target.getParent(), ".synaptik-run-", ".tmp");
        try {
            MessageDigest digest = sha256();
            try (FileChannel channel = FileChannel.open(temporary, StandardOpenOption.WRITE);
                 var bounded = new LimitedOutput(new BufferedOutputStream(Channels.newOutputStream(channel)),
                         limits.maxFileBytes());
                 var digested = new DigestOutputStream(bounded, digest);
                 var output = new DataOutputStream(digested)) {
                output.writeLong(MAGIC);
                output.writeInt(VERSION);
                output.writeLong(checkpoint.options().epochs());
                var budget = new MetadataBudget(limits);
                writeSource(output, checkpoint.source(), limits, budget);
                var progress = checkpoint.progress();
                output.writeLong(progress.completedBatches());
                output.writeLong(progress.completedExamples());
                output.writeLong(progress.activeNanos());
                output.writeBoolean(progress.lastLoss().isPresent());
                if (progress.lastLoss().isPresent()) output.writeLong(Double.doubleToRawLongBits(progress.lastLoss().getAsDouble()));
                output.writeLong(Double.doubleToRawLongBits(progress.epochLossSum()));
                output.writeLong(progress.epochLossCount());
                writeMetrics(output, checkpoint.metrics(), limits, budget);
                output.writeBoolean(checkpoint.validationSource().isPresent());
                if (checkpoint.validationSource().isPresent()) {
                    writeSource(output, checkpoint.validationSource().orElseThrow(), limits, budget);
                }
                writeMonitor(output, checkpoint.options().monitor(), checkpoint.metrics().monitor(), limits, budget);
                writeLearningRate(output, checkpoint.metrics().learningRate());
                writePlateau(output, checkpoint.options().plateau(), checkpoint.metrics().plateau(), limits, budget);
                output.writeInt(checkpoint.options().accumulationSteps());
                output.writeBoolean(checkpoint.metrics().accumulation().isPresent());
                if (checkpoint.metrics().accumulation().isPresent()) {
                    var accumulation = checkpoint.metrics().accumulation().orElseThrow();
                    output.writeLong(accumulation.optimizerUpdates());
                    output.writeLong(accumulation.pendingBatches());
                }
                budget.elements(checkpoint.configuration().size());
                output.writeInt(checkpoint.configuration().size());
                for (var entry : new java.util.TreeMap<>(checkpoint.configuration()).entrySet()) {
                    writeString(output, entry.getKey(), limits, budget);
                    writeString(output, entry.getValue(), limits, budget);
                }
                budget.elements(checkpoint.metrics().lossHistory().size());
                output.writeInt(checkpoint.metrics().lossHistory().size());
                for (var point : checkpoint.metrics().lossHistory()) {
                    output.writeLong(point.epoch());
                    output.writeBoolean(point.training().isPresent());
                    if (point.training().isPresent()) output.writeDouble(point.training().getAsDouble());
                    output.writeBoolean(point.validation().isPresent());
                    if (point.validation().isPresent()) output.writeDouble(point.validation().getAsDouble());
                }
                Artifacts.writeTo(output, checkpoint.model(), limits.artifactLimits());
                output.flush();
                digested.on(false);
                output.write(digest.digest());
                output.flush();
                channel.force(true);
            }
            Files.move(temporary, target, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
        } catch (IOException | RuntimeException | Error failure) {
            try { Files.deleteIfExists(temporary); }
            catch (IOException cleanup) { failure.addSuppressed(cleanup); }
            throw failure;
        }
    }

    /**
     * Loads the declared bounded artifact, properties, or aligned embedding table; it does not infer a new symbolic model recipe.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @return a validated complete detached run continuation document
     * @throws java.io.IOException if bounded checkpoint parsing, integrity checks or embedded artifact loading fails
     */
    public static RunCheckpoint load(Path path) throws IOException {
        return load(path, RunCheckpointLimits.defaults());
    }

    /**
     * Loads the declared bounded artifact, properties, or aligned embedding table; it does not infer a new symbolic model recipe.
     *
     * <p>Consumer example (explicit initialization and ownership):</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
     * @param path filesystem location to read or publish; the filename extension does not determine stored document kind
     * @param limits explicit admission ceilings for the corresponding document and nested values
     * @return a validated complete detached run continuation document
     * @throws java.io.IOException if bounded checkpoint parsing, integrity checks or embedded artifact loading fails
     */
    public static RunCheckpoint load(Path path, RunCheckpointLimits limits) throws IOException {
        return load(path, limits, false);
    }

    /**
     * Loads a complete training snapshot and embedded model using the current wire versions.
     * @param path source opened and closed by this call
     * @return validated detached training state
     * @throws IOException if the version, format, or contents cannot be admitted
     */
    public static RunCheckpoint loadCurrent(Path path) throws IOException {
        return load(path, RunCheckpointLimits.defaults(), true);
    }

    private static RunCheckpoint load(Path path, RunCheckpointLimits limits, boolean current) throws IOException {
        Objects.requireNonNull(limits, "limits");
        try (FileChannel channel = FileChannel.open(path, StandardOpenOption.READ)) {
            long size = channel.size();
            if (size > limits.maxFileBytes()) throw new IOException("Run checkpoint exceeds file limit");
            if (size < 12 + DIGEST_BYTES) throw new IOException("Truncated run checkpoint");
            var digest = sha256();
            try (var counted = new CountedInput(new BufferedInputStream(Channels.newInputStream(channel)), size);
                 var digested = new DigestInputStream(counted, digest);
                 var input = new DataInputStream(digested)) {
                if (input.readLong() != MAGIC) throw new IOException("Unknown run checkpoint magic");
                int version = input.readInt();
                if (version != 1 && version != 2 && version != 3 && version != 4 && version != 5 && version != 6 && version != VERSION) {
                    throw new IOException("Unsupported run checkpoint version");
                }
                if (current && version != VERSION)
                    throw new IOException("Training snapshot uses format version " + version + ". Convert it to version " + VERSION + " before opening it.");
                var options = new RunOptions(input.readLong());
                var budget = new MetadataBudget(limits);
                var source = readSource(input, counted, limits, budget);
                long batches = input.readLong();
                long examples = input.readLong();
                long nanos = input.readLong();
                OptionalDouble loss = readOptionalDouble(input);
                var progress = new RunProgress(batches, examples, nanos, loss,
                        Double.longBitsToDouble(input.readLong()), input.readLong());
                RunMetrics metrics = version == 1 ? RunMetrics.trainingOnly()
                        : readMetrics(input, counted, limits, budget);
                Optional<BatchSourceState> validationSource = version >= 2 && readPresent(input)
                        ? Optional.of(readSource(input, counted, limits, budget)) : Optional.empty();
                if (version >= 3 && readPresent(input)) {
                    String metric = readString(input, limits, remaining(counted), budget);
                    MetricDirection direction = switch (input.readUnsignedByte()) {
                        case 0 -> MetricDirection.MIN;
                        case 1 -> MetricDirection.MAX;
                        default -> throw new IOException("Unknown monitor direction");
                    };
                    double delta = Double.longBitsToDouble(input.readLong());
                    OptionalLong patience = readPresent(input) ? OptionalLong.of(input.readLong()) : OptionalLong.empty();
                    Optional<Path> best = Optional.empty();
                    if (readPresent(input)) {
                        Path target = Path.of(readString(input, limits, remaining(counted), budget));
                        if (!target.isAbsolute()) throw new IOException("Monitor checkpoint path must be absolute");
                        best = Optional.of(target);
                    }
                    var policy = new ValidationMonitor(metric, direction, delta, patience, best);
                    var state = readHistory(input);
                    options = options.monitor(policy);
                    metrics = new RunMetrics(metrics.stage(), metrics.training(), metrics.validation(),
                            metrics.lastEpoch(), Optional.of(state));
                }
                if (version >= 4) {
                    Optional<LearningRateState> learningRate = readPresent(input)
                            ? Optional.of(new LearningRateState(input.readLong(),
                            Double.longBitsToDouble(input.readLong()), Double.longBitsToDouble(input.readLong())))
                            : Optional.empty();
                    Optional<PlateauState> plateau = Optional.empty();
                    if (readPresent(input)) {
                        String metric = readString(input, limits, remaining(counted), budget);
                        MetricDirection direction = switch (input.readUnsignedByte()) {
                            case 0 -> MetricDirection.MIN;
                            case 1 -> MetricDirection.MAX;
                            default -> throw new IOException("Unknown plateau direction");
                        };
                        var policy = new ReduceLROnPlateau(metric, direction,
                                Double.longBitsToDouble(input.readLong()), input.readLong(),
                                Double.longBitsToDouble(input.readLong()), Double.longBitsToDouble(input.readLong()));
                        plateau = Optional.of(new PlateauState(readHistory(input), input.readLong()));
                        options = options.reduceOnPlateau(policy);
                    }
                    metrics = new RunMetrics(metrics.stage(), metrics.training(), metrics.validation(),
                            metrics.lastEpoch(), metrics.monitor(), learningRate, plateau);
                }
                if (version >= 5) {
                    options = options.accumulationSteps(input.readInt());
                    Optional<AccumulationState> accumulation = readPresent(input)
                            ? Optional.of(new AccumulationState(input.readLong(), input.readLong())) : Optional.empty();
                    metrics = new RunMetrics(metrics.stage(), metrics.training(), metrics.validation(),
                            metrics.lastEpoch(), metrics.monitor(), metrics.learningRate(), metrics.plateau(), accumulation);
                }
                var configuration = new java.util.LinkedHashMap<String, String>();
                if (version >= 6) {
                    int count = input.readInt();
                    budget.elements(count);
                    if (count > 4096) throw new IOException("Run configuration exceeds entry limit");
                    for (int i = 0; i < count; i++) {
                        String key = readString(input, limits, remaining(counted), budget);
                        String value = readString(input, limits, remaining(counted), budget);
                        if (key.isBlank() || configuration.putIfAbsent(key, value) != null)
                            throw new IOException("Invalid or duplicate run configuration key");
                    }
                }
                if (version >= 7) {
                    int count = input.readInt();
                    budget.elements(count);
                    if (count > RunMetrics.MAX_LOSS_HISTORY) throw new IOException("Loss history exceeds entry limit");
                    var history = new java.util.ArrayList<LossPoint>();
                    for (int i = 0; i < count; i++) history.add(new LossPoint(input.readLong(),
                            readPresent(input) ? OptionalDouble.of(input.readDouble()) : OptionalDouble.empty(),
                            readPresent(input) ? OptionalDouble.of(input.readDouble()) : OptionalDouble.empty()));
                    metrics = metrics.withLossHistory(history);
                }
                long modelBytes = size - counted.count - DIGEST_BYTES;
                if (modelBytes <= 0) throw new IOException("Truncated embedded model");
                var model = current ? Artifacts.readCurrentFrom(input, modelBytes, limits.artifactLimits())
                        : Artifacts.readFrom(input, modelBytes, limits.artifactLimits());
                digested.on(false);
                byte[] expected = new byte[DIGEST_BYTES];
                input.readFully(expected);
                if (!MessageDigest.isEqual(expected, digest.digest())) throw new IOException("Run checkpoint checksum mismatch");
                if (input.read() != -1 || channel.size() != size) throw new IOException("Trailing run checkpoint bytes");
                return new RunCheckpoint(model, options, source, progress, metrics, validationSource, configuration);
            } catch (IllegalArgumentException | ArithmeticException failure) {
                throw new IOException("Invalid run checkpoint metadata", failure);
            }
        }
    }

    private static void writeString(DataOutputStream output, String value, RunCheckpointLimits limits,
                                    MetadataBudget budget) throws IOException {
        // Check UTF-16 length first so hostile input cannot force an unbounded encoder allocation.
        if (value.length() > limits.maxStringBytes()) throw new IOException("Source string exceeds limit");
        ByteBuffer encoded = StandardCharsets.UTF_8.newEncoder().onMalformedInput(CodingErrorAction.REPORT)
                .onUnmappableCharacter(CodingErrorAction.REPORT).encode(CharBuffer.wrap(value));
        if (encoded.remaining() > limits.maxStringBytes()) throw new IOException("Source string exceeds limit");
        budget.string(encoded.remaining());
        output.writeInt(encoded.remaining());
        output.write(encoded.array(), encoded.arrayOffset() + encoded.position(), encoded.remaining());
    }

    private static String readString(DataInputStream input, RunCheckpointLimits limits, long remaining,
                                     MetadataBudget budget) throws IOException {
        int length = input.readInt();
        if (length < 0 || length > limits.maxStringBytes() || length > remaining - Integer.BYTES) {
            throw new IOException("Invalid source string length");
        }
        budget.string(length);
        byte[] bytes = new byte[length];
        input.readFully(bytes);
        try {
            return StandardCharsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT)
                    .onUnmappableCharacter(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(bytes)).toString();
        } catch (CharacterCodingException failure) {
            throw new IOException("Invalid source UTF-8", failure);
        }
    }

    private static void writeSource(DataOutputStream output, BatchSourceState source,
                                    RunCheckpointLimits limits, MetadataBudget budget) throws IOException {
        writeString(output, source.kind(), limits, budget);
        writeString(output, source.identity(), limits, budget);
        output.writeLong(source.epoch());
        output.writeLong(source.position());
        byte[] payload = source.payload();
        if (payload.length > limits.maxSourceStateBytes()) throw new IOException("Source state exceeds limit");
        output.writeInt(payload.length);
        output.write(payload);
    }

    private static BatchSourceState readSource(DataInputStream input, CountedInput counted,
                                               RunCheckpointLimits limits, MetadataBudget budget) throws IOException {
        String kind = readString(input, limits, remaining(counted), budget);
        String identity = readString(input, limits, remaining(counted), budget);
        long epoch = input.readLong(), position = input.readLong();
        int length = input.readInt();
        if (length < 0 || length > limits.maxSourceStateBytes() || length > remaining(counted)) {
            throw new IOException("Invalid source state length");
        }
        byte[] payload = new byte[length];
        input.readFully(payload);
        return new BatchSourceState(kind, identity, epoch, position, payload);
    }

    private static void writeMonitor(DataOutputStream output, Optional<ValidationMonitor> policy,
                                     Optional<MonitorState> state, RunCheckpointLimits limits,
                                     MetadataBudget budget) throws IOException {
        output.writeBoolean(policy.isPresent());
        if (policy.isEmpty()) return;
        var monitor = policy.orElseThrow();
        writeString(output, monitor.metric(), limits, budget);
        output.writeByte(switch (monitor.direction()) { case MIN -> 0; case MAX -> 1; });
        output.writeLong(Double.doubleToRawLongBits(monitor.minDelta()));
        output.writeBoolean(monitor.patience().isPresent());
        if (monitor.patience().isPresent()) output.writeLong(monitor.patience().getAsLong());
        output.writeBoolean(monitor.bestCheckpoint().isPresent());
        if (monitor.bestCheckpoint().isPresent()) writeString(output, monitor.bestCheckpoint().orElseThrow().toString(), limits, budget);
        writeHistory(output, state.orElseThrow());
    }

    private static void writeLearningRate(DataOutputStream output, Optional<LearningRateState> state) throws IOException {
        output.writeBoolean(state.isPresent());
        if (state.isEmpty()) return;
        var value = state.orElseThrow();
        output.writeLong(value.updates());
        output.writeLong(Double.doubleToRawLongBits(value.baseRate()));
        output.writeLong(Double.doubleToRawLongBits(value.factor()));
    }

    private static void writePlateau(DataOutputStream output, Optional<ReduceLROnPlateau> policy,
                                     Optional<PlateauState> state, RunCheckpointLimits limits,
                                     MetadataBudget budget) throws IOException {
        output.writeBoolean(policy.isPresent());
        if (policy.isEmpty()) return;
        var value = policy.orElseThrow();
        writeString(output, value.metric(), limits, budget);
        output.writeByte(switch (value.direction()) { case MIN -> 0; case MAX -> 1; });
        output.writeLong(Double.doubleToRawLongBits(value.factor()));
        output.writeLong(value.patience());
        output.writeLong(Double.doubleToRawLongBits(value.minDelta()));
        output.writeLong(Double.doubleToRawLongBits(value.minRate()));
        writeHistory(output, state.orElseThrow().history());
        output.writeLong(state.orElseThrow().reductions());
    }

    private static void writeHistory(DataOutputStream output, MonitorState history) throws IOException {
        output.writeLong(history.lastEvaluatedEpoch());
        output.writeBoolean(history.bestValue().isPresent());
        if (history.bestValue().isPresent()) {
            output.writeLong(Double.doubleToRawLongBits(history.bestValue().getAsDouble()));
            output.writeLong(history.bestEpoch().orElseThrow());
        }
        output.writeLong(history.badEpochs());
    }

    private static MonitorState readHistory(DataInputStream input) throws IOException {
        long last = input.readLong();
        OptionalDouble value = OptionalDouble.empty();
        OptionalLong epoch = OptionalLong.empty();
        if (readPresent(input)) {
            value = OptionalDouble.of(Double.longBitsToDouble(input.readLong()));
            epoch = OptionalLong.of(input.readLong());
        }
        return new MonitorState(last, value, epoch, input.readLong());
    }

    private static void writeMetrics(DataOutputStream output, RunMetrics metrics,
                                     RunCheckpointLimits limits, MetadataBudget budget) throws IOException {
        output.writeByte(switch (metrics.stage()) { case TRAINING -> 0; case VALIDATION -> 1; });
        writeMetricProgress(output, metrics.training(), limits, budget);
        output.writeBoolean(metrics.validation().isPresent());
        if (metrics.validation().isPresent()) {
            var value = metrics.validation().orElseThrow();
            output.writeLong(value.position());
            output.writeLong(value.batchesPerEpoch());
            output.writeLong(value.examplesPerEpoch());
            output.writeLong(value.completedExamples());
            output.writeLong(value.activeNanos());
            writeMetricProgress(output, value.metrics(), limits, budget);
        }
        output.writeBoolean(metrics.lastEpoch().isPresent());
        if (metrics.lastEpoch().isPresent()) {
            var value = metrics.lastEpoch().orElseThrow();
            output.writeLong(value.epoch());
            writeMetricProgress(output, value.training(), limits, budget);
            output.writeBoolean(value.validation().isPresent());
            if (value.validation().isPresent()) writeMetricProgress(output, value.validation().orElseThrow(), limits, budget);
            output.writeBoolean(value.trainingBatchMean().isPresent());
            if (value.trainingBatchMean().isPresent()) {
                output.writeLong(Double.doubleToRawLongBits(value.trainingBatchMean().getAsDouble()));
            }
        }
    }

    private static RunMetrics readMetrics(DataInputStream input, CountedInput counted,
                                          RunCheckpointLimits limits, MetadataBudget budget) throws IOException {
        RunStage stage = switch (input.readUnsignedByte()) {
            case 0 -> RunStage.TRAINING;
            case 1 -> RunStage.VALIDATION;
            default -> throw new IOException("Unknown run stage");
        };
        var training = readMetricProgress(input, counted, limits, budget);
        Optional<ValidationProgress> validation = Optional.empty();
        if (readPresent(input)) {
            long position = input.readLong(), batches = input.readLong(), examples = input.readLong();
            long completed = input.readLong(), nanos = input.readLong();
            validation = Optional.of(new ValidationProgress(position, batches, examples, completed, nanos,
                    readMetricProgress(input, counted, limits, budget)));
        }
        Optional<EpochMetrics> last = Optional.empty();
        if (readPresent(input)) {
            long epoch = input.readLong();
            var epochTraining = readMetricProgress(input, counted, limits, budget);
            Optional<MetricProgress> epochValidation = readPresent(input)
                    ? Optional.of(readMetricProgress(input, counted, limits, budget)) : Optional.empty();
            last = Optional.of(new EpochMetrics(epoch, epochTraining, epochValidation, readOptionalDouble(input)));
        }
        return new RunMetrics(stage, training, validation, last);
    }

    private static void writeMetricProgress(DataOutputStream output, MetricProgress progress,
                                            RunCheckpointLimits limits, MetadataBudget budget) throws IOException {
        budget.elements(progress.totals().size());
        output.writeLong(progress.observedBatches());
        output.writeInt(progress.totals().size());
        for (var value : progress.totals()) {
            writeString(output, value.name(), limits, budget);
            output.writeLong(Double.doubleToRawLongBits(value.total()));
            output.writeLong(value.count());
        }
    }

    private static MetricProgress readMetricProgress(DataInputStream input, CountedInput counted,
                                                     RunCheckpointLimits limits, MetadataBudget budget) throws IOException {
        long batches = input.readLong();
        int count = input.readInt();
        budget.elements(count);
        if (count > remaining(counted) / 21) throw new IOException("Truncated metric collection");
        var totals = new ArrayList<MetricTotal>(count);
        for (int i = 0; i < count; i++) {
            totals.add(new MetricTotal(readString(input, limits, remaining(counted), budget),
                    Double.longBitsToDouble(input.readLong()), input.readLong()));
        }
        return new MetricProgress(batches, totals);
    }

    private static boolean readPresent(DataInputStream input) throws IOException {
        int present = input.readUnsignedByte();
        if (present > 1) throw new IOException("Noncanonical optional tag");
        return present == 1;
    }

    private static OptionalDouble readOptionalDouble(DataInputStream input) throws IOException {
        return readPresent(input) ? OptionalDouble.of(Double.longBitsToDouble(input.readLong())) : OptionalDouble.empty();
    }

    private static long remaining(CountedInput input) {
        return input.maximum - input.count - DIGEST_BYTES;
    }

    /** Envelope metadata shares the artifact's aggregate element and UTF-8 byte ceilings. */
    private static final class MetadataBudget {
        private final RunCheckpointLimits limits;
        private long elements;
        private long strings;
        MetadataBudget(RunCheckpointLimits limits) { this.limits = limits; }
        void elements(int count) throws IOException {
            if (count < 0 || count > limits.artifactLimits().maxCollectionElements() - elements) {
                throw new IOException("Aggregate run metric collection limit exceeded");
            }
            elements += count;
        }
        void string(int count) throws IOException {
            if (count > limits.artifactLimits().maxTotalStringBytes() - strings) {
                throw new IOException("Aggregate run string limit exceeded");
            }
            strings += count;
        }
    }

    private static MessageDigest sha256() {
        try { return MessageDigest.getInstance("SHA-256"); }
        catch (NoSuchAlgorithmException impossible) { throw new AssertionError(impossible); }
    }

    private static final class LimitedOutput extends FilterOutputStream {
        private final long maximum;
        private long count;
        LimitedOutput(OutputStream output, long maximum) { super(output); this.maximum = maximum; }
        /**
         * Streams a declared fixed number of exact-signature batches into a bounded checked file without retaining the entire dataset.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
         * @param value replacement scalar/control setting; see the enclosing method for units and admissible range
         * @throws java.io.IOException if bounded serialization or filesystem publication fails
         */
        @Override public void write(int value) throws IOException {
            reserve(1); out.write(value); count++;
        }
        /**
         * Streams a declared fixed number of exact-signature batches into a bounded checked file without retaining the entire dataset.
         *
         * <p>Consumer example (explicit initialization and ownership):</p>
         * {@snippet class="io.github.pho001.synaptik.examples.docs.TrainingExamples" region="runner"}
         * @param bytes exact dense native-order storage; raw BOOL lanes must be canonical
         * @param offset zero-based flattened row-major element offset, in lanes rather than bytes
         * @param length required logical or storage length for the declared operation
         * @throws java.io.IOException if bounded serialization or filesystem publication fails
         */
        @Override public void write(byte[] bytes, int offset, int length) throws IOException {
            Objects.checkFromIndexSize(offset, length, bytes.length);
            reserve(length); out.write(bytes, offset, length); count += length;
        }
        private void reserve(int length) throws IOException {
            if (length > maximum - count) throw new IOException("Run checkpoint exceeds file limit");
        }
    }

    private static final class CountedInput extends FilterInputStream {
        private final long maximum;
        private long count;
        CountedInput(InputStream input, long maximum) { super(input); this.maximum = maximum; }
        @Override public int read() throws IOException {
            int value = in.read();
            if (value >= 0) {
                if (count == maximum) throw new IOException("Run checkpoint grew while reading");
                count++;
            }
            return value;
        }
        @Override public int read(byte[] bytes, int offset, int length) throws IOException {
            Objects.checkFromIndexSize(offset, length, bytes.length);
            if (length == 0) return 0;
            if (count == maximum) return read();
            int read = in.read(bytes, offset, (int) Math.min(length, maximum - count));
            if (read > 0) count += read;
            return read;
        }
    }
}
