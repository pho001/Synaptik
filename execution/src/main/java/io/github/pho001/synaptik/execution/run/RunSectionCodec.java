package io.github.pho001.synaptik.execution.run;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.training.AccumulationState;
import io.github.pho001.synaptik.training.schedule.LearningRateState;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.FilterOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.ByteBuffer;
import java.nio.CharBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HexFormat;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.OptionalLong;
import java.util.TreeMap;
import java.util.function.LongSupplier;

/**
 * Run metadata only. The caller frames the section with its exact byte length and owns integrity checks.
 * Section V1 is a big-endian int version followed by the SYNAPRUN V7 metadata fields,
 * without the run-file header, embedded model or checksum. V2 additionally records a pending best
 * publication and its optional whole-document SHA-256 token. V3 marks a published best and
 * retains its original destination version when a copy has different document bytes.
 * V4 records the known best destination version in an ordinary checkpoint.
 * Neither method closes a borrowed stream.
 */
final class RunSectionCodec {
    private static final int COMPLETE = 1;
    private static final int PENDING_BEST = 2;
    private static final int PUBLISHED_BEST = 3;
    private static final int KNOWN_BEST_DESTINATION = 4;
    private static final int FIELD_LAYOUT = 7;
    private static final HexFormat HEX = HexFormat.of();

    private RunSectionCodec() {}

    /** Writes the section and returns its length for the caller's framing. */
    static long writeTo(OutputStream destination, RunCheckpoint checkpoint, RunCheckpointLimits limits) throws IOException {
        Objects.requireNonNull(destination, "destination");
        Objects.requireNonNull(checkpoint, "checkpoint");
        Objects.requireNonNull(limits, "limits");
        validateProgress(checkpoint.options(), checkpoint.source(), checkpoint.progress(), checkpoint.metrics(),
                checkpoint.validationSource());
        var bounded = new LimitedOutput(destination, limits.maxFileBytes());
        var output = new DataOutputStream(bounded);
        var pending = checkpoint.pendingBestSave();
        var bestVersion = checkpoint.bestDestinationVersion();
        int variant = checkpoint.publishedBest() ? PUBLISHED_BEST : pending.isPresent() ? PENDING_BEST
                : bestVersion.isPresent() ? KNOWN_BEST_DESTINATION : COMPLETE;
        output.writeInt(variant);
        writeMetadata(output, checkpoint, limits);
        var token = variant == PENDING_BEST ? pending.orElseThrow().expectedVersion() : bestVersion;
        if (variant == PENDING_BEST || variant == PUBLISHED_BEST) output.writeBoolean(token.isPresent());
        if (token.isPresent()) output.write(HEX.parseHex(token.orElseThrow()));
        return bounded.count;
    }

    /** Reads one exact section; a failure never consumes bytes beyond the declared length. */
    static RunCheckpoint readFrom(InputStream source, long encodedBytes, ModelArtifact model,
                                  RunCheckpointLimits limits) throws IOException {
        Objects.requireNonNull(source, "source");
        Objects.requireNonNull(model, "model");
        Objects.requireNonNull(limits, "limits");
        if (encodedBytes > limits.maxFileBytes()) throw new IOException("Run section exceeds byte limit");
        if (encodedBytes < Integer.BYTES) throw new IOException("Truncated run section");
        var bounded = new BoundedInput(source, encodedBytes);
        var input = new DataInputStream(bounded);
        int version = input.readInt();
        if (version < COMPLETE || version > KNOWN_BEST_DESTINATION) throw new IOException("Unsupported run section version");
        try {
            var metadata = readMetadata(input, bounded::remaining, limits, FIELD_LAYOUT);
            Optional<String> expected = Optional.empty();
            if (version == KNOWN_BEST_DESTINATION || (version != COMPLETE && readPresent(input))) {
                byte[] digest = new byte[32];
                input.readFully(digest);
                expected = Optional.of(HEX.formatHex(digest));
            }
            var pending = version == PENDING_BEST ? Optional.of(new RunCheckpoint.PendingBestSave(expected))
                    : Optional.<RunCheckpoint.PendingBestSave>empty();
            if (bounded.remaining() != 0) throw new IOException("Run section length mismatch");
            validateProgress(metadata.options(), metadata.source(), metadata.progress(), metadata.metrics(),
                    metadata.validationSource());
            return metadata.attach(model, pending, version == PUBLISHED_BEST,
                    version == PENDING_BEST ? Optional.empty() : expected);
        } catch (IllegalArgumentException | ArithmeticException failure) {
            throw new IOException("Invalid run section metadata", failure);
        }
    }

    private static void validateProgress(RunOptions options, BatchSourceState source, RunProgress progress,
                                         RunMetrics metrics, Optional<BatchSourceState> validationSource) throws IOException {
        try {
            RunValidation.validateSectionProgress(options, source, progress, metrics, validationSource.orElse(null));
        } catch (IllegalArgumentException | ArithmeticException failure) {
            throw new IOException("Invalid run section progress", failure);
        }
    }

    static void writeMetadata(DataOutputStream output, RunCheckpoint checkpoint, RunCheckpointLimits limits) throws IOException {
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
        var configuration = checkpoint.configuration();
        budget.elements(configuration.size());
        output.writeInt(configuration.size());
        if (!configuration.isEmpty()) {
            for (var entry : new TreeMap<>(configuration).entrySet()) {
                writeString(output, entry.getKey(), limits, budget);
                writeString(output, entry.getValue(), limits, budget);
            }
        }
        budget.elements(checkpoint.metrics().lossHistory().size());
        output.writeInt(checkpoint.metrics().lossHistory().size());
        for (var point : checkpoint.metrics().lossHistory()) {
            output.writeLong(point.epoch());
            output.writeBoolean(point.training().isPresent());
            if (point.training().isPresent()) output.writeLong(Double.doubleToRawLongBits(point.training().getAsDouble()));
            output.writeBoolean(point.validation().isPresent());
            if (point.validation().isPresent()) output.writeLong(Double.doubleToRawLongBits(point.validation().getAsDouble()));
        }
    }

    /** Field layout versions are those of SYNAPRUN, not the standalone section. */
    static Metadata readMetadata(DataInputStream input, LongSupplier remaining,
                                 RunCheckpointLimits limits, int version) throws IOException {
        var options = new RunOptions(input.readLong());
        var budget = new MetadataBudget(limits);
        var source = readSource(input, remaining, limits, budget);
        long batches = input.readLong();
        long examples = input.readLong();
        long nanos = input.readLong();
        OptionalDouble loss = readOptionalDouble(input);
        var progress = new RunProgress(batches, examples, nanos, loss,
                Double.longBitsToDouble(input.readLong()), input.readLong());
        if (version == 1) {
            return new Metadata(options, source, progress, RunMetrics.trainingOnly(), Optional.empty(), Map.of());
        }
        RunStage stage = switch (input.readUnsignedByte()) {
            case 0 -> RunStage.TRAINING;
            case 1 -> RunStage.VALIDATION;
            default -> throw new IOException("Unknown run stage");
        };
        var training = readMetricProgress(input, remaining, limits, budget);
        var validation = readValidation(input, remaining, limits, budget);
        var last = readLastEpoch(input, remaining, limits, budget);
        Optional<BatchSourceState> validationSource = readPresent(input)
                ? Optional.of(readSource(input, remaining, limits, budget)) : Optional.empty();
        Optional<MonitorState> monitor = Optional.empty();
        if (version >= 3 && readPresent(input)) {
            String metric = readString(input, limits, remaining.getAsLong(), budget);
            MetricDirection direction = switch (input.readUnsignedByte()) {
                case 0 -> MetricDirection.MIN;
                case 1 -> MetricDirection.MAX;
                default -> throw new IOException("Unknown monitor direction");
            };
            double delta = Double.longBitsToDouble(input.readLong());
            OptionalLong patience = readPresent(input) ? OptionalLong.of(input.readLong()) : OptionalLong.empty();
            Optional<Path> best = Optional.empty();
            if (readPresent(input)) {
                Path target = Path.of(readString(input, limits, remaining.getAsLong(), budget));
                if (!target.isAbsolute()) throw new IOException("Monitor checkpoint path must be absolute");
                best = Optional.of(target);
            }
            var policy = new ValidationMonitor(metric, direction, delta, patience, best);
            monitor = Optional.of(readHistory(input));
            options = options.monitor(policy);
        }
        Optional<LearningRateState> learningRate = Optional.empty();
        Optional<PlateauState> plateau = Optional.empty();
        if (version >= 4) {
            learningRate = readPresent(input)
                    ? Optional.of(new LearningRateState(input.readLong(),
                    Double.longBitsToDouble(input.readLong()), Double.longBitsToDouble(input.readLong())))
                    : Optional.empty();
            if (readPresent(input)) {
                String metric = readString(input, limits, remaining.getAsLong(), budget);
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
        }
        Optional<AccumulationState> accumulation = Optional.empty();
        if (version >= 5) {
            options = options.accumulationSteps(input.readInt());
            accumulation = readPresent(input)
                    ? Optional.of(new AccumulationState(input.readLong(), input.readLong())) : Optional.empty();
        }
        Map<String, String> configuration = Map.of();
        if (version >= 6) {
            int count = input.readInt();
            budget.elements(count);
            if (count > 4096) throw new IOException("Run configuration exceeds entry limit");
            if (count != 0) configuration = new LinkedHashMap<>();
            for (int i = 0; i < count; i++) {
                String key = readString(input, limits, remaining.getAsLong(), budget);
                String value = readString(input, limits, remaining.getAsLong(), budget);
                if (key.isBlank() || configuration.putIfAbsent(key, value) != null)
                    throw new IOException("Invalid or duplicate run configuration key");
            }
        }
        List<LossPoint> history;
        if (version >= 7) {
            int count = input.readInt();
            budget.elements(count);
            if (count > RunMetrics.MAX_LOSS_HISTORY) throw new IOException("Loss history exceeds entry limit");
            history = new ArrayList<>(count);
            for (int i = 0; i < count; i++) history.add(new LossPoint(input.readLong(),
                    readPresent(input) ? OptionalDouble.of(input.readDouble()) : OptionalDouble.empty(),
                    readPresent(input) ? OptionalDouble.of(input.readDouble()) : OptionalDouble.empty()));
        } else {
            history = last.stream().map(LossPoint::from).toList();
        }
        var metrics = new RunMetrics(stage, training, validation, last, monitor, learningRate, plateau, accumulation, history);
        return new Metadata(options, source, progress, metrics, validationSource, configuration);
    }

    record Metadata(RunOptions options, BatchSourceState source, RunProgress progress, RunMetrics metrics,
                    Optional<BatchSourceState> validationSource, Map<String, String> configuration) {
        RunCheckpoint attach(ModelArtifact model) {
            return attach(model, Optional.empty(), false, Optional.empty());
        }

        RunCheckpoint attach(ModelArtifact model, Optional<RunCheckpoint.PendingBestSave> pending,
                             boolean publishedBest, Optional<String> bestDestinationVersion) {
            return new RunCheckpoint(model, options, source, progress, metrics, validationSource, configuration,
                    Optional.empty(), pending, Optional.empty(), publishedBest, bestDestinationVersion);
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

    private static BatchSourceState readSource(DataInputStream input, LongSupplier remaining,
                                               RunCheckpointLimits limits, MetadataBudget budget) throws IOException {
        String kind = readString(input, limits, remaining.getAsLong(), budget);
        String identity = readString(input, limits, remaining.getAsLong(), budget);
        long epoch = input.readLong(), position = input.readLong();
        int length = input.readInt();
        if (length < 0 || length > limits.maxSourceStateBytes() || length > remaining.getAsLong()) {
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

    private static Optional<ValidationProgress> readValidation(DataInputStream input, LongSupplier remaining,
                                                               RunCheckpointLimits limits, MetadataBudget budget) throws IOException {
        if (!readPresent(input)) return Optional.empty();
        long position = input.readLong(), batches = input.readLong(), examples = input.readLong();
        long completed = input.readLong(), nanos = input.readLong();
        return Optional.of(new ValidationProgress(position, batches, examples, completed, nanos,
                readMetricProgress(input, remaining, limits, budget)));
    }

    private static Optional<EpochMetrics> readLastEpoch(DataInputStream input, LongSupplier remaining,
                                                         RunCheckpointLimits limits, MetadataBudget budget) throws IOException {
        if (!readPresent(input)) return Optional.empty();
        long epoch = input.readLong();
        var training = readMetricProgress(input, remaining, limits, budget);
        Optional<MetricProgress> validation = readPresent(input)
                ? Optional.of(readMetricProgress(input, remaining, limits, budget)) : Optional.empty();
        return Optional.of(new EpochMetrics(epoch, training, validation, readOptionalDouble(input)));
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

    private static MetricProgress readMetricProgress(DataInputStream input, LongSupplier remaining,
                                                     RunCheckpointLimits limits, MetadataBudget budget) throws IOException {
        long batches = input.readLong();
        int count = input.readInt();
        budget.elements(count);
        if (count > remaining.getAsLong() / 21) throw new IOException("Truncated metric collection");
        var totals = new ArrayList<MetricTotal>(count);
        for (int i = 0; i < count; i++) {
            totals.add(new MetricTotal(readString(input, limits, remaining.getAsLong(), budget),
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

    /** Metadata uses the configured aggregate element and UTF-8 ceilings, not the model reader's remaining budget. */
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

    static final class LimitedOutput extends FilterOutputStream {
        private final long maximum;
        private long count;

        LimitedOutput(OutputStream output, long maximum) { super(output); this.maximum = maximum; }

        @Override public void write(int value) throws IOException {
            reserve(1);
            out.write(value);
            count++;
        }

        @Override public void write(byte[] bytes, int offset, int length) throws IOException {
            Objects.checkFromIndexSize(offset, length, bytes.length);
            reserve(length);
            out.write(bytes, offset, length);
            count += length;
        }

        private void reserve(int length) throws IOException {
            if (length > maximum - count) throw new IOException("Run checkpoint exceeds file limit");
        }
    }

    static final class BoundedInput extends InputStream {
        private final InputStream source;
        private long remaining;

        BoundedInput(InputStream source, long remaining) {
            this.source = source;
            this.remaining = remaining;
        }

        long remaining() { return remaining; }

        @Override public int read() throws IOException {
            if (remaining == 0) return -1;
            int value = source.read();
            if (value >= 0) remaining--;
            return value;
        }

        @Override public int read(byte[] bytes, int offset, int length) throws IOException {
            Objects.checkFromIndexSize(offset, length, bytes.length);
            if (length == 0) return 0;
            if (remaining == 0) return -1;
            int actual = source.read(bytes, offset, (int) Math.min(length, remaining));
            if (actual > 0) remaining -= actual;
            return actual;
        }
    }
}
