package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.training.TrainingStep;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.security.DigestInputStream;
import java.security.DigestOutputStream;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.function.LongSupplier;

/** Sectioned phase selection and framing, independent of the checkpoint and run payload. */
public final class ProgramSections {
    private static final int SOURCE = 1;
    private static final int INFERENCE = 2;
    private static final int TRAINING = 4;
    private static final int EVALUATION = 8;
    private static final int STATEFUL = 16;
    private static final int SECTION_MASK = SOURCE | INFERENCE | TRAINING | EVALUATION | STATEFUL;
    private static final int DIGEST_BYTES = 32;
    private static final byte[] MISSING_RECEIPT = new byte[DIGEST_BYTES];
    private static final HexFormat HEX = HexFormat.of();

    public record SourceData(StatefulGraph computation, PrecisionPolicy precision, List<Model.DataInput> inputs,
                             List<String> outputs, OptionalInt modeInputIndex, Map<String, Model.StateSlot> slots) {
        SourceData(Model.Source source) {
            this(source.computation(), source.precision(), source.inputs(), source.outputNames(),
                    source.modeInputIndex(), source.stateSlots());
        }

        Model.Source source(ModelStructure structure) {
            return new Model.Source(computation, structure, precision, inputs, outputs, modeInputIndex, slots);
        }
    }

    public record Inference(Optional<StatefulGraph> tensor, Optional<StructuredGraph> structured,
                            Map<Dimension, Long> dimensions, List<ModelProgram.InputDefault> defaults) {}
    public record Training(TrainingStep step, Map<Dimension, Long> dimensions) {}
    public record Evaluation(EvaluationProgram step, Map<Dimension, Long> dimensions) {}
    public record DescriptionsV24(Optional<ModelStructure> authoredStructure, Optional<ModelMetadata> metadata,
                                  Optional<GraphAnnotations> annotations, Optional<ModelProgram.PortNames> ports,
                                  Map<Dimension, Long> declaredDimensions, Optional<PrecisionPolicy> capturedPrecision) {}

    /** Frozen V22 description layout; its record name participates in the wire fingerprint. */
    public record Descriptions(Optional<ModelStructure> authoredStructure, Optional<ModelStructure> legacyStructure,
                               Optional<ModelMetadata> metadata, Optional<GraphAnnotations> annotations,
                               Optional<ModelProgram.PortNames> ports, Map<Dimension, Long> declaredDimensions) {
        DescriptionsV24 current() {
            return new DescriptionsV24(authoredStructure, metadata, annotations, ports, declaredDimensions, Optional.empty());
        }
    }
    public record Values(Map<String, StoredValue> stored) {}

    private record Selection(SourceData source, Inference inference, Training training, Evaluation evaluation,
                             List<String> trainingOrder) {
        Selection(ModelProgram program, Model.Source source) {
            this(program, source, program.dimensions());
        }

        Selection(ModelProgram program, Model.Source source, Map<Dimension, Long> dimensions) {
            this(source == null ? null : new SourceData(source),
                    new Inference(program.tensorInference(), program.structuredInference(), dimensions, program.inputDefaults()),
                    program.training().map(step -> new Training(step, dimensions)).orElse(null),
                    program.evaluation().map(step -> new Evaluation(step, dimensions)).orElse(null),
                    source != null && program.training().isPresent() ? noncanonicalOrder(source) : List.of());
        }
    }

    // Keep the exact admitted bytes while the selected receipt instance is in use, even if a
    // metadata-only wrapper changes the surrounding artifact. A different selection cannot reuse them.
    private record Cached(Selection selection, Captured source, Captured inference, Captured training,
                          Captured evaluation, List<ExpressionDimension> extents, int inferenceExtentCount) {}
    private static final WeakIdentityMap<ModelProgram.PhaseOrigins, Cached> CACHE = new WeakIdentityMap<>();

    private ProgramSections() {}

    static ModelProgram.PhaseOrigins phaseOrigins(ModelProgram program, Model.Source source) throws IOException {
        var selection = new Selection(program, Objects.requireNonNull(source, "source"));
        // Loaded phases can have valid reference layouts that a new Java traversal cannot reproduce.
        if (cached(program, selection) != null) return program.phaseOrigins().orElseThrow();
        var writer = new Writer(null, ArtifactLimits.defaults());
        byte[] sourceHash = writer.part("source", selection.source(), null, true);
        String inference = receipt("inference", sourceHash, writer.part("inference", selection.inference(), null, true));
        return new ModelProgram.PhaseOrigins(inference,
                optionalReceipt("training", trainingSourceHash(sourceHash, selection.trainingOrder()),
                        writer.part("training", selection.training(), null, true)),
                optionalReceipt("evaluation", sourceHash, writer.part("evaluation", selection.evaluation(), null, true)));
    }

    static void retainInferenceOrigins(ModelProgram original, ModelProgram projected) {
        var originalSelection = new Selection(original, original.source().orElseThrow());
        var cache = cached(original, originalSelection);
        if (cache == null) return;
        var selection = new Selection(projected, projected.source().orElseThrow());
        if (!sameSource(originalSelection.source(), selection.source())
                || !sameInference(originalSelection.inference(), selection.inference())
                || selection.training() != null || selection.evaluation() != null
                || !original.phaseOrigins().orElseThrow().inference().equals(projected.phaseOrigins().orElseThrow().inference()))
            throw new IllegalArgumentException("Inference projection changed the selected source or inference phase");
        remember(projected.phaseOrigins().orElseThrow(), new Cached(selection, cache.source(), cache.inference(), null,
                null, List.copyOf(cache.extents().subList(0, cache.inferenceExtentCount())), cache.inferenceExtentCount()));
    }

    public static void write(DataOutputStream out, ModelProgram program, Map<String, StoredValue> values,
                             ArtifactLimits limits) throws IOException {
        var selection = new Selection(program, program.source().orElse(null));
        var origins = program.phaseOrigins().orElse(null);
        out.writeByte(INFERENCE | (selection.source() == null ? 0 : SOURCE)
                | (selection.training() == null ? 0 : TRAINING) | (selection.evaluation() == null ? 0 : EVALUATION)
                | (program.statefulTraining().isEmpty() ? 0 : STATEFUL));
        if (origins != null) {
            out.write(HEX.parseHex(origins.inference()));
            out.write(origins.training().map(HEX::parseHex).orElse(MISSING_RECEIPT));
            out.write(origins.evaluation().map(HEX::parseHex).orElse(MISSING_RECEIPT));
        }
        var writer = new Writer(out, limits);
        var cache = cached(program, selection);
        boolean verify = origins != null;
        byte[] sourceHash = writer.part("source", selection.source(), cache == null ? null : cache.source(), verify);
        byte[] inferenceHash = writer.part("inference", selection.inference(), cache == null ? null : cache.inference(), verify);
        if (verify) verify("inference", origins.inference(), sourceHash, inferenceHash);
        byte[] trainingHash = writer.part("training", selection.training(), cache == null ? null : cache.training(), verify);
        if (trainingHash != null) verify("training", origins.training().orElseThrow(),
                trainingSourceHash(sourceHash, selection.trainingOrder()), trainingHash);
        byte[] evaluationHash = writer.part("evaluation", selection.evaluation(), cache == null ? null : cache.evaluation(), verify);
        if (evaluationHash != null) verify("evaluation", origins.evaluation().orElseThrow(), sourceHash, evaluationHash);
        if (cache != null) writer.extents = new ProgramCodec.Extents(cache.extents());
        writer.part("stateful training", program.statefulTraining().orElse(null), null, false);
        var policy = !verify && program.tensorInference().isPresent() ? CapturedPrecision.read(program) : Optional.<PrecisionPolicy>empty();
        writer.part("descriptions", new DescriptionsV24(program.source().map(Model.Source::structure),
                program.metadata(), program.annotations(), program.portNames(), program.dimensions(), policy), null, false);
        writer.part("stored values", new Values(values), null, false);
    }

    public static final class Decoded {
        private final ModelProgram program;
        private final Map<String, StoredValue> values;
        private final Optional<ModelStructure> hierarchy;
        private final Cached cache;
        private final Optional<PrecisionPolicy> capturedPrecision;

        private Decoded(ModelProgram program, Map<String, StoredValue> values, Optional<ModelStructure> hierarchy,
                        Cached cache, Optional<PrecisionPolicy> capturedPrecision) {
            this.program = program;
            this.values = values;
            this.hierarchy = hierarchy;
            this.cache = cache;
            this.capturedPrecision = capturedPrecision;
        }

        public ModelProgram program() { return program; }
        public Map<String, StoredValue> values() { return values; }
        public Optional<ModelStructure> hierarchy() { return hierarchy; }

        public void retainAdmittedDetails() {
            if (cache != null) remember(program.phaseOrigins().orElseThrow(), cache);
            CapturedPrecision.retain(program, capturedPrecision);
        }
    }

    public static Decoded read(DataInputStream in, LongSupplier remaining, ArtifactLimits limits, int version) throws IOException {
        int flags = in.readUnsignedByte();
        if ((flags & ~SECTION_MASK) != 0) throw new IOException("Unknown program section selection");
        if ((flags & INFERENCE) == 0) throw new IOException("Missing inference declaration");
        boolean authored = (flags & SOURCE) != 0;
        var origins = authored ? new ModelProgram.PhaseOrigins(readReceipt(in, "inference", true).orElseThrow(),
                readReceipt(in, "training", (flags & TRAINING) != 0),
                readReceipt(in, "evaluation", (flags & EVALUATION) != 0)) : null;
        var reader = new Reader(in, remaining, limits, version);
        var source = reader.part("source", SourceData.class, authored, authored);
        var inference = reader.part("inference", Inference.class, true, authored);
        if (authored) verify("inference", origins.inference(), source.bytes().hash, inference.bytes().hash);
        int inferenceExtentCount = reader.extents.read.size();
        var training = reader.part("training", Training.class, (flags & TRAINING) != 0, authored);
        var evaluation = reader.part("evaluation", Evaluation.class, (flags & EVALUATION) != 0, authored);
        if (authored && evaluation.data() != null)
            verify("evaluation", origins.evaluation().orElseThrow(), source.bytes().hash, evaluation.bytes().hash);
        int originExtents = reader.extents.read.size();
        var stateful = reader.part("stateful training", StatefulTraining.class, (flags & STATEFUL) != 0, false).data();
        Optional<ModelStructure> legacyStructure;
        DescriptionsV24 descriptions;
        if (version == ProgramCodec.SECTIONED_VERSION) {
            var legacy = reader.part("descriptions", Descriptions.class, true, false).data();
            legacyStructure = legacy.legacyStructure();
            if (legacyStructure.isPresent() && legacy.authoredStructure().isPresent())
                throw new IOException("Descriptions cannot contain both authored and historical hierarchies");
            descriptions = legacy.current();
        } else {
            legacyStructure = Optional.empty();
            descriptions = reader.part("descriptions", DescriptionsV24.class, true, false).data();
        }
        var declared = descriptions.declaredDimensions();
        requireDimensions("inference", declared, inference.data().dimensions());
        if (training.data() != null) requireDimensions("training", declared, training.data().dimensions());
        if (evaluation.data() != null) requireDimensions("evaluation", declared, evaluation.data().dimensions());
        if (authored != descriptions.authoredStructure().isPresent())
            throw new IOException("Authored source and hierarchy must both be present or both absent");
        if (descriptions.capturedPrecision().isPresent() && (authored || inference.data().tensor().isEmpty()))
            throw new IOException("A captured precision requires source-free tensor inference");
        Model.Source modelSource = null;
        if (authored) {
            try {
                modelSource = source.data().source(descriptions.authoredStructure().orElseThrow());
            } catch (IllegalArgumentException | NullPointerException failure) {
                throw new IOException("Invalid authored source: " + failure.getMessage(), failure);
            }
        }
        try {
            var program = new ModelProgram(inference.data().tensor(), Optional.ofNullable(training.data()).map(Training::step),
                    declared, Optional.ofNullable(evaluation.data()).map(Evaluation::step),
                    descriptions.ports(), descriptions.metadata(), inference.data().defaults(), descriptions.annotations(),
                    inference.data().structured(), Optional.ofNullable(stateful), Optional.ofNullable(modelSource),
                    Optional.ofNullable(origins));
            Cached cache = null;
            if (authored) {
                var selection = new Selection(program, modelSource);
                if (selection.training() != null) verify("training", origins.training().orElseThrow(),
                        trainingSourceHash(source.bytes().hash, selection.trainingOrder()), training.bytes().hash);
                cache = new Cached(selection, source.bytes(), inference.bytes(), training.bytes(), evaluation.bytes(),
                        List.copyOf(reader.extents.read.subList(0, originExtents)), inferenceExtentCount);
            }
            var values = reader.part("stored values", Values.class, true, false).data();
            return new Decoded(program, values.stored(), legacyStructure, cache, descriptions.capturedPrecision());
        } catch (IllegalArgumentException | NullPointerException failure) {
            throw new IOException("Invalid stored phase selection or program bindings", failure);
        }
    }

    static void writeContinuationFingerprint(OutputStream destination, ModelProgram program, ArtifactLimits limits,
                                             boolean validation) throws IOException {
        var selection = new Selection(program, program.source().orElse(null), Map.of());
        var out = new DataOutputStream(destination);
        var budget = new ProgramCodec.Budget(limits);
        var extents = new ProgramCodec.Extents();
        // Distinct domain, mode, phase presence and origin declarations. The coded objects are
        // self-delimiting and each has a new reference table.
        out.write("synmodel-continuation/v1\0".getBytes(StandardCharsets.US_ASCII));
        out.writeBoolean(validation);
        var origins = program.phaseOrigins().orElse(null);
        if (origins != null) {
            var expected = phaseOrigins(program, program.source().orElseThrow());
            if (!origins.inference().equals(expected.inference())) throw new IOException("Invalid inference phase origin");
            if (!origins.training().equals(expected.training())) throw new IOException("Invalid training phase origin");
            if (validation && !origins.evaluation().equals(expected.evaluation())) throw new IOException("Invalid evaluation phase origin");
        }
        continuationPart(out, selection.source(), budget, extents);
        continuationPart(out, selection.inference(), budget, extents);
        continuationPart(out, selection.training(), budget, extents);
        continuationPart(out, program.statefulTraining().orElse(null), budget, extents);
        continuationPart(out, validation ? selection.evaluation() : null, budget, extents);
        // Declare axes in graph order, including ones only used in training or validation,
        // before writing the unordered set of shared program bindings.
        ProgramCodec.writeContinuationDimensions(out, program.dimensions(), budget, extents);
        out.writeBoolean(origins != null);
        if (origins != null) {
            out.write(HEX.parseHex(origins.inference()));
            writeOptionalReceipt(out, origins.training());
            if (validation) writeOptionalReceipt(out, origins.evaluation());
        }
    }

    private static void continuationPart(DataOutputStream out, Object part, ProgramCodec.Budget budget,
                                         ProgramCodec.Extents extents) throws IOException {
        out.writeBoolean(part != null);
        if (part != null) ProgramCodec.writePart(out, part, part.getClass(), budget, extents,
                part instanceof SourceData, false, true);
    }

    private static void writeOptionalReceipt(DataOutputStream out, Optional<String> value) throws IOException {
        out.writeBoolean(value.isPresent());
        if (value.isPresent()) out.write(HEX.parseHex(value.orElseThrow()));
    }

    private static void requireDimensions(String name, Map<Dimension, Long> declared,
                                          Map<Dimension, Long> stored) throws IOException {
        if (!declared.equals(stored)) throw new IOException("Stored " + name + " phase disagrees with declared dimension bindings");
    }

    private static Optional<String> readReceipt(DataInputStream in, String phase, boolean selected) throws IOException {
        byte[] bytes = in.readNBytes(DIGEST_BYTES);
        if (bytes.length != DIGEST_BYTES) throw new EOFException("Truncated " + phase + " phase origin");
        boolean present = !MessageDigest.isEqual(bytes, MISSING_RECEIPT);
        if (selected != present)
            throw new IOException((selected ? "Missing " : "Undeclared ") + phase + " phase origin");
        return present ? Optional.of(HEX.formatHex(bytes)) : Optional.empty();
    }

    private static List<String> noncanonicalOrder(Model.Source source) {
        var order = source.trainableParameters();
        int i = 0;
        for (var entry : source.computation().schema().entries()) {
            var name = entry.name();
            if (source.stateSlots().get(name).trainable() && !name.equals(order.get(i++))) return order;
        }
        return List.of();
    }

    private static byte[] trainingSourceHash(byte[] source, List<String> order) {
        if (order.isEmpty()) return source;  // Canonical selections retain their existing V22 receipts.
        var digest = sha256();
        digest.update("synmodel-training-order/v1\0".getBytes(StandardCharsets.US_ASCII));
        digest.update(source);
        for (var name : order) {
            // State names cannot contain ASCII NUL, so the ordered list is unambiguous.
            digest.update(name.getBytes(StandardCharsets.UTF_8));
            digest.update((byte) 0);
        }
        return digest.digest();
    }

    private static Optional<String> optionalReceipt(String phase, byte[] source, byte[] hash) {
        return hash == null ? Optional.empty() : Optional.of(receipt(phase, source, hash));
    }

    private static String receipt(String phase, byte[] source, byte[] hash) {
        var digest = sha256();
        digest.update(("synmodel-origin/v1/" + phase + '\0').getBytes(StandardCharsets.US_ASCII));
        digest.update(source);
        return HEX.formatHex(digest.digest(hash));
    }

    private static void verify(String phase, String expected, byte[] source, byte[] actual) throws IOException {
        if (!expected.equals(receipt(phase, source, actual))) throw new IOException("Invalid " + phase + " phase origin");
    }

    private static MessageDigest sha256() {
        try {
            return MessageDigest.getInstance("SHA-256");
        } catch (NoSuchAlgorithmException impossible) {
            throw new AssertionError(impossible);
        }
    }

    private static Cached cached(ModelProgram program, Selection selection) {
        var origins = program.phaseOrigins().orElse(null);
        if (origins == null || selection.source() == null) return null;
        var cached = CACHE.get(origins);
        if (cached == null) return null;
        var stored = cached.selection();
        return sameSource(stored.source(), selection.source())
                && sameInference(stored.inference(), selection.inference())
                && stored.trainingOrder().equals(selection.trainingOrder())
                && (stored.training() == null ? selection.training() == null
                        : selection.training() != null && stored.training().step() == selection.training().step())
                && (stored.evaluation() == null ? selection.evaluation() == null
                        : selection.evaluation() != null && stored.evaluation().step() == selection.evaluation().step())
                ? cached : null;
    }

    private static boolean sameSource(SourceData first, SourceData second) {
        return first.computation() == second.computation() && first.precision() == second.precision()
                && first.inputs().equals(second.inputs()) && first.outputs().equals(second.outputs())
                && first.modeInputIndex().equals(second.modeInputIndex()) && first.slots().equals(second.slots());
    }

    private static boolean sameInference(Inference first, Inference second) {
        return first.tensor().orElse(null) == second.tensor().orElse(null)
                && first.structured().orElse(null) == second.structured().orElse(null)
                && first.dimensions().equals(second.dimensions()) && first.defaults().equals(second.defaults());
    }

    private static void remember(ModelProgram.PhaseOrigins origins, Cached cached) {
        CACHE.put(origins, cached);
    }

    private static final class Writer {
        final DataOutputStream out;
        final ProgramCodec.Budget total;
        ProgramCodec.Extents extents = new ProgramCodec.Extents();

        Writer(DataOutputStream out, ArtifactLimits limits) {
            this.out = out;
            total = new ProgramCodec.Budget(limits);
        }

        byte[] part(String name, Object data, Captured original, boolean hash) throws IOException {
            try {
                if (data == null) {
                    if (out != null) out.writeLong(0);
                    return null;
                }
                if (original != null) {
                    total.add(original.budget);
                    out.writeLong(original.length);
                    original.writeTo(out);
                    return original.hash;
                }
                if (out != null) {
                    var size = new Size();
                    var budget = total.part();
                    ProgramCodec.writePart(size, data, data.getClass(), budget, new ProgramCodec.Extents(extents),
                            data instanceof SourceData, true, false);
                    total.add(budget);
                    out.writeLong(size.count);
                }
                var digest = hash ? sha256() : null;
                var target = out == null ? OutputStream.nullOutputStream() : out;
                ProgramCodec.writePart(hash ? new DigestOutputStream(target, digest) : target, data, data.getClass(),
                        out == null ? total : new ProgramCodec.Budget(total.limits), extents,
                        data instanceof SourceData, false, false);
                return hash ? digest.digest() : null;
            } catch (IOException failure) {
                throw new IOException("Cannot write " + name + " section: " + failure.getMessage(), failure);
            }
        }
    }

    private record Part<T>(T data, Captured bytes) {}

    private static final class Reader {
        final DataInputStream in;
        final LongSupplier remaining;
        final ProgramCodec.Budget total;
        final int version;
        final ProgramCodec.Extents extents = new ProgramCodec.Extents();

        Reader(DataInputStream in, LongSupplier remaining, ArtifactLimits limits, int version) {
            this.in = in;
            this.remaining = remaining;
            this.version = version;
            total = new ProgramCodec.Budget(limits);
        }

        <T> Part<T> part(String name, Class<T> type, boolean expected, boolean cache) throws IOException {
            try {
                if (remaining.getAsLong() < Long.BYTES) throw new EOFException("Truncated section extent");
                long length = in.readLong();
                if (length < 0 || length > remaining.getAsLong()) throw new IOException("Invalid section extent");
                if ((length != 0) != expected) throw new IOException(expected ? "Missing declared section" : "Undeclared section present");
                if (!expected) return new Part<>(null, null);
                var budget = total.part();
                var captured = cache ? new Captured(length, budget) : null;
                InputStream source = in;
                if (captured != null) source = new DigestInputStream(captured.copyFrom(source), captured.digest);
                var data = type.cast(ProgramCodec.readPart(source, type, length, budget, extents, type == SourceData.class, version));
                total.add(budget);
                if (captured != null) captured.hash = captured.digest.digest();
                return new Part<>(data, captured);
            } catch (IOException failure) {
                throw new IOException("Invalid " + name + " section: " + failure.getMessage(), failure);
            }
        }
    }

    private static final class Size extends OutputStream {
        long count;
        @Override public void write(int value) { count++; }
        @Override public void write(byte[] bytes, int offset, int length) { count += length; }
    }

    /** Exact verified bytes retained in bounded chunks, allocated only as the parser advances. */
    private static final class Captured {
        private static final int CHUNK_BYTES = 64 * 1024;
        final long length;
        final ProgramCodec.Budget budget;
        final MessageDigest digest = sha256();
        final List<byte[]> chunks = new ArrayList<>();
        byte[] hash;
        long count;
        byte[] tail;
        int offset;

        Captured(long length, ProgramCodec.Budget budget) {
            this.length = length;
            this.budget = budget;
        }

        InputStream copyFrom(InputStream source) {
            return new FilterInputStream(source) {
                @Override public int read() throws IOException {
                    int value = in.read();
                    if (value >= 0) {
                        reserve();
                        tail[offset++] = (byte) value;
                        count++;
                    }
                    return value;
                }
                @Override public int read(byte[] bytes, int start, int len) throws IOException {
                    int read = in.read(bytes, start, len);
                    for (int added = 0; added < read; ) {
                        reserve();
                        int n = Math.min(tail.length - offset, read - added);
                        System.arraycopy(bytes, start + added, tail, offset, n);
                        offset += n;
                        count += n;
                        added += n;
                    }
                    return read;
                }
            };
        }

        void reserve() {
            if (tail == null || offset == tail.length) {
                tail = new byte[(int) Math.min(CHUNK_BYTES, length - count)];
                chunks.add(tail);
                offset = 0;
            }
        }

        void writeTo(OutputStream out) throws IOException {
            for (byte[] chunk : chunks) out.write(chunk);
        }
    }
}
