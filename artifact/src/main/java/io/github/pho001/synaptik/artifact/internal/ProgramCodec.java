package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.GraphAnnotations;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.artifact.StoredValue;
import io.github.pho001.synaptik.artifact.StructuredGraph;
import io.github.pho001.synaptik.artifact.internal.WireTypes.ProgramRoot;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.*;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.*;
import io.github.pho001.synaptik.training.TrainingStep;
import java.io.*;
import java.lang.foreign.MemorySegment;
import java.lang.reflect.*;
import java.nio.ByteBuffer;
import java.nio.charset.CharacterCodingException;
import java.nio.charset.CodingErrorAction;
import java.nio.charset.StandardCharsets;
import java.util.*;

/** Self-delimiting, closed-vocabulary logical program encoding. Streams remain borrowed. */
public final class ProgramCodec {
    public static final int UNNAMED_VERSION = 5;
    public static final int NAMED_VERSION = 6;
    public static final int METADATA_VERSION = 7;
    public static final int INPUT_DEFAULTS_VERSION = 8;
    public static final int ANNOTATIONS_VERSION = 9;
    public static final int STRUCTURED_VERSION = 10;
    public static final int STATEFUL_TRAINING_VERSION = 11;
    public static final int VALUE_TRAINING_VERSION = 12;
    public static final int STORED_VALUES_VERSION = 13;
    public static final int PHASE_SHAPES_VERSION = 14;
    public static final int QUANTIZATION_ANNOTATIONS_VERSION = 15;
    public static final int PACKED_TAPE_VERSION = 16;
    public static final int STATE_ONLY_KERNEL_VERSION = 17;
    public static final int RUNTIME_GRID_SAMPLE_VERSION = 18;
    public static final int RUNTIME_GRID_SAMPLE_VJP_VERSION = 19;
    public static final int FOURIER_VERSION = 20;
    public static final int ALIASED_PUBLICATIONS_VERSION = 21;
    public static final int SECTIONED_VERSION = 22;
    public static final int DOCUMENT_VERSION = 24;
    private static final int REFERENCE = 0;
    private static final int DEFINITION = 1;
    /** Reserved only in the Shape payload, where older programs always use a dimension-list value. */
    private static final int UNRANKED_SHAPE_DIMENSIONS = 2;
    /** Reserved for omitted endpoints in EncodedCast only; its four-byte payload is zero. */
    private static final int ABSENT_CAST_ENDPOINT = 3;
    private static final Object PENDING = new Object();
    private enum Encoding { WIRE, PROFILE, HISTORICAL_PROFILE, CONTINUATION }
    private record FieldTypes(List<Dimension> dimensions, Map<Dimension, Long> terms,
                              List<StateEntry> entries, Optional<Dimension> maximum,
                              Map<String, StoredValue> storedValues) {}
    private static final Type DIMENSIONS = FieldTypes.class.getRecordComponents()[0].getGenericType();
    private static final Type TERMS = FieldTypes.class.getRecordComponents()[1].getGenericType();
    private static final Type ENTRIES = FieldTypes.class.getRecordComponents()[2].getGenericType();
    private static final Type MAXIMUM = FieldTypes.class.getRecordComponents()[3].getGenericType();
    private static final Type STORED_VALUES = FieldTypes.class.getRecordComponents()[4].getGenericType();

    private ProgramCodec() {}

    static ModelProgram.PhaseOrigins phaseOrigins(ModelProgram program, Model.Source source) {
        try {
            return ProgramSections.phaseOrigins(program, source);
        } catch (IOException failure) {
            throw new UncheckedIOException(failure);
        }
    }

    public static void requirePhaseOrigins(ModelProgram program) {
        if (!program.phaseOrigins().orElseThrow().equals(phaseOrigins(program, program.source().orElseThrow())))
            throw new IllegalArgumentException("Authored phase origins differ from the selected phases");
    }

    public static ModelProgram selectInferenceAbi(ModelProgram original, Map<Dimension, Long> bindings,
                                                   List<ModelProgram.InputDefault> defaults) {
        var source = original.source();
        if (source.isPresent()) requirePhaseOrigins(original);
        var selected = new ModelProgram(original.tensorInference(), original.training(), bindings, original.evaluation(),
                original.portNames(), original.metadata(), defaults, original.annotations(),
                original.structuredInference(), original.statefulTraining(), source, original.phaseOrigins());
        if (source.isEmpty()) return selected;
        return new ModelProgram(selected.tensorInference(), selected.training(), selected.dimensions(), selected.evaluation(),
                selected.portNames(), selected.metadata(), selected.inputDefaults(), selected.annotations(),
                selected.structuredInference(), selected.statefulTraining(), source,
                Optional.of(phaseOrigins(selected, source.orElseThrow())));
    }

    public static void retainInferenceOrigins(ModelProgram original, ModelProgram projected) {
        ProgramSections.retainInferenceOrigins(original, projected);
    }

    /** Writes the selected execution contract, not the presentation metadata of a document. */
    public static void writeContinuationFingerprint(OutputStream destination, ModelProgram program,
                                                     ArtifactLimits limits, boolean validation) throws IOException {
        ProgramSections.writeContinuationFingerprint(destination, program, limits, validation);
    }

    static void writePart(OutputStream stream, Object part, Type type, Budget budget, Extents extents,
                          boolean authored, boolean measure, boolean continuation) throws IOException {
        writePart(stream, part, type, budget, extents, authored, measure,
                continuation ? Encoding.CONTINUATION : Encoding.WIRE);
    }

    private static void writePart(OutputStream stream, Object part, Type type, Budget budget, Extents extents,
                                  boolean authored, boolean measure, Encoding encoding) throws IOException {
        encode(stream, part, type, budget, DOCUMENT_VERSION, true, extents, authored, measure, encoding, null);
    }

    static Object readPart(InputStream stream, Class<?> type, long bytes, Budget budget, Extents extents,
                           boolean authored, int version) throws IOException {
        try {
            var decoder = new Decoder(stream, budget, bytes, version, extents, authored);
            var part = decoder.value(type, 0);
            if (decoder.bytes.remaining != 0) throw new IOException("Trailing bytes in section");
            return part;
        } catch (ReflectiveOperationException | RuntimeException exception) {
            throw new IOException("Invalid logical program", exception);
        } catch (StackOverflowError exception) {
            throw new IOException("Logical program nesting exceeds available stack", exception);
        }
    }

    /** Unnamed dimensions have identity across independently encoded sections. */
    static final class Extents {
        final Map<DimensionExpression.Unknown, Integer> written = new IdentityHashMap<>();
        final List<ExpressionDimension> read = new ArrayList<>();

        Extents() {}

        Extents(List<ExpressionDimension> known) {
            for (var dimension : known) written.put((DimensionExpression.Unknown) dimension.expression(), written.size());
        }

        Extents(Extents known) { written.putAll(known.written); }

        int id(DimensionExpression.Unknown unknown) {
            return written.computeIfAbsent(unknown, ignored -> written.size());
        }

        Dimension resolve(int id, long minimum, Optional<Dimension> maximum) throws IOException {
            if (id < 0 || id > read.size()) throw new IOException("Invalid unknown dimension ID");
            if (id == read.size()) {
                var dimension = (ExpressionDimension) DimensionExpressions.unknown(minimum, maximum);
                read.add(dimension);
                return dimension;
            }
            var dimension = read.get(id);
            var bounds = (DimensionExpression.Unknown) dimension.expression();
            if (bounds.minimum() != minimum || !bounds.maximum().equals(maximum))
                throw new IOException("Inconsistent unknown dimension bounds");
            return dimension;
        }
    }

    static int version(ModelProgram program) {
        return version(program, true);
    }

    private static int version(ModelProgram program, boolean descriptions) {
        int trainingVersion = Math.max(
                program.tensorInference().map(ProgramCodec::graphVersion).orElse(0),
                program.training().map(t -> Math.max(graphVersion(t.graph()),
                        t.accumulationClear().map(ProgramCodec::graphVersion).orElse(0))).orElse(0));
        trainingVersion = Math.max(trainingVersion, program.evaluation().map(e -> graphVersion(e.graph())).orElse(0));
        if (descriptions) trainingVersion = Math.max(trainingVersion, exportGraphVersion(program.annotations()));
        if (program.statefulTraining().isPresent()) {
            var training = program.statefulTraining().orElseThrow();
            trainingVersion = Math.max(trainingVersion,
                    training.initialValues().isEmpty() ? STATEFUL_TRAINING_VERSION : STORED_VALUES_VERSION);
            for (var algorithm : training.algorithms()) {
                trainingVersion = Math.max(trainingVersion, Math.max(phaseVersion(algorithm.initialization(), descriptions),
                        phaseVersion(algorithm.update(), descriptions)));
            }
        }
        int structured = program.structuredInference().map(graph -> structuredVersion(graph.root(), descriptions)).orElse(0);
        int required = Math.max(structured, trainingVersion);
        if (required != 0) return required;
        if (program.annotations().isPresent()) return ANNOTATIONS_VERSION;
        if (!program.inputDefaults().isEmpty()) return INPUT_DEFAULTS_VERSION;
        if (program.metadata().isPresent()) return METADATA_VERSION;
        return program.portNames().isPresent() ? NAMED_VERSION : UNNAMED_VERSION;
    }

    private static int phaseVersion(Optional<StatefulTraining.Phase> phase, boolean descriptions) {
        return switch (phase.orElse(null)) {
            case StatefulTraining.Step tensor -> {
                int version = graphVersion(tensor.graph());
                if (descriptions) version = Math.max(version, exportGraphVersion(tensor.annotations()));
                if (tensor.dimensions().isPresent() || hasDeferredStateWrites(tensor.graph())
                        || descriptions && (tensor.description().isPresent() || tensor.annotations().isPresent()))
                    version = Math.max(version, PHASE_SHAPES_VERSION);
                yield version;
            }
            case StatefulTraining.ValueStep value ->
                    Math.max(VALUE_TRAINING_VERSION, structuredVersion(value.graph().root(), descriptions));
            case null -> 0;
        };
    }

    private static boolean hasStateWrites(StatefulGraph graph) {
        return graph.bindings().stream().anyMatch(binding -> binding.updateIndex().isPresent());
    }

    private static int exportGraphVersion(Optional<GraphAnnotations> annotations) {
        return annotations.flatMap(GraphAnnotations::exportGraph)
                .map(graph -> Math.max(PHASE_SHAPES_VERSION, graphVersion(graph))).orElse(0);
    }

    private static int graphVersion(StatefulGraph graph) {
        int version = graphVersion(graph.graph().graph());
        return hasAliasedPublications(graph.graph()) ? ALIASED_PUBLICATIONS_VERSION : version;
    }

    private static boolean hasAliasedPublications(CapturedGraph captured) {
        var publications = captured.forwardOutputs();
        var physical = captured.graph().outputs();
        // CapturedGraph guarantees that distinct forward roles form the physical prefix.
        return publications.size() > physical.size() || !physical.subList(0, publications.size()).equals(publications);
    }

    private static int graphVersion(Graph root) {
        int version = 0;
        var graphs = new ArrayDeque<Graph>();
        var seen = Collections.newSetFromMap(new IdentityHashMap<Graph, Boolean>());
        graphs.push(root);
        while (!graphs.isEmpty()) {
            var graph = graphs.pop();
            if (!seen.add(graph)) continue;
            for (var node : graph.nodes()) switch (node.operation()) {
                case GraphOperation.RuntimeLoop loop -> {
                    if (!loop.body().residuals().isEmpty()) version = Math.max(version, PACKED_TAPE_VERSION);
                    graphs.push(loop.body().graph());
                }
                case GraphOperation.RuntimeIf branch -> {
                    graphs.push(branch.whenTrue().graph());
                    graphs.push(branch.whenFalse().graph());
                }
                case GraphOperation.If branch -> {
                    graphs.push(branch.whenTrue().graph());
                    graphs.push(branch.whenFalse().graph());
                }
                case GraphOperation.While loop -> {
                    graphs.push(loop.condition().graph());
                    graphs.push(loop.body().graph());
                }
                case GraphOperation.Scan scan -> graphs.push(scan.body().graph());
                case GraphOperation.Alias ignored -> throw new IllegalArgumentException("Bind authored aliases before writing a program");
                case GraphOperation.Primitive primitive -> {
                    if (primitive.operation() instanceof LinearOperation.Fourier) return FOURIER_VERSION;
                    if (primitive.operation() instanceof Operation.RuntimeGridSampleVjp)
                        version = Math.max(version, RUNTIME_GRID_SAMPLE_VJP_VERSION);
                    if (primitive.operation() instanceof Operation.RuntimeGridSample)
                        version = Math.max(version, RUNTIME_GRID_SAMPLE_VERSION);
                }
            }
        }
        return version;
    }

    private static boolean exportOnly(StructuredGraph.Step step) {
        return step instanceof StructuredGraph.Annotated annotation
                && annotation.operation() instanceof StructuredGraph.Kernel kernel && kernel.outputs().isEmpty()
                && kernel.graph().forwardOutputCount() != 0;
    }

    private static boolean hasDeferredStateWrites(StatefulGraph graph) {
        for (var binding : graph.bindings()) {
            if (binding.updateIndex().isPresent() && !graph.graph().graph().value(graph.graph().forwardOutputs()
                    .get(binding.updateIndex().getAsInt())).descriptor().shape().isFullyStatic()) return true;
        }
        return false;
    }

    private static int structuredVersion(StructuredGraph.Block root, boolean descriptions) {
        int version = STRUCTURED_VERSION;
        var pending = new ArrayDeque<StructuredGraph.Block>();
        var seen = Collections.newSetFromMap(new IdentityHashMap<StructuredGraph.Block, Boolean>());
        pending.push(root);
        while (!pending.isEmpty()) {
            var block = pending.pop();
            if (!seen.add(block)) continue;
            if (descriptions && !block.quantization().isEmpty()) version = Math.max(version, QUANTIZATION_ANNOTATIONS_VERSION);
            if (descriptions && block.description().isPresent()) version = Math.max(version, PHASE_SHAPES_VERSION);
            for (var declared : block.steps()) {
                var step = declared;
                if (declared instanceof StructuredGraph.Annotated annotated) {
                    if (descriptions) version = Math.max(version, exportGraphVersion(Optional.of(annotated.descriptions())));
                    if (exportOnly(annotated)) {
                        if (descriptions) {
                            var kernel = (StructuredGraph.Kernel) annotated.operation();
                            version = Math.max(version, Math.max(PHASE_SHAPES_VERSION, graphVersion(kernel.graph())));
                        }
                        continue;
                    }
                    version = Math.max(version, STATEFUL_TRAINING_VERSION);
                    step = annotated.operation();
                }
                switch (step) {
                    case StructuredGraph.StoredInput ignored -> version = Math.max(version, STORED_VALUES_VERSION);
                    case StructuredGraph.Kernel kernel -> {
                        if (kernel.outputs().isEmpty() && kernel.graph().forwardOutputCount() == 0)
                            version = Math.max(version, STATE_ONLY_KERNEL_VERSION);
                        version = Math.max(version, graphVersion(kernel.graph()));
                        if (hasStateWrites(kernel.graph())) version = Math.max(version, STORED_VALUES_VERSION);
                    }
                    case StructuredGraph.Builtin builtin when builtin.kind() == StructuredGraph.Kind.STATE_VALUE ->
                            version = Math.max(version, VALUE_TRAINING_VERSION);
                    case StructuredGraph.Builtin builtin when builtin.kind() == StructuredGraph.Kind.DEFAULT_INPUT ->
                            version = Math.max(version, STATEFUL_TRAINING_VERSION);
                    case StructuredGraph.ValueOperation op when op.kind() == StructuredGraph.ValueKind.ML_TEXT_ONE_HOT_ENCODER ->
                            version = Math.max(version, STATEFUL_TRAINING_VERSION);
                    case StructuredGraph.ValueOperation op when op.kind() == StructuredGraph.ValueKind.IMAGE_DECODE
                            || op.kind() == StructuredGraph.ValueKind.COMPLEX_COL2IM
                            || op.kind() == StructuredGraph.ValueKind.MAP_PACK
                            || op.kind() == StructuredGraph.ValueKind.MAP_PROJECTION_INDICES
                            || op.kind() == StructuredGraph.ValueKind.MAP_UNPACK_GRADIENT
                            || op.kind() == StructuredGraph.ValueKind.SEQUENCE_PACK
                            || op.kind() == StructuredGraph.ValueKind.SEQUENCE_ADDRESSES
                            || op.kind() == StructuredGraph.ValueKind.SEQUENCE_UNPACK_GRADIENT
                            || op.kind() == StructuredGraph.ValueKind.SEQUENCE_LAYOUT -> {
                        version = Math.max(version, PHASE_SHAPES_VERSION);
                    }
                    case StructuredGraph.If branch -> {
                        pending.push(branch.whenTrue());
                        pending.push(branch.whenFalse());
                    }
                    case StructuredGraph.Loop loop -> pending.push(loop.body());
                    case StructuredGraph.Scan scan -> pending.push(scan.body());
                    case StructuredGraph.SequenceMap map -> pending.push(map.body());
                    default -> { }
                }
            }
        }
        return version;
    }

    static void write(OutputStream stream, ModelProgram program, ArtifactLimits limits) throws IOException {
        writeWithValues(stream, program, null, limits, version(program));
    }

    public static void writeFingerprint(OutputStream stream, ModelProgram program, ArtifactLimits limits) throws IOException {
        // Profile identity follows the logical graph, not whichever immutable Java objects or
        // physical wire reference tables happened to be shared during capture or decoding.
        writePart(stream, ProgramRoot.of(program, Optional.empty()), ProgramRoot.class, new Budget(limits),
                new Extents(), false, false, Encoding.PROFILE);
    }

    /** Only for validating existing version-2 profiles during historical run conversion. */
    public static void writeHistoricalProfile(DataOutputStream stream, ModelProgram program,
                                              Optional<ModelStructure> hierarchy, ArtifactLimits limits) throws IOException {
        Object root;
        Type type = ProgramRoot.class;
        int version = UNNAMED_VERSION;
        if (program.statefulTraining().isPresent()) {
            version = version(program, false);
            // The historical profile stripped explicit aliases; structured programs then filled in
            // their declared names. Reuse the other field objects to keep historical sharing.
            var ports = program.structuredInference().map(graph -> new ModelProgram.PortNames(
                    graph.root().inputs().stream().map(StructuredGraph.Port::name).toList(),
                    graph.root().outputs().stream().map(StructuredGraph.Port::name).toList()));
            root = new ProgramRoot(program.tensorInference(), program.training(), program.dimensions(),
                    program.evaluation(), hierarchy, ports, Optional.empty(), List.of(), Optional.empty(),
                    program.structuredInference(), program.statefulTraining());
        } else if (program.structuredInference().isPresent()) {
            var graph = program.structuredInference().orElseThrow();
            root = graph;
            type = StructuredGraph.class;
            int required = structuredVersion(graph.root(), false);
            version = required >= VALUE_TRAINING_VERSION ? required : STRUCTURED_VERSION;
        } else {
            root = ProgramRoot.of(program, hierarchy);
        }
        stream.writeInt(version);
        encode(stream, root, type, new Budget(limits), version, true, null,
                false, false, Encoding.HISTORICAL_PROFILE, null);
    }

    static void writeContinuationDimensions(OutputStream stream, Map<Dimension, Long> dimensions,
                                            Budget budget, Extents extents) throws IOException {
        writePart(stream, dimensions, TERMS, budget, extents, false, false, Encoding.CONTINUATION);
    }

    static void writeWithValues(OutputStream stream, ModelProgram program, Map<String, StoredValue> values,
                                ArtifactLimits limits, int version) throws IOException {
        Objects.requireNonNull(stream, "stream");
        Objects.requireNonNull(limits, "limits");
        encode(stream, ProgramRoot.of(program, Optional.empty()), ProgramRoot.class, new Budget(limits), version,
                false, null, false, false, Encoding.WIRE, values);
    }

    private static void encode(OutputStream stream, Object root, Type type, Budget budget, int version,
                               boolean canonical, Extents extents, boolean authored, boolean measure,
                               Encoding encoding, Map<String, StoredValue> values) throws IOException {
        try {
            var encoder = new Encoder(stream, budget, version, canonical, extents, authored, measure, encoding);
            encoder.value(root, type, 0);
            if (values != null && version >= STORED_VALUES_VERSION) encoder.value(values, STORED_VALUES, 0);
        } catch (ReflectiveOperationException | RuntimeException exception) {
            throw new IOException("Invalid logical program", exception);
        } catch (StackOverflowError exception) {
            throw new IOException("Logical program nesting exceeds available stack", exception);
        }
    }

    static ModelProgram read(InputStream stream, ArtifactLimits limits, long maximumBytes) throws IOException {
        return read(stream, limits, maximumBytes, UNNAMED_VERSION);
    }

    /** Version selects an explicit historical record layout, never a fingerprint relaxation. */
    static ModelProgram read(InputStream stream, ArtifactLimits limits, long maximumBytes,
                             int version) throws IOException {
        return read(stream, limits, maximumBytes, version, false).program();
    }

    public record DecodedProgram(ModelProgram program, Map<String, StoredValue> storedValues,
                                 Optional<ModelStructure> hierarchy) {}

    public static DecodedProgram readWithValues(InputStream stream, ArtifactLimits limits, long maximumBytes,
                                               int version) throws IOException {
        return read(stream, limits, maximumBytes, version, true);
    }

    private static DecodedProgram read(InputStream stream, ArtifactLimits limits, long maximumBytes,
                                       int version, boolean readValues) throws IOException {
        Objects.requireNonNull(stream, "stream");
        Objects.requireNonNull(limits, "limits");
        if (maximumBytes < 0) throw new IOException("Negative program byte budget");
        if (version < 1 || version > ALIASED_PUBLICATIONS_VERSION) throw new IOException("Unsupported program version");
        try {
            var decoder = new Decoder(stream, limits, maximumBytes, version);
            var root = (ProgramRoot) decoder.value(ProgramRoot.class, 0);
            var program = root.program();
            @SuppressWarnings("unchecked") var values = readValues && version >= STORED_VALUES_VERSION
                    ? (Map<String, StoredValue>) decoder.value(STORED_VALUES, 0) : Map.<String, StoredValue>of();
            return new DecodedProgram(program, values, root.structure());
        } catch (ReflectiveOperationException | RuntimeException exception) {
            throw new IOException("Invalid logical program", exception);
        } catch (StackOverflowError exception) {
            throw new IOException("Logical program nesting exceeds available stack", exception);
        }
    }

    static final class Budget {
        final ArtifactLimits limits;
        long elements;
        long stringBytes;
        int objects;
        int depth;
        int maxString;
        int rank;
        long rawBytes;

        Budget(ArtifactLimits limits) { this.limits = limits; }

        void depth(long depth) throws IOException {
            if (depth > limits.maxDepth()) throw new IOException("Program depth limit exceeded");
            this.depth = Math.max(this.depth, (int) depth);
        }

        void object() throws IOException {
            if (objects >= limits.maxObjects()) throw new IOException("Program object limit exceeded");
            objects++;
        }

        void elements(long count) throws IOException {
            if (count < 0 || count > limits.maxCollectionElements() - elements)
                throw new IOException("Aggregate program collection limit exceeded");
            elements += count;
        }

        void string(int count) throws IOException {
            if (count < 0 || count > limits.maxStringBytes()
                    || count > limits.maxTotalStringBytes() - stringBytes)
                throw new IOException("Program string limit exceeded");
            stringBytes += count;
            maxString = Math.max(maxString, count);
        }

        void rawBytes(long count) throws IOException {
            if (count < 0 || count > limits.stateLimits().maxValueBytes())
                throw new IOException("Stored value byte limit exceeded");
            rawBytes = Math.max(rawBytes, count);
        }

        void rank(int rank) throws IOException {
            if (rank > limits.maxRank()) throw new IOException("Program rank limit exceeded");
            this.rank = Math.max(this.rank, rank);
        }

        Budget part() {
            return new Budget(new ArtifactLimits(limits.maxFileBytes(), limits.maxObjects() - objects,
                    limits.maxCollectionElements() - (int) elements, limits.maxStringBytes(),
                    limits.maxTotalStringBytes() - stringBytes, limits.maxDepth(), limits.maxRank(), limits.stateLimits()));
        }

        void add(Budget part) throws IOException {
            depth(part.depth);
            rank(part.rank);
            rawBytes(part.rawBytes);
            elements(part.elements);
            if (part.objects > limits.maxObjects() - objects) throw new IOException("Program object limit exceeded");
            objects += part.objects;
            if (part.maxString > limits.maxStringBytes() || part.stringBytes > limits.maxTotalStringBytes() - stringBytes)
                throw new IOException("Program string limit exceeded");
            maxString = Math.max(maxString, part.maxString);
            stringBytes += part.stringBytes;
        }
    }

    /** Tracks expanded DAG height too: backward references must not bypass the depth budget. */
    private static final class DepthTracker {
        final Budget budget;
        int[] heights = new int[16];
        DepthTracker(Budget budget) { this.budget = budget; }
        void start(int depth) {
            if (depth >= heights.length) heights = Arrays.copyOf(heights, Math.max(depth + 1, heights.length * 2));
            heights[depth] = 0;
        }
        int finish(int depth) throws IOException {
            int height = heights[depth];
            complete(depth, height);
            return height;
        }
        void complete(int depth, int height) throws IOException {
            budget.depth((long) depth + height);
            if (depth > 0) heights[depth - 1] = Math.max(heights[depth - 1], height + 1);
        }
    }

    private static final class Reference {
        final int id;
        int height = -1;
        Reference(int id) { this.id = id; }
    }

    private static final class Encoder {
        final DataOutputStream out;
        final Budget budget;
        final IdentityHashMap<Object, Reference> references = new IdentityHashMap<>();
        final DepthTracker depths;
        final Set<Integer> schemas = new HashSet<>();
        final TypeChecks checks = new TypeChecks();
        final int version;
        final boolean canonical;
        final Encoding encoding;
        final boolean descriptions;
        final boolean referenceSharing;
        final Extents extents;
        final boolean authored;
        final boolean measure;
        byte[] bytesChunk;

        Encoder(OutputStream stream, Budget budget, int version, boolean canonical, Extents extents,
                boolean authored, boolean measure, Encoding encoding) {
            out = new DataOutputStream(new OutputStream() {
                long remaining = budget.limits.maxFileBytes();
                @Override public void write(int value) throws IOException {
                    if (remaining == 0) throw new IOException("Program byte limit exceeded");
                    stream.write(value);
                    remaining--;
                }
                @Override public void write(byte[] bytes, int offset, int length) throws IOException {
                    if (length > remaining) throw new IOException("Program byte limit exceeded");
                    stream.write(bytes, offset, length);
                    remaining -= length;
                }
            });
            this.budget = budget;
            depths = new DepthTracker(budget);
            this.version = version;
            this.canonical = canonical;
            this.encoding = encoding;
            this.descriptions = encoding == Encoding.WIRE;
            this.referenceSharing = descriptions || encoding == Encoding.HISTORICAL_PROFILE;
            this.extents = extents;
            this.authored = authored;
            this.measure = measure;
        }

        void value(Object value, Type expected, int depth) throws IOException, ReflectiveOperationException {
            if (!descriptions && value instanceof StructuredGraph.Annotated annotated) value = annotated.operation();
            budget.depth(depth);
            requireType(value, expected);
            Reference previous = referenceSharing ? references.get(value) : null;
            if (previous != null) {
                if (previous.height < 0) throw new IOException("Cyclic logical program");
                depths.complete(depth, previous.height);
                checks.validate(value, expected);
                out.writeByte(REFERENCE);
                out.writeInt(previous.id);
                return;
            }
            WireTypes.Entry entry = WireTypes.entry(value);
            if (entry == null) throw new IOException("Unregistered logical program type: " + value.getClass().getName());
            if (value instanceof GraphOperation.Alias && !authored)
                throw new IOException("Alias operation outside authored source");
            if (version < SECTIONED_VERSION && entry.id >= WireTypes.FIRST_DOCUMENT_ID)
                throw new IOException("Sectioned wire type in legacy program");
            // Compiler fingerprints are not readable artifact payloads and keep their own layout policy.
            if (descriptions && version < ALIASED_PUBLICATIONS_VERSION && value instanceof CapturedGraph captured
                    && hasAliasedPublications(captured))
                throw new IOException("Aliased forward publications require model version " + ALIASED_PUBLICATIONS_VERSION);
            if (descriptions && version < FOURIER_VERSION && entry.id == WireTypes.FOURIER_ID)
                throw new IOException("Static Fourier operation requires model version " + FOURIER_VERSION);
            if (descriptions && version < RUNTIME_GRID_SAMPLE_VJP_VERSION && entry.id == WireTypes.RUNTIME_GRID_SAMPLE_VJP_ID)
                throw new IOException("Runtime-rank GridSample VJP requires model version " + RUNTIME_GRID_SAMPLE_VJP_VERSION);
            if (descriptions && version < RUNTIME_GRID_SAMPLE_VERSION && entry.id >= WireTypes.RUNTIME_GRID_SAMPLE_ID)
                throw new IOException("Runtime-rank GridSample requires model version " + RUNTIME_GRID_SAMPLE_VERSION);
            budget.object();
            Reference reference = referenceSharing ? new Reference(references.size()) : null;
            if (reference != null) references.put(value, reference);
            depths.start(depth);
            out.writeByte(DEFINITION);
            out.writeInt(entry.id);
            if (value instanceof TensorDescriptor descriptor) {
                if (schemas.add(entry.id)) out.write(entry.fingerprint);
                Enum<?> dtype = descriptor.encodedDataType().isPresent() ? descriptor.encodedDataType().orElseThrow()
                        : descriptor.narrowInteger().isPresent() ? descriptor.narrowInteger().orElseThrow() : descriptor.dataType();
                value(dtype, Enum.class, depth + 1);
                value(descriptor.shape(), Shape.class, depth + 1);
            } else if (entry.constructor != null) {
                if (schemas.add(entry.id)) out.write(entry.fingerprint(version));
                Type[] types = entry.componentTypes(version);
                for (int i = 0; i < types.length; i++) {
                    // Only the positional ABI is compiled; exclude names, hierarchy, defaults and annotations.
                    if (encoding == Encoding.PROFILE && value instanceof ProgramRoot && i >= 4 && i <= 8) {
                        value(i == 7 ? List.of() : Optional.empty(), types[i], depth + 1);
                        continue;
                    }
                    if ((encoding == Encoding.PROFILE || encoding == Encoding.HISTORICAL_PROFILE)
                            && value instanceof StatefulTraining && i == 3) {
                        value(Map.of(), types[i], depth + 1);
                        continue;
                    }
                    if (!descriptions && value instanceof StructuredGraph.Block block && i == 1
                            && block.steps().stream().anyMatch(ProgramCodec::exportOnly)) {
                        value(block.steps().stream().filter(step -> !exportOnly(step)).toList(), types[i], depth + 1);
                        continue;
                    }
                    if (!descriptions && (value instanceof StructuredGraph.Block && i == 3
                            || value instanceof StatefulTraining.Step && i >= 5)) {
                        value(Optional.empty(), types[i], depth + 1);
                        continue;
                    }
                    if (!referenceSharing && value instanceof StructuredGraph.Block && i == 4) {
                        value(List.of(), types[i], depth + 1);
                        continue;
                    }
                    Object field = value instanceof ProgramRoot root && version < STRUCTURED_VERSION && i == 0
                            ? root.tensorInference().orElseThrow() : entry.accessors[i].invoke(value);
                    if (field == null && value instanceof IndexOperation.EncodedCast && i < 3) {
                        budget.depth(depth + 1);
                        out.writeByte(ABSENT_CAST_ENDPOINT);
                        out.writeInt(0);
                    } else value(field, types[i], depth + 1);
                }
            } else if (value instanceof String text) string(text);
            else if (value instanceof StoredValue.Bytes bytes) rawBytes(bytes);
            else if (value instanceof UUID uuid) {
                out.writeLong(uuid.getMostSignificantBits());
                out.writeLong(uuid.getLeastSignificantBits());
            } else if (value instanceof Boolean flag) out.writeBoolean(flag);
            else if (value instanceof Integer number) out.writeInt(number);
            else if (value instanceof Long number) out.writeLong(number);
            else if (value instanceof Float number) out.writeInt(Float.floatToRawIntBits(number));
            else if (value instanceof Double number) out.writeLong(Double.doubleToRawLongBits(number));
            else if (value instanceof Enum<?> enumeration) string(enumeration.name());
            else if (value instanceof List<?> list) {
                budget.elements(list.size());
                out.writeInt(list.size());
                Type item = argument(expected, 0);
                for (Object element : list) value(element, item, depth + 1);
            } else if (value instanceof Map<?, ?> map) {
                budget.elements(2L * map.size());
                out.writeInt(map.size());
                Type key = argument(expected, 0), item = argument(expected, 1);
                for (var element : entries(map)) {
                    value(element.getKey(), key, depth + 1);
                    value(element.getValue(), item, depth + 1);
                }
            } else if (value instanceof Optional<?> optional) {
                out.writeBoolean(optional.isPresent());
                if (optional.isPresent()) {
                    budget.elements(1);
                    value(optional.orElseThrow(), argument(expected, 0), depth + 1);
                }
            } else if (value instanceof OptionalInt optional) {
                out.writeBoolean(optional.isPresent());
                if (optional.isPresent()) out.writeInt(optional.getAsInt());
            } else if (value instanceof Shape shape) {
                if (shape.isRanked()) {
                    budget.rank(shape.rank());
                    value(shape.dimensions(), DIMENSIONS, depth + 1);
                } else {
                    depths.complete(depth + 1, 0);
                    out.writeByte(UNRANKED_SHAPE_DIMENSIONS);
                }
            } else if (value instanceof StateSchema schema) value(schema.entries(), ENTRIES, depth + 1);
            else if (value instanceof ScalarValue scalar) scalar(scalar, depth);
            else if (value instanceof ExpressionDimension dimension) expression(dimension.expression(), depth);
            else throw new IOException("Unsupported registered wire type");
            int height = depths.finish(depth);
            if (reference != null) reference.height = height;
        }

        private void rawBytes(StoredValue.Bytes value) throws IOException {
            int length = Math.toIntExact(value.size());
            budget.rawBytes(length);
            out.writeInt(length);
            if (length == 0) return;
            int chunkSize = Math.min(64 * 1024, length);
            if (bytesChunk == null || bytesChunk.length < chunkSize) bytesChunk = new byte[chunkSize];
            var data = value.data();
            var target = MemorySegment.ofArray(bytesChunk);
            for (int offset = 0; offset < length; ) {
                int count = Math.min(bytesChunk.length, length - offset);
                if (!measure) MemorySegment.copy(data, offset, target, 0, count);
                out.write(bytesChunk, 0, count);
                offset += count;
            }
        }

        private Collection<? extends Map.Entry<?, ?>> entries(Map<?, ?> map) throws IOException {
            if (!canonical || map.size() < 2) return map.entrySet();
            var sorted = new ArrayList<Map.Entry<?, ?>>(map.entrySet());
            if (sorted.getFirst().getKey() instanceof String) {
                sorted.sort(Comparator.comparing(entry -> (String) entry.getKey()));
            } else if (sorted.getFirst().getKey() instanceof Integer) {
                sorted.sort(Comparator.comparingInt(entry -> (Integer) entry.getKey()));
            } else if (sorted.getFirst().getKey() instanceof Long) {
                sorted.sort(Comparator.comparingLong(entry -> (Long) entry.getKey()));
            } else if (sorted.getFirst().getKey() instanceof NodeId) {
                sorted.sort(Comparator.comparingInt(entry -> ((NodeId) entry.getKey()).value()));
            } else if (sorted.getFirst().getKey() instanceof Dimension) {
                // Dimension maps are bindings or commutative formula terms. Reuse
                // previously visited axis identities to order otherwise equal bounds.
                sorted.sort(Comparator.comparing((Map.Entry<?, ?> entry) -> dimensionKey((Dimension) entry.getKey()))
                        .thenComparingInt(entry -> {
                            var known = references.get(entry.getKey());
                            return known == null ? Integer.MAX_VALUE : known.id;
                        }).thenComparingLong(entry -> (Long) entry.getValue()));
            } else throw new IOException("Unsupported canonical program map key");
            return sorted;
        }

        private String dimensionKey(Dimension dimension) {
            return switch (dimension) {
                case StaticDimension value -> "s" + value.size();
                case DynamicDimension value -> "d" + value.symbol().length() + "/" + value.symbol();
                case ExpressionDimension value -> switch (value.expression()) {
                    case DimensionExpression.LinearCombination form -> "l" + form.offset() + "/" + termKeys(form.coefficients());
                    case DimensionExpression.Product form -> "p" + form.coefficient() + "/" + termKeys(form.factors());
                    case DimensionExpression.FloorDivision form -> "f" + form.divisor() + "/" + dimensionKey(form.dividend());
                    case DimensionExpression.CeilingDivision form -> "c" + form.divisor() + "/" + dimensionKey(form.dividend());
                    case DimensionExpression.ClampedShift form -> "h" + form.offset() + "/" + dimensionKey(form.input());
                    case DimensionExpression.Broadcast form -> broadcastKey(form);
                    case DimensionExpression.ExactQuotient form -> "q" + dimensionPairKey(form.dividend(), form.divisor());
                    case DimensionExpression.EqualityCheck form -> "e" + dimensionPairKey(form.left(), form.right());
                    case DimensionExpression.RangeLength form -> "r" + form.startOffset() + "/" + form.limitOffset()
                            + "/" + form.step() + "/" + dimensionPairKey(form.start(), form.limit());
                    case DimensionExpression.Unknown form -> {
                        // Equal bounds do not make distinct axes interchangeable. Semantic
                        // encodings use positional identity rather than object references.
                        Integer id = referenceSharing ? null : extents.written.get(form);
                        yield "u" + form.minimum() + "/" + (id == null ? "" : id + "/")
                                + form.maximum().map(this::dimensionKey).orElse("");
                    }
                };
            };
        }

        private String broadcastKey(DimensionExpression.Broadcast form) {
            String left = dimensionKey(form.left()), right = dimensionKey(form.right());
            if (left.compareTo(right) > 0) {
                String first = left;
                left = right;
                right = first;
            }
            return "b" + left.length() + "/" + left + right;
        }

        private String dimensionPairKey(Dimension left, Dimension right) {
            String first = dimensionKey(left);
            return first.length() + "/" + first + dimensionKey(right);
        }

        private String termKeys(Map<Dimension, Long> terms) {
            return terms.entrySet().stream().map(entry -> {
                String axis = dimensionKey(entry.getKey());
                var known = references.get(entry.getKey());
                return axis.length() + "/" + axis + "/" + entry.getValue() + "/"
                        + (known == null ? "" : known.id) + ";";
            }).sorted().collect(java.util.stream.Collectors.joining());
        }

        void string(String text) throws IOException {
            // Compute UTF-8 length without allocating first; malformed UTF-16 is never replaced.
            long count = 0;
            for (int i = 0; i < text.length(); i++) {
                char c = text.charAt(i);
                if (c < 0x80) count++;
                else if (c < 0x800) count += 2;
                else if (Character.isHighSurrogate(c)) {
                    if (++i == text.length() || !Character.isLowSurrogate(text.charAt(i)))
                        throw new IOException("Malformed UTF-16 program string");
                    count += 4;
                } else if (Character.isLowSurrogate(c)) throw new IOException("Malformed UTF-16 program string");
                else count += 3;
            }
            if (count > Integer.MAX_VALUE) throw new IOException("Program string is too large");
            budget.string((int) count);
            byte[] bytes = text.getBytes(StandardCharsets.UTF_8);
            out.writeInt(bytes.length);
            out.write(bytes);
        }

        void scalar(ScalarValue scalar, int depth) throws IOException, ReflectiveOperationException {
            value(scalar.dataType(), DataType.class, depth + 1);
            switch (scalar.dataType()) {
                case FLOAT64 -> out.writeLong(Double.doubleToRawLongBits(scalar.float64Value()));
                case FLOAT32 -> out.writeInt(Float.floatToRawIntBits(scalar.float32Value()));
                case BFLOAT16 -> out.writeShort(scalar.bfloat16Bits());
                case FLOAT16 -> out.writeShort(scalar.float16Bits());
                case FLOAT8_E4M3 -> out.writeByte(scalar.float8E4m3Bits());
                case FLOAT8_E5M2 -> out.writeByte(scalar.float8E5m2Bits());
                case INT32 -> out.writeInt(scalar.int32Value());
                case INT64 -> out.writeLong(scalar.int64Value());
                case BOOL -> out.writeBoolean(scalar.booleanValue());
            }
        }

        void expression(DimensionExpression expression, int depth) throws IOException, ReflectiveOperationException {
            switch (expression) {
                case DimensionExpression.LinearCombination linear -> {
                    out.writeByte(1);
                    value(linear.coefficients(), TERMS, depth + 1);
                    out.writeLong(linear.offset());
                }
                case DimensionExpression.Product product -> {
                    out.writeByte(2);
                    value(product.factors(), TERMS, depth + 1);
                    out.writeLong(product.coefficient());
                }
                case DimensionExpression.FloorDivision floor -> {
                    out.writeByte(3);
                    value(floor.dividend(), Dimension.class, depth + 1);
                    out.writeLong(floor.divisor());
                }
                case DimensionExpression.CeilingDivision ceiling -> {
                    out.writeByte(4);
                    value(ceiling.dividend(), Dimension.class, depth + 1);
                    out.writeLong(ceiling.divisor());
                }
                case DimensionExpression.Unknown unknown -> {
                    out.writeByte(5);
                    out.writeLong(unknown.minimum());
                    value(unknown.maximum(), MAXIMUM, depth + 1);
                    if (extents != null) out.writeInt(extents.id(unknown));
                }
                case DimensionExpression.Broadcast broadcast -> {
                    out.writeByte(6);
                    value(broadcast.left(), Dimension.class, depth + 1);
                    value(broadcast.right(), Dimension.class, depth + 1);
                }
                case DimensionExpression.ClampedShift shift -> {
                    out.writeByte(7);
                    value(shift.input(), Dimension.class, depth + 1);
                    out.writeLong(shift.offset());
                }
                case DimensionExpression.ExactQuotient quotient -> {
                    out.writeByte(8);
                    value(quotient.dividend(), Dimension.class, depth + 1);
                    value(quotient.divisor(), Dimension.class, depth + 1);
                }
                case DimensionExpression.EqualityCheck check -> {
                    out.writeByte(9);
                    value(check.left(), Dimension.class, depth + 1);
                    value(check.right(), Dimension.class, depth + 1);
                }
                case DimensionExpression.RangeLength range -> {
                    out.writeByte(10);
                    value(range.start(), Dimension.class, depth + 1);
                    out.writeLong(range.startOffset());
                    value(range.limit(), Dimension.class, depth + 1);
                    out.writeLong(range.limitOffset());
                    out.writeLong(range.step());
                }
            }
        }
    }

    private static final class Decoder {
        final ByteBudgetInput bytes;
        final DataInputStream in;
        final Budget budget;
        final ArrayList<Object> references = new ArrayList<>();
        final ArrayList<Integer> referenceHeights = new ArrayList<>();
        final DepthTracker depths;
        final Set<Integer> schemas = new HashSet<>();
        final TypeChecks checks = new TypeChecks();
        final int version;
        final Extents extents;
        final boolean authored;

        Decoder(InputStream stream, ArtifactLimits limits, long maximumBytes, int version) {
            this(stream, new Budget(limits), maximumBytes, version, null, false);
        }

        Decoder(InputStream stream, Budget budget, long maximumBytes, int version, Extents extents, boolean authored) {
            this.version = version;
            this.extents = extents;
            this.authored = authored;
            bytes = new ByteBudgetInput(stream, Math.min(maximumBytes, budget.limits.maxFileBytes()));
            in = new DataInputStream(bytes);
            this.budget = budget;
            depths = new DepthTracker(budget);
        }

        Object value(Type expected, int depth) throws IOException, ReflectiveOperationException {
            return value(expected, depth, Integer.MAX_VALUE);
        }

        Object value(Type expected, int depth, int maxItems) throws IOException, ReflectiveOperationException {
            return value(expected, depth, maxItems, false);
        }

        Object value(Type expected, int depth, int maxItems, boolean castEndpoint)
                throws IOException, ReflectiveOperationException {
            budget.depth(depth);
            int tag = in.readUnsignedByte();
            if (tag == UNRANKED_SHAPE_DIMENSIONS && expected == DIMENSIONS) {
                depths.complete(depth, 0);
                return Shape.unranked();
            }
            int id = in.readInt();
            if (tag == ABSENT_CAST_ENDPOINT && castEndpoint && id == 0) {
                depths.complete(depth, 0);
                return null;
            }
            if (tag == REFERENCE) {
                if (id < 0 || id >= references.size() || references.get(id) == PENDING)
                    throw new IOException("Forward, pending or invalid program reference");
                Object result = references.get(id);
                depths.complete(depth, referenceHeights.get(id));
                checks.validate(result, expected);
                if (result instanceof List<?> list && list.size() > maxItems)
                    throw new IOException("Program rank limit exceeded");
                return result;
            }
            if (tag != DEFINITION) throw new IOException("Unknown program value tag");
            WireTypes.Entry entry = WireTypes.BY_ID.get(id);
            if (entry == null) throw new IOException("Unknown program wire type: " + id);
            if ((version < SECTIONED_VERSION && entry.id >= WireTypes.FIRST_DOCUMENT_ID)
                    || (version < DOCUMENT_VERSION && entry.id == WireTypes.V24_DESCRIPTIONS_ID))
                throw new IOException("Unknown program wire type for version " + version + ": " + id);
            if (!authored && entry.type == GraphOperation.Alias.class)
                throw new IOException("Alias operation outside authored source");
            if (version < FOURIER_VERSION && entry.id == WireTypes.FOURIER_ID)
                throw new IOException("Static Fourier operation requires model version " + FOURIER_VERSION);
            if (version < RUNTIME_GRID_SAMPLE_VJP_VERSION && entry.id == WireTypes.RUNTIME_GRID_SAMPLE_VJP_ID)
                throw new IOException("Runtime-rank GridSample VJP requires model version " + RUNTIME_GRID_SAMPLE_VJP_VERSION);
            if (version < RUNTIME_GRID_SAMPLE_VERSION && entry.id >= WireTypes.RUNTIME_GRID_SAMPLE_ID)
                throw new IOException("Runtime-rank GridSample requires model version " + RUNTIME_GRID_SAMPLE_VERSION);
            if (version == 1 && entry.id == 45) throw new IOException("Unknown V1 program wire type");
            if (version < 3 && entry.id >= 808) throw new IOException("Unknown legacy program wire type");
            if (version < 4 && entry.id >= 812) throw new IOException("Unknown legacy program wire type");
            if (version < 5 && entry.id >= 817) throw new IOException("Unknown legacy program wire type");
            if (version < NAMED_VERSION && entry.id == 46) throw new IOException("Unknown legacy program wire type");
            if (version < UNNAMED_VERSION && (entry.id == 47 || entry.id == 48))
                throw new IOException("Unknown legacy program wire type");
            if (version < METADATA_VERSION && entry.id == 49) throw new IOException("Unknown legacy program wire type");
            if (version < INPUT_DEFAULTS_VERSION && entry.type == ModelProgram.InputDefault.class)
                throw new IOException("Unknown legacy program wire type");
            if (version < ANNOTATIONS_VERSION && entry.id >= 873) throw new IOException("Unknown legacy program wire type");
            if (version < STRUCTURED_VERSION && entry.id >= WireTypes.STRUCTURED_GRAPH_ID)
                throw new IOException("Unknown legacy program wire type");
            if (version < STATEFUL_TRAINING_VERSION && entry.id >= WireTypes.STATEFUL_TRAINING_ID)
                throw new IOException("Unknown legacy program wire type");
            if (version < VALUE_TRAINING_VERSION && entry.id == WireTypes.VALUE_STEP_ID)
                throw new IOException("Unknown legacy program wire type");
            if (version < STORED_VALUES_VERSION && entry.id >= WireTypes.STORED_INPUT_ID)
                throw new IOException("Unknown legacy program wire type");
            if (version < PHASE_SHAPES_VERSION && entry.type == GraphAnnotations.Region.class)
                throw new IOException("Unknown legacy program wire type");
            if (version < QUANTIZATION_ANNOTATIONS_VERSION && entry.type == GraphAnnotations.Quantization.class)
                throw new IOException("Unknown legacy program wire type");
            requireClass(entry.type, expected);
            budget.object();
            int index = references.size();
            references.add(PENDING);
            referenceHeights.add(-1);
            depths.start(depth);
            Object result;
            if (entry.type == TensorDescriptor.class) {
                if (schemas.add(entry.id)) {
                    bytes.require(entry.fingerprint.length);
                    byte[] fingerprint = new byte[entry.fingerprint.length];
                    in.readFully(fingerprint);
                    if (!Arrays.equals(fingerprint, entry.fingerprint)) throw new IOException("Incompatible record layout");
                }
                bytes.require(10);
                Object dtype = value(Enum.class, depth + 1);
                var shape = (Shape) value(Shape.class, depth + 1);
                result = switch (dtype) {
                    case DataType carrier -> new TensorDescriptor(carrier, shape);
                    case NarrowInteger narrow when version >= UNNAMED_VERSION -> new TensorDescriptor(narrow, shape);
                    case EncodedDataType encoded when version >= UNNAMED_VERSION -> new TensorDescriptor(encoded, shape);
                    default -> throw new IOException("Invalid tensor descriptor format");
                };
            } else if (entry.constructor != null) {
                byte[] layout = entry.fingerprint(version);
                Type[] types = entry.componentTypes(version);
                int fields = types.length;
                if (schemas.add(entry.id)) {
                    bytes.require(layout.length);
                    byte[] fingerprint = new byte[layout.length];
                    in.readFully(fingerprint);
                    if (!Arrays.equals(fingerprint, layout)) throw new IOException("Incompatible record layout");
                }
                bytes.require(5L * fields);
                Object[] arguments = new Object[entry.components.length];
                for (int i = 0; i < fields; i++)
                    arguments[i] = value(types[i], depth + 1, Integer.MAX_VALUE,
                            entry.type == IndexOperation.EncodedCast.class && i < 3);
                if (version < PACKED_TAPE_VERSION && entry.type == GraphOperation.RuntimeLoop.class
                        && !((GraphRegion) arguments[0]).residuals().isEmpty())
                    throw new IOException("Packed runtime loop tape requires model version " + PACKED_TAPE_VERSION);
                if (version < STATE_ONLY_KERNEL_VERSION && entry.type == StructuredGraph.Kernel.class
                        && ((StatefulGraph) arguments[2]).forwardOutputCount() == 0)
                    throw new IOException("State-only tensor kernel requires model version " + STATE_ONLY_KERNEL_VERSION);
                if (entry.type == ProgramRoot.class) {
                    if (version == 1) arguments[3] = Optional.empty();
                    if (version < UNNAMED_VERSION) arguments[4] = Optional.empty();
                    if (version < NAMED_VERSION) arguments[5] = Optional.empty();
                    if (version < METADATA_VERSION) arguments[6] = Optional.empty();
                    if (version < INPUT_DEFAULTS_VERSION) arguments[7] = List.of();
                    if (version < ANNOTATIONS_VERSION) arguments[8] = Optional.empty();
                    if (version < STRUCTURED_VERSION) {
                        arguments[0] = Optional.of(arguments[0]);
                        arguments[9] = Optional.empty();
                    }
                    if (version < STATEFUL_TRAINING_VERSION) arguments[10] = Optional.empty();
                }
                if (version < SECTIONED_VERSION && entry.type == ModelStructure.class) {
                    arguments[3] = Optional.empty();
                    arguments[4] = List.of();
                    arguments[5] = Optional.empty();
                }
                if (version < STORED_VALUES_VERSION) {
                    if (entry.type == StatefulTraining.class) arguments[3] = Map.of();
                    if (entry.type == StructuredGraph.Kernel.class && hasStateWrites((StatefulGraph) arguments[2]))
                        throw new IOException("Legacy structured kernel cannot update state");
                }
                if (version < PHASE_SHAPES_VERSION && entry.type == StatefulTraining.Step.class) {
                    if (hasDeferredStateWrites((StatefulGraph) arguments[0]))
                        throw new IOException("Legacy tensor training cannot change state from a dynamic result");
                    arguments[4] = Optional.empty();
                    arguments[5] = Optional.empty();
                    arguments[6] = Optional.empty();
                }
                if (version < PHASE_SHAPES_VERSION && entry.type == GraphAnnotations.class)
                    arguments[2] = Optional.empty();
                if (version < PHASE_SHAPES_VERSION && entry.type == StructuredGraph.Block.class)
                    arguments[3] = Optional.empty();
                if (version < QUANTIZATION_ANNOTATIONS_VERSION && entry.type == StructuredGraph.Block.class)
                    arguments[4] = List.of();
                if (entry.type == TrainingStep.class) {
                    if (version == 1) arguments[5] = List.of();
                    if (version < 3) arguments[6] = Optional.empty();
                    if (version < 4) {
                        arguments[7] = List.of();
                        arguments[8] = Optional.empty();
                    }
                }
                if (version < 4 && entry.id == 42) {
                    arguments[3] = 0.0;
                    arguments[4] = false;
                }
                result = entry.constructor.newInstance(arguments);
                if (version < ALIASED_PUBLICATIONS_VERSION && result instanceof CapturedGraph captured
                        && hasAliasedPublications(captured))
                    throw new IOException("Aliased forward publications require model version " + ALIASED_PUBLICATIONS_VERSION);
            } else if (entry.type == String.class) result = string();
            else if (entry.type == StoredValue.Bytes.class) result = rawBytes();
            else if (entry.type == UUID.class) result = new UUID(in.readLong(), in.readLong());
            else if (entry.type == Boolean.class) result = bool();
            else if (entry.type == Integer.class) result = in.readInt();
            else if (entry.type == Long.class) result = in.readLong();
            else if (entry.type == Float.class) result = Float.intBitsToFloat(in.readInt());
            else if (entry.type == Double.class) result = Double.longBitsToDouble(in.readLong());
            else if (entry.type.isEnum()) {
                result = entry.enumValues.get(string());
                if (result == null) throw new IOException("Unknown enum name");
                if (version < VALUE_TRAINING_VERSION && result == StructuredGraph.Kind.STATE_VALUE)
                    throw new IOException("Unknown legacy enum name");
                if (version < PHASE_SHAPES_VERSION && (result == StructuredGraph.ValueKind.IMAGE_DECODE
                        || result == StructuredGraph.ValueKind.COMPLEX_COL2IM
                        || result == StructuredGraph.ValueKind.MAP_PACK
                        || result == StructuredGraph.ValueKind.MAP_PROJECTION_INDICES
                        || result == StructuredGraph.ValueKind.MAP_UNPACK_GRADIENT
                        || result == StructuredGraph.ValueKind.SEQUENCE_PACK
                        || result == StructuredGraph.ValueKind.SEQUENCE_ADDRESSES
                        || result == StructuredGraph.ValueKind.SEQUENCE_UNPACK_GRADIENT
                        || result == StructuredGraph.ValueKind.SEQUENCE_LAYOUT))
                    throw new IOException("Unknown legacy enum name");
            } else if (entry.type == List.class) {
                int count = count(1);
                if (count > maxItems) throw new IOException("Program rank limit exceeded");
                var list = new ArrayList<Object>(count);
                Type item = argument(expected, 0);
                for (int i = 0; i < count; i++) list.add(value(item, depth + 1));
                result = List.copyOf(list);
            } else if (entry.type == Map.class) {
                int count = count(2);
                var map = new LinkedHashMap<Object, Object>();
                Type key = argument(expected, 0), item = argument(expected, 1);
                for (int i = 0; i < count; i++) {
                    Object k = value(key, depth + 1), v = value(item, depth + 1);
                    if (map.putIfAbsent(k, v) != null) throw new IOException("Duplicate program map key");
                }
                result = Collections.unmodifiableMap(map);
            } else if (entry.type == Optional.class) {
                boolean present = bool();
                if (present) budget.elements(1);
                result = present ? Optional.of(value(argument(expected, 0), depth + 1)) : Optional.empty();
            } else if (entry.type == OptionalInt.class) result = bool() ? OptionalInt.of(in.readInt()) : OptionalInt.empty();
            else if (entry.type == Shape.class) {
                Object payload = value(DIMENSIONS, depth + 1, budget.limits.maxRank());
                if (payload == Shape.unranked()) result = payload;
                else {
                    @SuppressWarnings("unchecked") var dimensions = (List<Dimension>) payload;
                    budget.rank(dimensions.size());
                    result = Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
                }
            } else if (entry.type == StateSchema.class) {
                @SuppressWarnings("unchecked") var entries = (List<StateEntry>) value(ENTRIES, depth + 1);
                result = new StateSchema(entries);
            } else if (entry.type == ScalarValue.class) result = scalar(depth);
            else if (entry.type == ExpressionDimension.class) result = expression(depth);
            else throw new IOException("Unsupported registered wire type");
            requireType(result, expected);
            references.set(index, result);
            referenceHeights.set(index, depths.finish(depth));
            return result;
        }

        int count(int width) throws IOException {
            int count = in.readInt();
            budget.elements((long) count * width);
            bytes.require(5L * width * count);
            return count;
        }

        boolean bool() throws IOException {
            int value = in.readUnsignedByte();
            if (value > 1) throw new IOException("Noncanonical boolean");
            return value != 0;
        }

        String string() throws IOException {
            int count = in.readInt();
            budget.string(count);
            bytes.require(count);
            byte[] encoded = new byte[count];
            in.readFully(encoded);
            try {
                return StandardCharsets.UTF_8.newDecoder().onMalformedInput(CodingErrorAction.REPORT)
                        .onUnmappableCharacter(CodingErrorAction.REPORT).decode(ByteBuffer.wrap(encoded)).toString();
            } catch (CharacterCodingException exception) {
                throw new IOException("Malformed UTF-8 program string", exception);
            }
        }

        StoredValue.Bytes rawBytes() throws IOException {
            int count = in.readInt();
            budget.rawBytes(count);
            bytes.require(count);
            return StoredValue.Bytes.read(in, count);
        }

        ScalarValue scalar(int depth) throws IOException, ReflectiveOperationException {
            DataType type = (DataType) value(DataType.class, depth + 1);
            return switch (type) {
                case FLOAT64 -> ScalarValue.float64(Double.longBitsToDouble(in.readLong()));
                case FLOAT32 -> ScalarValue.float32(Float.intBitsToFloat(in.readInt()));
                case BFLOAT16 -> ScalarValue.bfloat16Bits(in.readShort());
                case FLOAT16 -> ScalarValue.float16Bits(in.readShort());
                case FLOAT8_E4M3 -> ScalarValue.float8E4m3Bits(in.readByte());
                case FLOAT8_E5M2 -> ScalarValue.float8E5m2Bits(in.readByte());
                case INT32 -> ScalarValue.int32(in.readInt());
                case INT64 -> ScalarValue.int64(in.readLong());
                case BOOL -> ScalarValue.bool(bool());
            };
        }

        Dimension expression(int depth) throws IOException, ReflectiveOperationException {
            int kind = in.readUnsignedByte();
            Dimension result;
            if (kind == 1 || kind == 2) {
                @SuppressWarnings("unchecked") var terms = (Map<Dimension, Long>) value(TERMS, depth + 1);
                long constant = in.readLong();
                if (terms.isEmpty() || kind == 2 && constant <= 0) throw new IOException("Invalid expression terms");
                result = kind == 1 ? null : new StaticDimension(constant);
                for (var term : terms.entrySet()) {
                    if (term.getValue() <= 0) throw new IOException("Nonpositive expression multiplicity");
                    Dimension factor = repeat(term.getKey(), term.getValue(), kind == 2);
                    result = result == null ? factor : kind == 1 ? DimensionExpressions.add(result, factor)
                            : DimensionExpressions.multiply(result, factor);
                }
                if (kind == 1) result = DimensionExpressions.addConstant(result, constant);
                if (!(result instanceof ExpressionDimension expression)
                        || kind == 1 && (!(expression.expression() instanceof DimensionExpression.LinearCombination linear)
                        || linear.offset() != constant || !linear.coefficients().equals(terms))
                        || kind == 2 && (!(expression.expression() instanceof DimensionExpression.Product product)
                        || product.coefficient() != constant || !product.factors().equals(terms)))
                    throw new IOException("Noncanonical expression layout");
            } else if (kind == 3 || kind == 4) {
                Dimension dividend = (Dimension) value(Dimension.class, depth + 1);
                long divisor = in.readLong();
                result = kind == 3 ? DimensionExpressions.floorDivide(dividend, divisor)
                        : DimensionExpressions.ceilingDivide(dividend, divisor);
            } else if (kind == 5) {
                long minimum = in.readLong();
                @SuppressWarnings("unchecked") var maximum = (Optional<Dimension>) value(MAXIMUM, depth + 1);
                result = extents == null ? DimensionExpressions.unknown(minimum, maximum)
                        : extents.resolve(in.readInt(), minimum, maximum);
            } else if (kind == 6 && version >= UNNAMED_VERSION) {
                // Additive expression tag; v5/v6 programs that do not use it retain their layout.
                Dimension left = (Dimension) value(Dimension.class, depth + 1);
                Dimension right = (Dimension) value(Dimension.class, depth + 1);
                result = DimensionExpressions.broadcast(left, right);
            } else if (kind == 7 && version >= UNNAMED_VERSION) {
                Dimension input = (Dimension) value(Dimension.class, depth + 1);
                long offset = in.readLong();
                if (offset >= 0) throw new IOException("Noncanonical clamped shift offset");
                result = DimensionExpressions.clampedShift(input, offset);
            } else if ((kind == 8 || kind == 9) && version >= UNNAMED_VERSION) {
                Dimension left = (Dimension) value(Dimension.class, depth + 1);
                Dimension right = (Dimension) value(Dimension.class, depth + 1);
                result = kind == 8 ? DimensionExpressions.exactDivide(left, right)
                        : DimensionExpressions.equalityCheck(left, right);
            } else if (kind == 10 && version >= UNNAMED_VERSION) {
                Dimension start = (Dimension) value(Dimension.class, depth + 1);
                long startOffset = in.readLong();
                Dimension limit = (Dimension) value(Dimension.class, depth + 1);
                long limitOffset = in.readLong();
                long step = in.readLong();
                result = DimensionExpressions.rangeLength(start, startOffset, limit, limitOffset, step);
            } else throw new IOException("Unknown dimension expression kind");
            if (!(result instanceof ExpressionDimension)) throw new IOException("Noncanonical expression dimension");
            return result;
        }
    }

    private static Dimension repeat(Dimension base, long count, boolean product) {
        Dimension result = null;
        while (count != 0) {
            if ((count & 1) != 0) result = result == null ? base : product
                    ? DimensionExpressions.multiply(result, base) : DimensionExpressions.add(result, base);
            count >>>= 1;
            if (count != 0) base = product ? DimensionExpressions.multiply(base, base) : DimensionExpressions.add(base, base);
        }
        return result;
    }

    private static final class ByteBudgetInput extends InputStream {
        final InputStream source;
        long remaining;
        ByteBudgetInput(InputStream source, long maximum) { this.source = source; remaining = maximum; }
        void require(long count) throws IOException {
            if (count < 0 || count > remaining) throw new IOException("Program exceeds remaining file bytes");
        }
        @Override public int read() throws IOException {
            require(1);
            int value = source.read();
            if (value < 0) throw new EOFException("Truncated logical program");
            remaining--;
            return value;
        }
        @Override public int read(byte[] target, int offset, int length) throws IOException {
            if (length == 0) return 0;
            require(length);
            int count = source.read(target, offset, length);
            if (count < 0) throw new EOFException("Truncated logical program");
            remaining -= count;
            return count;
        }
    }

    private static Type argument(Type type, int index) throws IOException {
        if (!(type instanceof ParameterizedType parameterized)) throw new IOException("Missing full generic wire type");
        return parameterized.getActualTypeArguments()[index];
    }

    private static Class<?> raw(Type type) throws IOException {
        if (type instanceof ParameterizedType parameterized) return (Class<?>) parameterized.getRawType();
        if (type instanceof Class<?> cls) return cls;
        throw new IOException("Unsupported generic wire type");
    }

    private static void requireClass(Class<?> actual, Type expected) throws IOException {
        Class<?> cls = raw(expected);
        if (cls == boolean.class) cls = Boolean.class;
        else if (cls == int.class) cls = Integer.class;
        else if (cls == long.class) cls = Long.class;
        else if (cls == float.class) cls = Float.class;
        else if (cls == double.class) cls = Double.class;
        if (!cls.isAssignableFrom(actual)) throw new IOException("Wire value differs from declared component type: " + expected);
    }

    private static void requireType(Object value, Type expected) throws IOException {
        if (value == null) throw new IOException("Null logical program component");
        requireClass(value.getClass(), expected);
    }

    /** References may cross erased container types: validate their complete generic trees once per type. */
    private static final class TypeChecks {
        private record Check(Object value, Type type) {}
        final IdentityHashMap<Object, Set<Type>> checked = new IdentityHashMap<>();
        void validate(Object value, Type type) throws IOException {
            requireType(value, type);
            if (!(type instanceof ParameterizedType)) return;
            Set<Type> previous = checked.get(value);
            if (previous != null && previous.contains(type)) return;
            var pending = new ArrayDeque<Check>();
            pending.push(new Check(value, type));
            while (!pending.isEmpty()) {
                Check check = pending.pop();
                requireType(check.value(), check.type());
                if (!(check.type() instanceof ParameterizedType)) continue;
                if (!checked.computeIfAbsent(check.value(), ignored -> new HashSet<>()).add(check.type())) continue;
                if (check.value() instanceof List<?> list) {
                    Type item = argument(check.type(), 0);
                    for (Object element : list) pending.push(new Check(element, item));
                } else if (check.value() instanceof Map<?, ?> map) {
                    Type key = argument(check.type(), 0), item = argument(check.type(), 1);
                    for (var entry : map.entrySet()) {
                        pending.push(new Check(entry.getKey(), key));
                        pending.push(new Check(entry.getValue(), item));
                    }
                } else if (check.value() instanceof Optional<?> optional && optional.isPresent())
                    pending.push(new Check(optional.orElseThrow(), argument(check.type(), 0)));
            }
        }
    }
}
