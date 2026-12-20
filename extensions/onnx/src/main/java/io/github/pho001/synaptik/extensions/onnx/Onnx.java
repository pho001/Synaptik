package io.github.pho001.synaptik.extensions.onnx;

import com.google.protobuf.CodedInputStream;
import com.google.protobuf.InvalidProtocolBufferException;
import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.channels.Channels;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;

/** Bounded ONNX interchange for supported inference and graph-defined training. */
public final class Onnx {
    static final int IR = 8;
    static final int OPSET = 17;
    static final int MAX_BYTES = 16 * 1024 * 1024;
    static final long MAX_WEIGHT_BYTES = ArtifactLimits.defaults().stateLimits().maxValueBytes();
    static final long MAX_TOTAL_WEIGHT_BYTES = ArtifactLimits.defaults().stateLimits().maxFileBytes();
    private static final int MAX_TENSOR_BYTES = Integer.MAX_VALUE - 8;
    static final int MAX_NODES = 10_000;

    private Onnx() {}

    /** How ONNX export stores saved dense weights. */
    public enum WeightStorage {
        /** Embed weights when the protobuf fits; otherwise write a sibling data file. */
        AUTO,
        /** Keep all payloads in the protobuf and fail if it exceeds the file limit. */
        EMBEDDED,
        /** Write all nonempty weights to a sibling data file. */
        EXTERNAL
    }

    /**
     * Independent format and scope choices for ONNX export.
     * @param allowSynaptikDomain permit operators in the {@code io.github.pho001.synaptik} domain
     * @param inferenceOnly explicitly drop training and evaluation and project their state
     */
    public record ExportOptions(boolean allowSynaptikDomain, boolean inferenceOnly) {
        /** Standard ONNX; fail rather than drop training or evaluation. */
        public static final ExportOptions DEFAULT = new ExportOptions(false, false);
    }

    /**
     * Describes the scope of a successful write. ONNX interchange is not a native run or RNG checkpoint.
     * @param omittedPhases names of phases excluded by an explicit inference-only projection
     */
    public record ExportResult(List<String> omittedPhases) {
        /** Freezes the list of omitted phases. */
        public ExportResult {
            omittedPhases = List.copyOf(omittedPhases);
        }
    }

    /**
     * Converts one ONNX file and its relative external payloads into a detached model, including supported training graphs.
     * @param path source ONNX file
     * @return the validated Synaptik model
     * @throws IOException if the input cannot be read or exceeds the supported ONNX subset
     */
    public static ModelArtifact read(Path path) throws IOException {
        return readModel(path, null);
    }

    /**
     * A fixed tensor axis whose inferred size equals a symbolic leading input axis.
     * @param value tensor name in the ONNX graph
     * @param axis zero-based axis index
     * @param declared size declared by the model
     * @param symbol symbol of the input batch
     */
    public record BatchShapeConflict(String value, int axis, long declared, String symbol) {}

    /**
     * Result of an import with batch shape diagnostics.
     * @param model validated Synaptik model
     * @param batchShapeConflicts shape annotations encountered during import
     */
    public record ImportResult(ModelArtifact model, List<BatchShapeConflict> batchShapeConflicts) {
        /** Freezes the diagnostics for the imported model. */
        public ImportResult {
            batchShapeConflicts = List.copyOf(batchShapeConflicts);
        }
    }

    /**
     * Imports an ONNX file and reports fixed annotations that constrain a symbolic batch.
     * Repair applies to top-level tensor annotations in inference-only models and leaves the source file untouched.
     * @param path source ONNX file
     * @param repairBatchShapes use the operation-inferred batch size for conflicting annotations
     * @return the imported model and the annotations detected
     * @throws IOException if the input cannot be read or exceeds the supported ONNX subset
     */
    public static ImportResult readWithBatchDiagnostics(Path path, boolean repairBatchShapes) throws IOException {
        var conflicts = new LinkedHashSet<BatchShapeConflict>();
        var model = readModel(path, new OnnxImport.BatchRepair(repairBatchShapes, conflicts));
        return new ImportResult(model, List.copyOf(conflicts));
    }

    private static ModelArtifact readModel(Path path, OnnxImport.BatchRepair batchRepair) throws IOException {
        if (!Files.isRegularFile(path)) throw new IOException("Choose a regular ONNX file: " + path);
        var source = path.toRealPath();
        try (var external = new OnnxExternalData(source.getParent())) {
            return importModel(parse(source, external), external, batchRepair);
        }
    }

    private static ModelProto parse(Path source, OnnxExternalData external) throws IOException {
        try (var channel = external.openModel(source.getFileName())) {
            if (channel.size() > MAX_BYTES) throw new IOException("ONNX protobuf exceeds the 16 MiB limit: " + source);
            var input = CodedInputStream.newInstance(Channels.newInputStream(channel));
            input.setSizeLimit(MAX_BYTES);
            input.setRecursionLimit(32);
            return ModelProto.parseFrom(input);
        } catch (InvalidProtocolBufferException failure) {
            throw new IOException("Cannot parse ONNX file: " + failure.getMessage(), failure);
        }
    }

    private static ModelArtifact importModel(ModelProto model, OnnxExternalData external, OnnxImport.BatchRepair batchRepair)
            throws IOException {
        try {
            return Autocast.disabled().call(() -> OnnxAuthoring.finish(model,
                    OnnxImport.convert(model, external, batchRepair)));
        } catch (UncheckedIOException failure) {
            throw new IOException("Cannot import ONNX: " + failure.getMessage(), failure.getCause());
        } catch (IllegalArgumentException | IllegalStateException | ArithmeticException | IndexOutOfBoundsException failure) {
            throw new IOException("Cannot import ONNX: " + failure.getMessage(), failure);
        }
    }

    /**
     * Atomically writes a model, embedding weights when the protobuf fits.
     * For larger models, keep the generated data file together with the graph.
     * The default profile writes standard ONNX and never silently drops training or evaluation.
     * @param path output file in an existing directory
     * @param artifact admitted model whose inference, state and graph-defined training will be exported
     * @throws IOException if the graph exceeds the supported subset or the output cannot be published
     */
    public static void write(Path path, ModelArtifact artifact) throws IOException {
        write(path, artifact, WeightStorage.AUTO);
    }

    /**
     * Atomically installs a model at the destination, replacing an existing graph.
     * Older data files are not removed: concurrent readers may still use them.
     * Uses standard ONNX and never silently drops training or evaluation.
     * @param path output protobuf in an existing directory
     * @param artifact model whose inference, state and graph-defined training will be exported
     * @param storage weight storage policy
     * @throws IOException if conversion, limits or publication fail
     */
    public static void write(Path path, ModelArtifact artifact, WeightStorage storage) throws IOException {
        write(path, artifact, storage, ExportOptions.DEFAULT);
    }

    /**
     * Atomically installs a model using explicit domain and projection options, replacing an existing graph.
     * @param path output protobuf in an existing directory
     * @param artifact admitted model to export
     * @param storage weight storage policy, independent of the export options
     * @param options permitted domain and model scope
     * @return phases omitted by an explicit inference-only projection
     * @throws IOException if conversion, limits or publication fail
     */
    public static ExportResult write(Path path, ModelArtifact artifact, WeightStorage storage, ExportOptions options)
            throws IOException {
        return OnnxWrite.write(Objects.requireNonNull(path, "path"), Objects.requireNonNull(artifact, "artifact"),
                Objects.requireNonNull(storage, "storage"), Objects.requireNonNull(options, "options"), true);
    }

    /**
     * Publishes a model at an unused destination without replacing another writer's result.
     * @param path new output protobuf in an existing directory
     * @param artifact model to export as standard ONNX without dropping training or evaluation
     * @param storage weight storage policy
     * @throws IOException if the destination exists, or conversion, limits or publication fail
     */
    public static void writeNew(Path path, ModelArtifact artifact, WeightStorage storage) throws IOException {
        writeNew(path, artifact, storage, ExportOptions.DEFAULT);
    }

    /**
     * Publishes a model at an unused destination using explicit domain and projection options.
     * @param path new output protobuf in an existing directory
     * @param artifact admitted model to export
     * @param storage weight storage policy, independent of the export options
     * @param options permitted domain and model scope
     * @return phases omitted by an explicit inference-only projection
     * @throws IOException if the destination exists, or conversion, limits or publication fail
     */
    public static ExportResult writeNew(Path path, ModelArtifact artifact, WeightStorage storage, ExportOptions options)
            throws IOException {
        return OnnxWrite.write(Objects.requireNonNull(path, "path"), Objects.requireNonNull(artifact, "artifact"),
                Objects.requireNonNull(storage, "storage"), Objects.requireNonNull(options, "options"), false);
    }

    static int tensorBytes(TensorDescriptor descriptor) {
        var shape = descriptor.shape();
        require(shape.isFullyStatic(), "Expected a fixed tensor shape, got " + descriptor);
        checkTensorShape(descriptor);
        return Math.toIntExact(Math.multiplyExact(shape.elementCount(), OnnxTensor.of(descriptor).width));
    }

    static void checkTensorShape(TensorDescriptor descriptor) {
        var shape = descriptor.shape();
        int width = OnnxTensor.of(descriptor).width;
        if (!shape.isRanked()) return;
        require(shape.rank() <= 32, "Expected a tensor of rank at most 32, got " + descriptor);
        long knownElements = 1;
        for (var dimension : shape.dimensions()) {
            if (dimension instanceof StaticDimension fixed) {
                require(fixed.size() <= MAX_TENSOR_BYTES / width / knownElements,
                        "Known tensor extents exceed the dense value limit: " + descriptor);
                knownElements *= Math.max(fixed.size(), 1);
            }
        }
    }

    static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
