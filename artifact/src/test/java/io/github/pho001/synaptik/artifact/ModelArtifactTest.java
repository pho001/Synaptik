package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.checkpoint.CheckpointLimits;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.GraphRngState;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.Sgd;
import java.io.IOException;
import java.io.File;
import java.lang.foreign.ValueLayout;
import java.net.URLClassLoader;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.*;

class ModelArtifactTest {
    @TempDir Path directory;

    @Test void narrowStateKeepsItsLogicalTypeAndCanonicalInt32LanesAcrossAnArtifact() throws Exception {
        var descriptor = new TensorDescriptor(NarrowInteger.UINT16, Shape.of(2));
        var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.BUFFER, descriptor)));
        var original = lanes(4, 0, 65_535);
        var snapshot = StateSnapshot.of(schema, Map.of("weight", original));
        var artifact = inference(schema, snapshot);
        var file = directory.resolve("narrow.synmodel");
        Artifacts.save(file, artifact);
        var loaded = Artifacts.load(file);
        assertEquals(schema, loaded.state().schema());
        assertEquals(descriptor, loaded.program().inference().graph().graph().value(new ValueId(0)).descriptor());
        assertArrayEquals(original, bytes(loaded.state(), "weight"));
        assertEquals(Artifacts.programFingerprint(artifact.program()), Artifacts.programFingerprint(loaded.program()));
        assertThrows(IllegalArgumentException.class, () -> StateSnapshot.of(schema, Map.of("weight", lanes(4, 0, -1))));
    }

    @Test void encodedStateAndProgramKeepTheirLogicalTypesAndRawBits() throws Exception {
        for (var format : EncodedDataType.values()) {
            var descriptor = new TensorDescriptor(format, Shape.of(2));
            var schema = new StateSchema(List.of(new StateEntry("weight", StateRole.BUFFER, descriptor)));
            int width = format.carrier().bitWidth() / Byte.SIZE;
            long maxCode = format == EncodedDataType.UINT64 ? -1L : (1L << format.bitWidth()) - 1L;
            byte[] raw = lanes(width, 0, maxCode);
            var artifact = inference(schema, StateSnapshot.of(schema, Map.of("weight", raw)));
            var path = directory.resolve(format.name() + ".synmodel");
            Artifacts.save(path, artifact);
            var restored = Artifacts.load(path);
            assertEquals(schema, restored.state().schema());
            assertEquals(descriptor, restored.program().inference().graph().graph().value(new ValueId(0)).descriptor());
            assertArrayEquals(raw, bytes(restored.state(), "weight"));
            if (format != EncodedDataType.UINT64)
                assertThrows(IllegalArgumentException.class,
                        () -> StateSnapshot.of(schema, Map.of("weight", lanes(width, 0, maxCode + 1))));
        }
    }

    @Test void programFingerprintIgnoresMapOrderAndSurvivesAProcessRestart() throws Exception {
        var source = oneValue();
        var bindings = new LinkedHashMap<Dimension, Long>();
        for (int axis = 0; axis < 16; axis++) bindings.put(new DynamicDimension("axis" + axis), (long) axis);
        var structure = new ModelStructure(new LayerInfo("model", "Custom", List.of(),
                List.of(source.state().schema().entries().getFirst().descriptor()), List.of("weight")),
                List.of(), Map.of("kind", "identity", "note", "metadata", "label", "test", "version", "1"));
        var program = new ModelProgram(source.program().inference(), Optional.empty(), bindings,
                Optional.empty(), Optional.of(structure));
        var reordered = new ModelProgram(program.inference(), program.training(),
                bindings.reversed(), program.evaluation(), program.structure());
        String expected = Artifacts.programFingerprint(program);
        assertEquals(expected, Artifacts.programFingerprint(reordered));
        bindings.put(new DynamicDimension("axis0"), 17L);
        assertNotEquals(expected, Artifacts.programFingerprint(new ModelProgram(program.inference(),
                program.training(), bindings, program.evaluation(), program.structure())));
        Path file = directory.resolve("fingerprint.synmodel");
        Artifacts.save(file, new ModelArtifact(program, source.state()));

        var paths = new LinkedHashSet<>(Arrays.asList(System.getProperty("java.class.path").split(File.pathSeparator)));
        for (ClassLoader loader = getClass().getClassLoader(); loader != null; loader = loader.getParent()) {
            if (loader instanceof URLClassLoader urls) {
                for (var url : urls.getURLs()) if (url.getProtocol().equals("file"))
                    paths.add(Path.of(url.toURI()).toString());
            }
        }
        String java = Path.of(System.getProperty("java.home"), "bin", "java").toString();
        for (int i = 0; i < 2; i++) {
            Path output = directory.resolve("fingerprint-" + i + ".log");
            var process = new ProcessBuilder(java, "-cp", String.join(File.pathSeparator, paths),
                    FingerprintProbe.class.getName(), file.toString())
                    .redirectErrorStream(true).redirectOutput(output.toFile()).start();
            try {
                assertTrue(process.waitFor(15, TimeUnit.SECONDS), "Fingerprint probe timed out");
                assertEquals(0, process.exitValue(), Files.readString(output));
                assertEquals(expected, Files.readString(output).strip());
            } finally {
                if (process.isAlive()) process.destroyForcibly();
            }
        }
    }

    public static final class FingerprintProbe {
        public static void main(String[] args) throws IOException {
            System.out.println(Artifacts.programFingerprint(Artifacts.load(Path.of(args[0])).program()));
        }
    }

    @Test void importsGenuineV1LayoutsAndPreservesRawStateOnV5Rewrite() throws Exception {
        Path legacy = directory.resolve("legacy.model");
        try (var input = getClass().getResourceAsStream("/legacy/model-v1.synmodel")) {
            assertNotNull(input);
            Files.copy(input, legacy);
        }
        assertEquals(1, ByteBuffer.wrap(Files.readAllBytes(legacy)).getInt(8));
        var imported = Artifacts.load(legacy);
        assertTrue(imported.program().training().orElseThrow().metrics().isEmpty());
        assertTrue(imported.program().evaluation().isEmpty());
        assertTrue(imported.program().structure().isEmpty());
        assertInstanceOf(AdamW.class, imported.program().training().orElseThrow().optimizer());
        assertTrue(imported.program().training().orElseThrow().lossScaling().isPresent());
        Path migrated = directory.resolve("migrated.model");
        Artifacts.save(migrated, imported);
        var restored = Artifacts.load(migrated);
        assertEquals(imported.program(), restored.program());
        for (var entry : imported.state().schema().entries()) {
            assertArrayEquals(bytes(imported.state(), entry.name()), bytes(restored.state(), entry.name()));
        }
        // A V5 record layout cannot masquerade as V1 merely by changing the frame version.
        byte[] wrongLayout = Files.readAllBytes(migrated);
        ByteBuffer.wrap(wrongLayout).putInt(8, 1);
        Files.write(migrated, resign(wrongLayout, 0));
        assertThrows(IOException.class, () -> Artifacts.load(migrated));
    }

    @Test void roundTripsNamedMetricsAndEvaluationAndStripsBothForInference() throws Exception {
        var parameter = entry("weight", StateRole.PARAMETER, DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(parameter));
        var trainingGraph = metricGraph(schema, true);
        var evaluation = new EvaluationProgram(metricGraph(new StateSchema(List.of()), false), List.of("loss"));
        var training = new TrainingProgram(trainingGraph, schema, new Sgd(0.1),
                List.of("weight"), Optional.empty(), List.of("loss"));
        var program = new ModelProgram(identity(schema, false, 1), Optional.of(training), Map.of(),
                Optional.of(evaluation));
        var artifact = new ModelArtifact(program, StateSnapshot.of(schema, Map.of("weight", lanes(8, Long.MIN_VALUE))));
        Path path = directory.resolve("evaluation.model");
        Artifacts.save(path, artifact);
        var loaded = Artifacts.load(path);
        assertEquals(program, loaded.program());
        assertEquals(List.of("loss"), loaded.program().training().orElseThrow().metrics());
        assertEquals(List.of("loss"), loaded.program().evaluation().orElseThrow().metrics());
        var inference = loaded.inferenceOnly();
        assertTrue(inference.program().evaluation().isEmpty());
        assertTrue(inference.program().training().isEmpty());
        assertEquals(schema, inference.state().schema());
        assertThrows(UnsupportedOperationException.class, () -> evaluation.metrics().clear());
        assertThrows(IllegalArgumentException.class, () -> new EvaluationProgram(evaluation.graph(), List.of()));
        assertThrows(IllegalArgumentException.class, () -> new EvaluationProgram(evaluation.graph(), List.of(" ")));
        assertThrows(IllegalArgumentException.class, () -> new EvaluationProgram(trainingGraph, List.of("loss")));
        assertThrows(IllegalArgumentException.class, () -> new EvaluationProgram(evaluation.graph(), List.of("x", "x")));
        assertThrows(IllegalArgumentException.class, () -> new TrainingProgram(trainingGraph, schema,
                new Sgd(0.1), List.of("weight"), Optional.empty()));
    }

    private static StatefulGraph metricGraph(StateSchema schema, boolean training) {
        var values = new ArrayList<GraphValue>();
        var ports = new ArrayList<ValueId>();
        if (training) {
            ports.add(new ValueId(0));
            values.add(new GraphValue(ports.getLast(), schema.entry("weight").descriptor()));
        }
        for (var type : List.of(DataType.FLOAT64, DataType.INT64)) {
            var id = new ValueId(values.size());
            values.add(new GraphValue(id, new TensorDescriptor(type, Shape.scalar())));
            ports.add(id);
        }
        var bindings = training ? List.of(new StateBinding(0, OptionalInt.of(0))) : List.<StateBinding>of();
        return new StatefulGraph(new CapturedGraph(new Graph(values, List.of(), ports, ports), ports, List.of()),
                schema, bindings, ports.size());
    }
    @Test void roundTripsAllRawTypesCanonicalNamesAndDetachedState() throws Exception {
        var entries = new ArrayList<StateEntry>();
        var values = new HashMap<String, byte[]>();
        for (DataType type : DataType.values()) {
            String name = "模型/" + type.name();
            StateRole role = type == DataType.INT64 ? StateRole.RNG
                    : type == DataType.BOOL ? StateRole.BUFFER : StateRole.PARAMETER;
            entries.add(entry(name, role, type, Shape.of(4)));
            values.put(name, raw(type));
        }
        entries.add(entry("empty", StateRole.BUFFER, DataType.FLOAT64, Shape.of(0, 7)));
        values.put("empty", new byte[0]);
        Collections.reverse(entries);
        entries.add(entry("wide", StateRole.BUFFER, DataType.FLOAT32, Shape.of(40_001)));
        byte[] wide = new byte[40_001 * Integer.BYTES];
        ByteBuffer wideLanes = ByteBuffer.wrap(wide).order(ByteOrder.nativeOrder());
        for (int index = 0; index < 40_001; index++) wideLanes.putInt(0x7f800001 + index);
        values.put("wide", wide);
        var schema = new StateSchema(entries);
        var artifact = inference(schema, StateSnapshot.of(schema, values));
        Path path = directory.resolve("raw.model");
        Artifacts.save(path, artifact);
        byte[] wire = Files.readAllBytes(path);
        assertEquals("SYNMODEL", new String(wire, 0, 8, StandardCharsets.US_ASCII));
        assertEquals(5, ByteBuffer.wrap(wire).getInt(8));
        assertArrayEquals(MessageDigest.getInstance("SHA-256").digest(Arrays.copyOf(wire, wire.length - 32)),
                Arrays.copyOfRange(wire, wire.length - 32, wire.length));

        ModelArtifact loaded = Artifacts.load(path);
        Files.delete(path);
        assertEquals(artifact.program(), loaded.program());
        assertEquals(schema, loaded.state().schema());
        assertEquals(schema.entries().stream().map(StateEntry::name).sorted().toList(),
                loaded.program().schema().entries().stream().map(StateEntry::name).toList());
        for (var state : schema.entries()) {
            assertArrayEquals(values.get(state.name()), bytes(loaded.state(), state.name()), state.name());
        }
        assertThrows(UnsupportedOperationException.class, () -> loaded.program().dimensions().clear());
    }

    @Test void framedStreamsLeaveSiblingBlocksAndBorrowedFilesUsable() throws Exception {
        var schema = new StateSchema(List.of(entry("bits", StateRole.BUFFER, DataType.FLOAT16, Shape.of(4))));
        var artifact = inference(schema, StateSnapshot.of(schema, Map.of("bits", raw(DataType.FLOAT16))));
        Path standalone = directory.resolve("standalone.model");
        Artifacts.save(standalone, artifact);
        long size = Files.size(standalone);
        Path framed = directory.resolve("framed.bin");
        try (var output = Files.newOutputStream(framed)) {
            output.write(17);
            Artifacts.writeTo(output, artifact, ArtifactLimits.defaults());
            Artifacts.writeTo(output, artifact, ArtifactLimits.defaults());
            output.write(23);
        }
        try (var input = Files.newInputStream(framed)) {
            assertEquals(17, input.read());
            assertArrayEquals(raw(DataType.FLOAT16),
                    bytes(Artifacts.readFrom(input, size, ArtifactLimits.defaults()).state(), "bits"));
            assertArrayEquals(raw(DataType.FLOAT16),
                    bytes(Artifacts.readFrom(input, size, ArtifactLimits.defaults()).state(), "bits"));
            assertEquals(23, input.read());
            assertEquals(-1, input.read());
        }
        try (var input = Files.newInputStream(standalone)) {
            assertThrows(IOException.class, () -> Artifacts.readFrom(input, size - 1, ArtifactLimits.defaults()));
        }
    }

    @Test void roundTripsFrozenTrainingMetadataAndProjectsInferenceState() throws Exception {
        for (var optimizer : List.of(new Sgd(0.125, 0.75, 0.01), new AdamW(0.01, 0.9, 0.99, 1e-7, 0.02))) {
            var parameter = entry("weight", StateRole.PARAMETER, DataType.FLOAT64, Shape.scalar());
            var slot = entry("optimizer/moment", StateRole.BUFFER, DataType.FLOAT64, Shape.scalar());
            var scale = entry("training/loss_scale/scale", StateRole.BUFFER, DataType.FLOAT32, Shape.scalar());
            var finite = entry("training/loss_scale/finite_steps", StateRole.BUFFER, DataType.INT64, Shape.scalar());
            var schema = new StateSchema(List.of(parameter, slot, scale, finite));
            var modelSchema = new StateSchema(List.of(parameter));
            var training = new TrainingProgram(identity(schema, true, 1), modelSchema, optimizer,
                    List.of("weight"), Optional.of(LossScaling.dynamic()));
            var program = new ModelProgram(identity(modelSchema, false, 1), Optional.of(training), Map.of());
            var state = StateSnapshot.of(schema, Map.of("weight", lanes(8, 0x8000000000000000L),
                    "optimizer/moment", lanes(8, 0x7ff0000000000001L), scale.name(), lanes(4, Float.floatToRawIntBits(128)),
                    finite.name(), lanes(8, 4)));
            Path path = directory.resolve(optimizer instanceof Sgd ? "sgd.model" : "adam.model");
            Artifacts.save(path, new ModelArtifact(program, state));
            ModelArtifact loaded = Artifacts.load(path);
            assertEquals(program, loaded.program());
            assertEquals(optimizer, loaded.program().training().orElseThrow().optimizer());
            assertEquals(List.of("weight"), loaded.program().training().orElseThrow().parameters());
            assertEquals(Optional.of(LossScaling.dynamic()), loaded.program().training().orElseThrow().lossScaling());
            assertArrayEquals(bytes(state, "optimizer/moment"), bytes(loaded.state(), "optimizer/moment"));
            ModelArtifact inference = loaded.inferenceOnly();
            assertTrue(inference.program().training().isEmpty());
            assertEquals(modelSchema, inference.state().schema());
            assertArrayEquals(bytes(state, "weight"), bytes(inference.state(), "weight"));
            assertThrows(IllegalArgumentException.class, () -> inference.state().data("optimizer/moment"));
            Artifacts.save(path, inference);
            assertEquals(inference.program(), Artifacts.load(path).program());
        }
    }

    @Test void preservesExplicitSpecializationAndDefensiveMetadataSnapshots() throws Exception {
        Dimension dynamic = new DynamicDimension("artifact-dimension-marker");
        Dimension fixed = new StaticDimension(3);
        var dimensions = new LinkedHashMap<Dimension, Long>();
        dimensions.put(dynamic, 5L);
        dimensions.put(fixed, 3L);
        var graph = dataGraph(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(dynamic, fixed)));
        var program = new ModelProgram(graph, Optional.empty(), dimensions);
        dimensions.clear();
        assertEquals(Map.of(dynamic, 5L, fixed, 3L), program.dimensions());
        Path path = directory.resolve("dimensions.model");
        Artifacts.save(path, new ModelArtifact(program, StateSnapshot.of(graph.schema(), Map.of())));
        ModelArtifact loaded = Artifacts.load(path);
        assertEquals(program, loaded.program());
        assertEquals(Map.of(dynamic, 5L, fixed, 3L), loaded.program().dimensions());
        assertThrows(UnsupportedOperationException.class, () -> program.dimensions().put(dynamic, 6L));
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram(graph, Optional.empty(), Map.of(dynamic, -1L)));
    }

    @Test void rejectsBadMagicUnknownVersionsChecksumsTrailingBytesAndTruncation() throws Exception {
        Path path = directory.resolve("corrupt.model");
        Artifacts.save(path, oneValue());
        byte[] valid = Files.readAllBytes(path);
        var corruptions = new ArrayList<byte[]>();
        byte[] magic = valid.clone(); magic[0] ^= 1; corruptions.add(resign(magic, 0));
        byte[] version = valid.clone(); ByteBuffer.wrap(version).putInt(8, 6); corruptions.add(resign(version, 0));
        byte[] checksum = valid.clone(); checksum[checksum.length - 1] ^= 1; corruptions.add(checksum);
        byte[] payload = valid.clone(); payload[payload.length - 65] ^= 1; corruptions.add(payload);
        corruptions.add(Arrays.copyOf(valid, valid.length + 1));
        int checkpoint = checkpointOffset(valid);
        for (int length : new int[] {0, 7, 8, 11, 12, 13, checkpoint - 1, checkpoint,
                checkpoint + 8, checkpoint + 16, valid.length - 65, valid.length - 33, valid.length - 1}) {
            corruptions.add(Arrays.copyOf(valid, length));
        }
        for (byte[] corrupt : corruptions) {
            Files.write(path, corrupt);
            assertThrows(IOException.class, () -> Artifacts.load(path));
        }
    }

    @Test void wholeChecksumCoversSemanticallyValidProgramMetadata() throws Exception {
        var dimension = new DynamicDimension("artifact-dimension-marker");
        var graph = dataGraph(new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(dimension)));
        var program = new ModelProgram(graph, Optional.empty(), Map.of(dimension, 3L));
        Path path = directory.resolve("metadata.model");
        Artifacts.save(path, new ModelArtifact(program, StateSnapshot.of(graph.schema(), Map.of())));
        byte[] corrupt = Files.readAllBytes(path);
        int marker = indexOf(corrupt, "artifact-dimension-marker".getBytes(StandardCharsets.UTF_8));
        assertTrue(marker >= 12);
        corrupt[marker] = 'A';
        Files.write(path, corrupt);
        assertThrows(IOException.class, () -> Artifacts.load(path));
    }

    @Test void validatesInnerChecksumEvenWhenWholeChecksumIsRecomputed() throws Exception {
        Path path = directory.resolve("state-corrupt.model");
        Artifacts.save(path, oneValue());
        byte[] corrupt = Files.readAllBytes(path);
        corrupt[corrupt.length - 65] ^= 1;
        Files.write(path, resign(corrupt, 0));
        assertThrows(IOException.class, () -> Artifacts.load(path));
    }

    @Test void validatesWholeChecksumEvenWhenInnerChecksumIsRecomputed() throws Exception {
        Path path = directory.resolve("outer-corrupt.model");
        Artifacts.save(path, oneValue());
        byte[] corrupt = Files.readAllBytes(path);
        corrupt[corrupt.length - 65] ^= 1;
        resignCheckpoint(corrupt);
        Files.write(path, corrupt);
        assertThrows(IOException.class, () -> Artifacts.load(path));
    }

    @Test void rejectsIncompatibleNestedSchemaVersionAndHostileLengthsWithValidChecksums() throws Exception {
        Path path = directory.resolve("schema.model");
        Artifacts.save(path, oneValue());
        byte[] valid = Files.readAllBytes(path);
        int state = checkpointOffset(valid);
        var corruptions = new ArrayList<byte[]>();
        byte[] name = valid.clone(); name[state + 20] = 'W'; corruptions.add(name);
        byte[] version = valid.clone(); ByteBuffer.wrap(version).putInt(state + 8, 99); corruptions.add(version);
        byte[] role = valid.clone(); ByteBuffer.wrap(role).putInt(state + 26, 99); corruptions.add(role);
        for (int hostile : new int[] {-1, Integer.MAX_VALUE}) {
            for (int offset : new int[] {12, 16, 34}) {
                byte[] corrupt = valid.clone();
                ByteBuffer.wrap(corrupt).putInt(state + offset, hostile);
                corruptions.add(corrupt);
            }
        }
        for (byte[] corrupt : corruptions) {
            resignCheckpoint(corrupt);
            Files.write(path, resign(corrupt, 0));
            assertThrows(IOException.class, () -> Artifacts.load(path));
        }
    }

    @Test void honorsEachResourceBudgetOnSaveAndLoadWithoutReplacingTarget() throws Exception {
        Path good = directory.resolve("good.model");
        ModelArtifact artifact = oneValue();
        Artifacts.save(good, artifact);
        long size = Files.size(good);
        ArtifactLimits defaults = ArtifactLimits.defaults();
        var denied = List.of(
                limits(size - 1, defaults.maxObjects(), defaults.maxCollectionElements(), defaults.maxStringBytes(),
                        defaults.maxTotalStringBytes(), defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits()),
                limits(size, 0, defaults.maxCollectionElements(), defaults.maxStringBytes(), defaults.maxTotalStringBytes(),
                        defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits()),
                limits(size, defaults.maxObjects(), 0, defaults.maxStringBytes(), defaults.maxTotalStringBytes(),
                        defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits()),
                limits(size, defaults.maxObjects(), defaults.maxCollectionElements(), 0, defaults.maxTotalStringBytes(),
                        defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits()),
                limits(size, defaults.maxObjects(), defaults.maxCollectionElements(), defaults.maxStringBytes(), 0,
                        defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits()),
                limits(size, defaults.maxObjects(), defaults.maxCollectionElements(), defaults.maxStringBytes(),
                        defaults.maxTotalStringBytes(), 0, defaults.maxRank(), defaults.stateLimits()),
                limits(size, defaults.maxObjects(), defaults.maxCollectionElements(), defaults.maxStringBytes(),
                        defaults.maxTotalStringBytes(), defaults.maxDepth(), defaults.maxRank(),
                        new CheckpointLimits(0, 64, 4096, 1024, 4096)));
        Path target = directory.resolve("preserved.model");
        byte[] sentinel = {7, 4, 1};
        for (ArtifactLimits limit : denied) {
            Files.write(target, sentinel);
            assertThrows(IOException.class, () -> Artifacts.save(target, artifact, limit));
            assertArrayEquals(sentinel, Files.readAllBytes(target));
            assertThrows(IOException.class, () -> Artifacts.load(good, limit));
            assertChildren(good, target);
        }
        ArtifactLimits exact = limits(size, defaults.maxObjects(), defaults.maxCollectionElements(), defaults.maxStringBytes(),
                defaults.maxTotalStringBytes(), defaults.maxDepth(), defaults.maxRank(), defaults.stateLimits());
        Artifacts.save(target, artifact, exact);
        assertEquals(artifact.program(), Artifacts.load(target, exact).program());
        assertChildren(good, target);
    }

    @Test void boundsGraphRankAndNestedStateValues() throws Exception {
        var entry = entry("weight", StateRole.PARAMETER, DataType.FLOAT32, Shape.of(2));
        var schema = new StateSchema(List.of(entry));
        var artifact = inference(schema, StateSnapshot.of(schema, Map.of("weight", new byte[8])));
        Path path = directory.resolve("rank.model");
        Artifacts.save(path, artifact);
        var d = ArtifactLimits.defaults();
        for (var limit : List.of(
                limits(d.maxFileBytes(), d.maxObjects(), d.maxCollectionElements(), d.maxStringBytes(), d.maxTotalStringBytes(),
                        d.maxDepth(), 0, d.stateLimits()),
                limits(d.maxFileBytes(), d.maxObjects(), d.maxCollectionElements(), d.maxStringBytes(), d.maxTotalStringBytes(),
                        d.maxDepth(), d.maxRank(), new CheckpointLimits(10, 64, 4096, 7, 4096)))) {
            assertThrows(IOException.class, () -> Artifacts.load(path, limit));
            assertThrows(IOException.class, () -> Artifacts.save(directory.resolve("denied.model"), artifact, limit));
        }
        assertChildren(path);
    }

    @Test void failedAtomicReplacementCleansTemporaryAndPreservesDirectoryTarget() throws Exception {
        Path target = Files.createDirectory(directory.resolve("occupied"));
        Path child = target.resolve("keep");
        Files.writeString(child, "unchanged");
        assertThrows(IOException.class, () -> Artifacts.save(target, oneValue()));
        assertEquals("unchanged", Files.readString(child));
        assertChildren(target);
    }

    @Test void constructorsEnforceReadOnlyInferenceExactSchemasAndTrainingSelection() {
        var parameter = entry("weight", StateRole.PARAMETER, DataType.FLOAT32, Shape.scalar());
        var buffer = entry("buffer", StateRole.BUFFER, DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(parameter, buffer));
        var graph = identity(schema, false, 1);
        var writable = identity(schema, true, 1);
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram(writable, Optional.empty(), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> new TrainingProgram(graph, schema, new Sgd(0.1), List.of(), Optional.empty()));
        assertThrows(IllegalArgumentException.class, () -> new TrainingProgram(graph, schema, new Sgd(0.1), List.of("buffer"), Optional.empty()));
        assertThrows(IllegalArgumentException.class, () -> new TrainingProgram(graph, schema, new Sgd(0.1),
                List.of("weight", "weight"), Optional.empty()));
        assertThrows(IllegalArgumentException.class, () -> new TrainingProgram(identity(schema, false, 2), schema,
                new Sgd(0.1), List.of("weight"), Optional.empty()));
        var wrongLoss = new StateSchema(List.of(entry("weight", StateRole.PARAMETER, DataType.INT32, Shape.scalar())));
        assertThrows(IllegalArgumentException.class, () -> new TrainingProgram(identity(wrongLoss, false, 1), wrongLoss,
                new Sgd(0.1), List.of("weight"), Optional.empty()));
        var vectorLoss = new StateSchema(List.of(entry("weight", StateRole.PARAMETER, DataType.FLOAT32, Shape.of(1))));
        assertThrows(IllegalArgumentException.class, () -> new TrainingProgram(identity(vectorLoss, false, 1), vectorLoss,
                new Sgd(0.1), List.of("weight"), Optional.empty()));
        var selected = new ArrayList<>(List.of("weight"));
        var training = new TrainingProgram(writable, schema, new Sgd(0.1), selected, Optional.empty());
        selected.clear();
        assertEquals(List.of("weight"), training.parameters());
        assertThrows(UnsupportedOperationException.class, () -> training.parameters().clear());
        var program = new ModelProgram(graph, Optional.of(training), Map.of());
        assertThrows(IllegalArgumentException.class, () -> new ModelArtifact(program,
                StateSnapshot.of(new StateSchema(List.of()), Map.of())));
        var conflicting = new StateSchema(List.of(entry("weight", StateRole.BUFFER, DataType.FLOAT32, Shape.scalar())));
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram(identity(conflicting, false, 1),
                Optional.of(training), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> new TrainingProgram(writable, conflicting,
                new Sgd(0.1), List.of("weight"), Optional.empty()));
        assertThrows(IllegalArgumentException.class, () -> limits(-1, 1, 1, 1, 1, 1, 1, CheckpointLimits.defaults()));
        assertThrows(NullPointerException.class, () -> limits(1, 1, 1, 1, 1, 1, 1, null));
    }

    @Test void persistsOnlyPrivateExactRngTransitionsInInference() throws Exception {
        var rng = Tensor.input(DataType.INT64, Shape.of(2));
        var sample = GraphRngState.fromTensor(rng).uniform(Shape.of(3), DataType.FLOAT32);
        var next = sample.nextState().tensor();
        var schema = new StateSchema(List.of(entry("rng", StateRole.RNG, DataType.INT64, Shape.of(2))));
        var flag = Tensor.input(DataType.BOOL, Shape.scalar());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(flag, sample.output())).withInputs(List.of(rng, flag)),
                schema, Map.of("rng", rng), Map.of("rng", next));
        var program = new ModelProgram(graph, Optional.empty(), Map.of())
                .withPortNames(List.of("flag"), List.of("flag", "sample"));
        var artifact = new ModelArtifact(program, StateSnapshot.of(schema, Map.of("rng", lanes(8, 13, 7))));
        var path = directory.resolve("rng-model");
        Artifacts.save(path, artifact);
        var restored = Artifacts.load(path);
        assertEquals(program, restored.program());
        assertEquals(-1, artifact.state().data("rng").mismatch(restored.state().data("rng")));
        assertEquals(List.of("flag", "sample"), restored.program().outputNames());
        assertEquals(List.of(new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, Shape.scalar())),
                new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(3)))), restored.program().outputTypes());

        var publishedSuccessor = new StatefulGraph(graph.graph(), schema, graph.bindings(), 3);
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram(publishedSuccessor, Optional.empty(), Map.of()));
        var publishedInput = StateCapture.capture(CaptureRequest.forward(List.of(rng)).withInputs(List.of(rng)),
                schema, Map.of("rng", rng), Map.of("rng", next));
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram(publishedInput, Optional.empty(), Map.of()));
        var wrongShape = Tensor.input(DataType.INT64, Shape.of(1));
        var wrongSchema = new StateSchema(List.of(entry("rng", StateRole.RNG, DataType.INT64, Shape.of(1))));
        var wrongGraph = StateCapture.capture(CaptureRequest.forward(List.of(sample.output()))
                        .withInputs(List.of(rng, wrongShape)), wrongSchema, Map.of("rng", wrongShape), Map.of("rng", wrongShape));
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram(wrongGraph, Optional.empty(), Map.of()));
    }

    @Test void inferenceMayReadAnOptimizerSlotWithoutReclassifyingItAsModelState() throws Exception {
        var parameter = entry("weight", StateRole.PARAMETER, DataType.FLOAT64, Shape.scalar());
        var slot = entry("optimizer/moment", StateRole.BUFFER, DataType.FLOAT64, Shape.scalar());
        var modelSchema = new StateSchema(List.of(parameter));
        var slotSchema = new StateSchema(List.of(slot));
        var fullSchema = new StateSchema(List.of(parameter, slot));
        var training = new TrainingProgram(identity(fullSchema, true, 1), modelSchema,
                new Sgd(0.1), List.of("weight"), Optional.empty());
        var program = new ModelProgram(identity(slotSchema, false, 1), Optional.of(training), Map.of());
        var artifact = new ModelArtifact(program, StateSnapshot.of(fullSchema,
                Map.of("weight", lanes(8, 1), "optimizer/moment", lanes(8, 0x8000000000000000L))));
        Path path = directory.resolve("advanced.model");
        Artifacts.save(path, artifact);
        var inference = Artifacts.load(path).inferenceOnly();
        assertEquals(slotSchema, inference.program().schema());
        assertEquals(slotSchema, inference.state().schema());
        assertArrayEquals(lanes(8, 0x8000000000000000L), bytes(inference.state(), "optimizer/moment"));
    }

    @Test void resetKeepsExtraPredictionStateAndResetsTheOptimizerStep() {
        var parameter = entry("weight", StateRole.PARAMETER, DataType.FLOAT32, Shape.scalar());
        var calibration = entry("calibration", StateRole.BUFFER, DataType.FLOAT32, Shape.scalar());
        var sourceOnly = entry("source/offset", StateRole.BUFFER, DataType.FLOAT32, Shape.scalar());
        var step = entry("optimizer/sgd/step", StateRole.BUFFER, DataType.INT64, Shape.scalar());
        var inferenceSchema = new StateSchema(List.of(parameter, calibration));
        var full = new StateSchema(List.of(parameter, calibration, sourceOnly, step));
        var training = new TrainingProgram(identity(full, true, 1), new StateSchema(List.of(parameter)),
                new Sgd(.1), List.of(parameter.name()), Optional.empty());
        var program = new ModelProgram(identity(inferenceSchema, false, 2), Optional.of(training), Map.of());
        byte[] calibrated = lanes(4, Float.floatToRawIntBits(3));
        var artifact = new ModelArtifact(program, StateSnapshot.of(full, Map.of(
                parameter.name(), lanes(4, Float.floatToRawIntBits(2)), calibration.name(), calibrated,
                sourceOnly.name(), lanes(4, 0x80000000L), step.name(), lanes(8, 7))));

        var reset = artifact.resetTrainingState();
        assertArrayEquals(calibrated, bytes(reset.state(), calibration.name()));
        assertArrayEquals(lanes(4, 0x80000000L), bytes(reset.state(), sourceOnly.name()));
        assertArrayEquals(lanes(8, 0), bytes(reset.state(), step.name()));
        assertArrayEquals(lanes(8, 7), bytes(artifact.state(), step.name()));
    }

    @Test void exportsPredictionWithOnlySurvivingMetadataLinks() {
        var parameter = entry("model/weight", StateRole.PARAMETER, DataType.FLOAT32, Shape.scalar());
        var step = entry("optimizer/sgd/step", StateRole.BUFFER, DataType.INT64, Shape.scalar());
        var model = new StateSchema(List.of(parameter));
        var full = new StateSchema(List.of(parameter, step));
        var training = new TrainingProgram(identity(full, true, 1), model,
                new Sgd(.1), List.of(parameter.name()), Optional.empty());
        var state = StateSnapshot.of(full, Map.of(parameter.name(), lanes(4, 0), step.name(), lanes(8, 7)));
        var layer = new LayerInfo("model", "Custom", List.of(), List.of(parameter.descriptor()),
                List.of(parameter.name(), step.name()));
        var child = new ModelStructure(layer, List.of(), Map.of());
        var tree = new ModelStructure(layer, List.of(child, child), Map.of());
        var artifact = new ModelArtifact(new ModelProgram(identity(model, false, 1), Optional.of(training),
                Map.of(), Optional.empty(), Optional.of(tree)), state);

        var exported = artifact.inferenceOnly();
        var projected = exported.program().structure().orElseThrow();
        assertEquals(model, exported.state().schema());
        assertEquals(List.of(parameter.name()), projected.layer().stateNames());
        assertEquals(List.of(parameter.name()), projected.children().getFirst().layer().stateNames());
        assertSame(projected.children().getFirst(), projected.children().getLast());
    }

    @Test void rejectsLossScalerMetadataWithoutItsState() {
        var parameter = entry("weight", StateRole.PARAMETER, DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of(parameter));
        assertThrows(IllegalArgumentException.class, () -> new TrainingProgram(identity(schema, true, 1),
                schema, new Sgd(.1), List.of(parameter.name()), Optional.of(LossScaling.dynamic())));
    }

    private ModelArtifact oneValue() {
        var schema = new StateSchema(List.of(entry("weight", StateRole.PARAMETER, DataType.FLOAT64, Shape.scalar())));
        return inference(schema, StateSnapshot.of(schema, Map.of("weight", lanes(8, 0x7ff0000000000001L))));
    }

    private static ModelArtifact inference(StateSchema schema, StateSnapshot snapshot) {
        return new ModelArtifact(new ModelProgram(identity(schema, false, schema.entries().size()), Optional.empty(), Map.of()), snapshot);
    }

    private static StatefulGraph identity(StateSchema schema, boolean updates, int forwardCount) {
        var values = new ArrayList<GraphValue>();
        var ports = new ArrayList<ValueId>();
        var bindings = new ArrayList<StateBinding>();
        for (var entry : schema.entries()) {
            int index = values.size();
            var id = new ValueId(index);
            values.add(new GraphValue(id, entry.descriptor()));
            ports.add(id);
            bindings.add(new StateBinding(index, updates ? OptionalInt.of(index) : OptionalInt.empty()));
        }
        var graph = new Graph(values, List.of(), ports, ports);
        return new StatefulGraph(new CapturedGraph(graph, ports, List.of()), schema, bindings, forwardCount);
    }

    private static StatefulGraph dataGraph(TensorDescriptor descriptor) {
        var id = new ValueId(0);
        var graph = new Graph(List.of(new GraphValue(id, descriptor)), List.of(), List.of(id), List.of(id));
        return new StatefulGraph(new CapturedGraph(graph, List.of(id), List.of()),
                new StateSchema(List.of()), List.of(), 1);
    }

    private static StateEntry entry(String name, StateRole role, DataType type, Shape shape) {
        return new StateEntry(name, role, new TensorDescriptor(type, shape));
    }

    private static byte[] bytes(StateSnapshot state, String name) {
        return state.data(name).toArray(ValueLayout.JAVA_BYTE);
    }

    private static byte[] raw(DataType type) {
        return switch (type) {
            case FLOAT64 -> lanes(8, 0x7ff0000000000001L, 0xfff8000000001234L, 0x8000000000000000L, 1);
            case FLOAT32 -> lanes(4, 0x7f800001L, 0xffc01234L, 0x80000000L, 1);
            case BFLOAT16 -> lanes(2, 0x7f81, 0xffc1, 0x8000, 1);
            case FLOAT16 -> lanes(2, 0x7c01, 0xfe01, 0x8000, 1);
            case FLOAT8_E4M3, FLOAT8_E5M2 -> new byte[] {(byte) 0xff, (byte) 0x80, 1, 0x7f};
            case INT32 -> lanes(4, Integer.MIN_VALUE, Integer.MAX_VALUE, -1, 0);
            case INT64 -> lanes(8, Long.MIN_VALUE, Long.MAX_VALUE, -1, 0);
            case BOOL -> new byte[] {0, 1, 1, 0};
        };
    }

    private static byte[] lanes(int width, long... values) {
        ByteBuffer buffer = ByteBuffer.allocate(width * values.length).order(ByteOrder.nativeOrder());
        for (long value : values) {
            switch (width) {
                case 8 -> buffer.putLong(value);
                case 4 -> buffer.putInt((int) value);
                case 2 -> buffer.putShort((short) value);
                default -> throw new AssertionError(width);
            }
        }
        return buffer.array();
    }

    private static ArtifactLimits limits(long file, int objects, int elements, int string, long strings,
                                         int depth, int rank, CheckpointLimits state) {
        return new ArtifactLimits(file, objects, elements, string, strings, depth, rank, state);
    }

    private static int checkpointOffset(byte[] wire) {
        int offset = indexOf(wire, "SYNSTATE".getBytes(StandardCharsets.US_ASCII));
        assertTrue(offset > 12);
        return offset;
    }

    private static int indexOf(byte[] bytes, byte[] marker) {
        outer: for (int index = 0; index <= bytes.length - marker.length; index++) {
            for (int part = 0; part < marker.length; part++) {
                if (bytes[index + part] != marker[part]) continue outer;
            }
            return index;
        }
        return -1;
    }

    private static byte[] resign(byte[] bytes, int start) throws Exception {
        byte[] digest = MessageDigest.getInstance("SHA-256").digest(Arrays.copyOfRange(bytes, start, bytes.length - 32));
        System.arraycopy(digest, 0, bytes, bytes.length - 32, 32);
        return bytes;
    }

    private static void resignCheckpoint(byte[] wire) throws Exception {
        int end = wire.length - 64;
        var digest = MessageDigest.getInstance("SHA-256");
        digest.update(wire, checkpointOffset(wire), end - checkpointOffset(wire));
        System.arraycopy(digest.digest(), 0, wire, end, 32);
    }

    private void assertChildren(Path... expected) throws IOException {
        try (var children = Files.list(directory)) {
            assertEquals(Arrays.stream(expected).sorted().toList(), children.sorted().toList());
        }
    }
}
