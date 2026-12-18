package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.checkpoint.CheckpointLimits;
import io.github.pho001.synaptik.artifact.internal.LegacyV22Fixture;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.ForwardMode;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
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
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.training.Adam;
import io.github.pho001.synaptik.training.AdamW;
import io.github.pho001.synaptik.training.LossScaling;
import io.github.pho001.synaptik.training.ParameterGroup;
import io.github.pho001.synaptik.training.Sgd;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.IOException;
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

import static io.github.pho001.synaptik.artifact.internal.LegacyV22Fixture.historicalSequence;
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

    @Test void legacyInspectionCannotSilentlyDiscardAuthoredUseIdentities() throws IOException {
        var model = Model.builder().input(DataType.FLOAT32, 2).named("pass").identity().build();
        var input = Tensor.input(model.inputDescriptor());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(model.forward(input))).withInputs(List.of(input)),
                model.schema(), Map.of(), Map.of());
        var pass = new ModelStructure(new LayerInfo("pass", "identity", model.inputDescriptors(), model.outputDescriptors(),
                List.of()), List.of(), Map.of());
        var declaration = historicalSequence(model, List.of(pass), Map.of("precision", "FLOAT32"));
        var legacy = new ModelProgram(graph, Optional.empty(), Map.of(), Optional.empty(), Optional.of(declaration));
        var path = directory.resolve("legacy-inspection.synmodel");
        var artifact = new ModelArtifact(legacy, model.initialState());
        LegacyV22Fixture.save(path, artifact);
        assertEquals(legacy.structure(), ArtifactMigration.load(path).program().structure());

        var current = directory.resolve("native.synmodel");
        assertThrows(IOException.class, () -> Artifacts.save(current, artifact));
        assertThrows(IOException.class, () ->
                Artifacts.writeTo(new ByteArrayOutputStream(), artifact, ArtifactLimits.defaults()));
        assertFalse(Files.exists(current));
        ArtifactMigration.migrate(path, current);
        var migrated = Artifacts.load(current).program();
        assertTrue(migrated.structure().isEmpty());
        assertEquals("pass", migrated.source().orElseThrow().structure().children().getFirst().layer().name());

        var authored = model.source().orElseThrow().structure();
        var mixed = new ModelStructure(declaration.layer(), List.of(authored), declaration.attributes());
        for (var tree : List.of(authored, mixed)) {
            var failure = assertThrows(IllegalArgumentException.class, () -> new ModelProgram(graph, Optional.empty(),
                    Map.of(), Optional.empty(), Optional.of(tree)));
            assertTrue(failure.getMessage().contains("authored node"), failure::getMessage);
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
        var portable = new ModelProgram(program.inference(), program.training(), program.dimensions());
        assertEquals(expected, Artifacts.programFingerprint(portable));
        Artifacts.save(file, new ModelArtifact(portable, source.state()));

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

    @Test void programFingerprintCoversTrainingLossAndDropoutWithoutInferenceChanges() {
        var original = dropoutProgram(.25, false);
        var shiftedLoss = dropoutProgram(.25, true);
        var differentDropout = dropoutProgram(.5, false);
        assertEquals(original.inference(), shiftedLoss.inference());
        assertEquals(original.inference(), differentDropout.inference());

        String fingerprint = Artifacts.programFingerprint(original);
        assertNotEquals(fingerprint, Artifacts.programFingerprint(shiftedLoss));
        assertNotEquals(fingerprint, Artifacts.programFingerprint(differentDropout));
    }

    private static ModelProgram dropoutProgram(double probability, boolean shiftLoss) {
        var model = Model.builder().input(DataType.FLOAT32, 2).seed(41)
                .named("project").linear(2).named("drop").dropout(probability).build();
        var input = Tensor.input(model.inputDescriptor());
        var inferenceInputs = new ArrayList<>(List.of(input));
        for (var entry : model.schema().entries()) inferenceInputs.add(model.stateInputs().get(entry.name()));
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(model.forward(input))).withInputs(inferenceInputs),
                model.schema(), model.stateInputs(), Map.of());

        var forward = model.forward(input, ForwardMode.TRAINING);
        var output = forward.output();
        var loss = output.mul(output).mean();
        if (shiftLoss) loss = loss.add(ScalarValue.float32(1));
        var request = new TrainingRequest(loss, List.of(input), model.schema(), model.stateInputs(),
                model.trainableParameters(), forward.updates(), Optional.empty());
        return new ModelProgram(inference, Optional.of(TrainingStep.capture(request, new Sgd(.125))), Map.of());
    }

    public static final class FingerprintProbe {
        public static void main(String[] args) throws IOException {
            System.out.println(Artifacts.programFingerprint(Artifacts.load(Path.of(args[0])).program()));
        }
    }

    @Test void importsGenuineV1LayoutsAndPreservesRawStateOnV23Rewrite() throws Exception {
        Path legacy = directory.resolve("legacy.model");
        try (var input = getClass().getResourceAsStream("/legacy/model-v1.synmodel")) {
            assertNotNull(input);
            Files.copy(input, legacy);
        }
        assertEquals(1, ByteBuffer.wrap(Files.readAllBytes(legacy)).getInt(8));
        var refusal = assertThrows(IOException.class, () -> Artifacts.load(legacy));
        assertTrue(refusal.getMessage().contains("V1") && refusal.getMessage().contains("ArtifactMigration"));
        var imported = ArtifactMigration.load(legacy);
        assertTrue(imported.program().training().orElseThrow().metrics().isEmpty());
        assertTrue(imported.program().evaluation().isEmpty());
        assertTrue(imported.program().structure().isEmpty());
        assertInstanceOf(AdamW.class, imported.program().training().orElseThrow().optimizer());
        assertTrue(imported.program().training().orElseThrow().lossScaling().isPresent());
        Path migrated = directory.resolve("migrated.model");
        ArtifactMigration.migrate(legacy, migrated);
        assertEquals(23, ByteBuffer.wrap(Files.readAllBytes(migrated)).getInt(Long.BYTES));
        var restored = Artifacts.load(migrated);
        assertEquals(imported.program(), restored.program());
        assertTrue(restored.program().source().isEmpty());
        for (var entry : imported.state().schema().entries()) {
            assertArrayEquals(bytes(imported.state(), entry.name()), bytes(restored.state(), entry.name()));
        }
        // A current document cannot masquerade as V1 merely by changing the frame version.
        byte[] wrongLayout = Files.readAllBytes(migrated);
        ByteBuffer.wrap(wrongLayout).putInt(8, 1);
        Files.write(migrated, resign(wrongLayout, 0));
        assertThrows(IOException.class, () -> ArtifactMigration.load(migrated));
    }

    @Test void migrationRejectsInPlaceAndHardLinkedDestinations() throws Exception {
        Path legacy = directory.resolve("legacy.synmodel");
        try (var input = getClass().getResourceAsStream("/legacy/model-v1.synmodel")) {
            assertNotNull(input);
            Files.copy(input, legacy);
        }
        byte[] original = Files.readAllBytes(legacy);
        Path hardLink = Files.createLink(directory.resolve("alias.synmodel"), legacy);
        for (Path destination : List.of(legacy, hardLink)) {
            var failure = assertThrows(IOException.class, () -> ArtifactMigration.migrate(legacy, destination));
            assertTrue(failure.getMessage().contains("aliases legacy artifact input"), failure::getMessage);
            assertArrayEquals(original, Files.readAllBytes(legacy));
            assertArrayEquals(original, Files.readAllBytes(destination));
        }
    }

    @Test void roundTripsNamedMetricsAndEvaluationAndStripsBothForInference() throws Exception {
        var parameter = entry("weight", StateRole.PARAMETER, DataType.FLOAT64, Shape.scalar());
        var schema = new StateSchema(List.of(parameter));
        var request = request(schema, "weight");
        var step = TrainingStep.capture(request.withMetrics(Map.of("loss",
                new MetricValue(request.loss(), Tensor.scalar(ScalarValue.int64(1))))), new Sgd(0.1));
        var trainingGraph = step.graph();
        var evaluation = new EvaluationProgram(metricGraph(), List.of("loss"));
        var program = new ModelProgram(identity(schema, false, 1), Optional.of(step), Map.of(),
                Optional.of(evaluation));
        var artifact = new ModelArtifact(program, step.initialState(StateSnapshot.of(schema,
                Map.of("weight", lanes(8, Long.MIN_VALUE)))));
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
        assertThrows(IllegalArgumentException.class, () -> new TrainingStep(trainingGraph, schema,
                step.optimizer(), step.parameters(), step.lossScaling(), List.of(), step.learningRate(),
                step.parameterGroups(), step.accumulationClear()));
    }

    private static StatefulGraph metricGraph() {
        var values = new ArrayList<GraphValue>();
        var ports = new ArrayList<ValueId>();
        for (var type : List.of(DataType.FLOAT64, DataType.INT64)) {
            var id = new ValueId(values.size());
            values.add(new GraphValue(id, new TensorDescriptor(type, Shape.scalar())));
            ports.add(id);
        }
        return new StatefulGraph(new CapturedGraph(new Graph(values, List.of(), ports, ports), ports, List.of()),
                new StateSchema(List.of()), List.of(), ports.size());
    }

    private static TrainingRequest request(StateSchema schema, String parameter) {
        var inputs = new LinkedHashMap<String, Tensor>();
        for (var entry : schema.entries()) inputs.put(entry.name(), Tensor.input(entry.descriptor()));
        var weight = inputs.get(parameter);
        var loss = switch (weight.descriptor().dataType()) {
            case FLOAT8_E4M3, FLOAT8_E5M2 -> weight.cast(DataType.FLOAT32);
            default -> weight;
        };
        return new TrainingRequest(loss, List.of(), schema, inputs, List.of(parameter));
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
        assertEquals(23, ByteBuffer.wrap(wire).getInt(Long.BYTES));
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
            String name = "optimizer/sgd-other";
            var parameter = entry(name, StateRole.PARAMETER, DataType.FLOAT64, Shape.scalar());
            var modelSchema = new StateSchema(List.of(parameter));
            var request = request(modelSchema, name).withLossScaling(LossScaling.dynamic());
            var step = TrainingStep.capture(request, optimizer);
            var program = new ModelProgram(identity(modelSchema, false, 1), Optional.of(step), Map.of());
            var initial = step.initialState(StateSnapshot.of(modelSchema, Map.of(name, lanes(8, Long.MIN_VALUE))));
            String moment = (optimizer instanceof Sgd ? "optimizer/sgd/momentum/" : "optimizer/adamw/first/") + name;
            var values = new HashMap<String, byte[]>();
            for (var entry : initial.schema().entries()) values.put(entry.name(), bytes(initial, entry.name()));
            values.put(moment, lanes(8, 0x7ff0000000000001L));
            values.put("training/loss_scale/scale", lanes(4, Float.floatToRawIntBits(128)));
            values.put("training/loss_scale/finite_steps", lanes(8, 4));
            var state = StateSnapshot.of(initial.schema(), values);
            Path path = directory.resolve(optimizer instanceof Sgd ? "sgd.model" : "adam.model");
            Artifacts.save(path, new ModelArtifact(program, state));
            ModelArtifact loaded = Artifacts.load(path);
            assertEquals(program, loaded.program());
            assertEquals(optimizer, loaded.program().training().orElseThrow().optimizer());
            assertEquals(List.of(name), loaded.program().training().orElseThrow().parameters());
            assertEquals(Optional.of(LossScaling.dynamic()), loaded.program().training().orElseThrow().lossScaling());
            assertArrayEquals(bytes(state, moment), bytes(loaded.state(), moment));
            ModelArtifact inference = loaded.inferenceOnly();
            assertTrue(inference.program().training().isEmpty());
            assertEquals(modelSchema, inference.state().schema());
            assertArrayEquals(bytes(state, name), bytes(inference.state(), name));
            assertThrows(IllegalArgumentException.class, () -> inference.state().data(moment));
            Artifacts.save(path, inference);
            assertEquals(inference.program(), Artifacts.load(path).program());
        }
    }

    @Test void rejectsAdamMetadataOnAnSgdGraphAtConstructionAndDuringMigration() throws Exception {
        var weight = entry("w", StateRole.PARAMETER, DataType.FLOAT32, Shape.scalar());
        var model = new StateSchema(List.of(weight));
        var sgd = TrainingStep.capture(request(model, "w"), new Sgd(.125));
        var adam = new Adam(.125, 0, 0, 1, 0);
        var failure = assertThrows(IllegalArgumentException.class, () ->
                new TrainingStep(sgd.graph(), model, adam, sgd.parameters(), sgd.lossScaling(),
                        sgd.metrics(), sgd.learningRate(), sgd.parameterGroups(), sgd.accumulationClear()));
        assertTrue(failure.getMessage().contains("optimizer/adam/step"), failure::getMessage);
        try (var source = getClass().getResourceAsStream("/invalid/sgd-as-adam.synmodel")) {
            assertNotNull(source);
            var file = directory.resolve("sgd-as-adam.synmodel");
            Files.copy(source, file);
            var onDisk = assertThrows(IOException.class, () -> ArtifactMigration.load(file));
            requireWrongOptimizer(onDisk);
            try (var stream = Files.newInputStream(file)) {
                var inStream = assertThrows(IOException.class, () ->
                        ArtifactMigration.readFrom(stream, Files.size(file), ArtifactLimits.defaults()));
                requireWrongOptimizer(inStream);
            }
        }
    }

    private static void requireWrongOptimizer(IOException failure) {
        Throwable root = failure;
        while (root.getCause() != null) root = root.getCause();
        assertInstanceOf(IllegalArgumentException.class, root);
        assertTrue(root.getMessage().contains("optimizer/adam/step"), root::getMessage);
    }

    @Test void validatesAuxiliaryMomentMasterDescriptorAndUpdateEvenWithNoGroups() {
        var weight = entry("w", StateRole.PARAMETER, DataType.FLOAT8_E4M3, Shape.scalar());
        var model = new StateSchema(List.of(weight));
        var optimizer = new Adam(.125, 0, 0, 1, 0);
        var captured = TrainingStep.capture(request(model, "w"), optimizer);
        String master = "optimizer/adam/master/w", second = "optimizer/adam/second/w";
        assertEquals(DataType.FLOAT32, captured.schema().entry(master).descriptor().dataType());

        var noMoment = new StateSchema(captured.schema().entries().stream().filter(slot -> !slot.name().equals(second)).toList());
        var missing = assertThrows(IllegalArgumentException.class, () ->
                new TrainingStep(auxiliaryCandidate(noMoment), model, optimizer, captured.parameters(),
                        Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty()));
        assertTrue(missing.getMessage().contains(second), missing::getMessage);

        var wrongMaster = new StateSchema(captured.schema().entries().stream()
                .map(slot -> slot.name().equals(master) ? new StateEntry(master, StateRole.BUFFER, weight.descriptor()) : slot)
                .toList());
        var dtype = assertThrows(IllegalArgumentException.class, () ->
                new TrainingStep(auxiliaryCandidate(wrongMaster), model, optimizer, captured.parameters(),
                        Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty()));
        assertEquals("Invalid generated training slot: " + master, dtype.getMessage());

        var graph = captured.graph();
        var bindings = new ArrayList<>(graph.bindings());
        int index = graph.schema().indexOf(second);
        bindings.set(index, new StateBinding(bindings.get(index).inputIndex(), OptionalInt.empty()));
        var readOnlyMoment = new StatefulGraph(graph.graph(), graph.schema(), bindings, graph.forwardOutputCount());
        var update = assertThrows(IllegalArgumentException.class, () ->
                new TrainingStep(readOnlyMoment, model, optimizer, captured.parameters(),
                        Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty()));
        assertEquals("Invalid generated training slot update: " + second, update.getMessage());
    }

    @Test void bfloat16MomentumInventoryFollowsDirectRoundingOnBothSidesOfZero() throws Exception {
        var model = new StateSchema(List.of(entry("w", StateRole.PARAMETER, DataType.BFLOAT16, Shape.scalar())));
        var request = request(model, "w");
        var initial = StateSnapshot.of(model, Map.of("w", lanes(2, 0x3F80)));
        double midpoint = 0x1p-134;
        var zero = new Sgd(.125, midpoint, 0);
        var nonzero = new Sgd(.125, Math.nextUp(midpoint), 0);
        String slot = "optimizer/sgd/momentum/w";
        for (var optimizer : List.of(zero, nonzero)) {
            var step = TrainingStep.capture(request, optimizer);
            var artifact = new ModelArtifact(new ModelProgram(identity(model, false, 1), Optional.of(step), Map.of()),
                    step.initialState(initial));
            var file = directory.resolve("bfloat16-momentum.synmodel");
            Artifacts.save(file, artifact);
            var reopened = Artifacts.load(file);
            boolean needsBuffer = optimizer.equals(nonzero);
            assertEquals(needsBuffer, step.schema().entries().stream().anyMatch(entry -> entry.name().equals(slot)));
            assertEquals(needsBuffer, reopened.state().schema().entries().stream().anyMatch(entry -> entry.name().equals(slot)));
            if (needsBuffer) {
                var wrong = assertThrows(IllegalArgumentException.class, () ->
                        new TrainingStep(step.graph(), model, zero, step.parameters(), step.lossScaling(),
                                step.metrics(), step.learningRate(), step.parameterGroups(), step.accumulationClear()));
                assertTrue(wrong.getMessage().contains(slot), wrong::getMessage);
            }
        }
    }

    @Test void rejectsAMixtureOfDirectAndLegacyMomentumLayouts() {
        var w = Tensor.input(DataType.BFLOAT16, Shape.scalar());
        var v = Tensor.input(w.descriptor());
        var model = new StateSchema(List.of(new StateEntry("w", StateRole.PARAMETER, w.descriptor()),
                new StateEntry("v", StateRole.PARAMETER, v.descriptor())));
        var direct = new Sgd(.125, Math.nextUp(0x1p-134), 0);
        var zero = new Sgd(.125, 0x1p-134, 0);
        var request = new TrainingRequest(w.add(v), List.of(), model, Map.of("w", w, "v", v), List.of("w", "v"));
        var mixed = TrainingStep.capture(request.withParameterGroups(List.of(new ParameterGroup(List.of("v"), zero))), direct);
        var failure = assertThrows(IllegalArgumentException.class, () -> new TrainingStep(mixed.graph(), model,
                direct, mixed.parameters(), Optional.empty(), List.of(), Optional.empty(),
                List.of(new ParameterGroup(List.of("v"), direct)), Optional.empty()));
        assertTrue(failure.getMessage().contains("optimizer/groups/0/sgd/momentum/v"), failure::getMessage);
    }

    @Test void reopensAndPreservesLegacyBfloat16SgdWithNoMomentumSlot() throws Exception {
        byte[] legacy;
        try (var source = getClass().getResourceAsStream("/legacy/bfloat16-sgd-momentum.synmodel")) {
            assertNotNull(source);
            legacy = source.readAllBytes();
        }
        var file = directory.resolve("legacy-bfloat16-momentum.synmodel");
        Files.write(file, legacy);
        var reopened = ArtifactMigration.load(file);
        var frozen = reopened.program().training().orElseThrow();
        assertEquals(new Sgd(.125, Math.nextUp(0x1p-134), 0), frozen.optimizer());
        assertThrows(IllegalArgumentException.class, () -> reopened.state().data("optimizer/sgd/momentum/w"));
        var rebuilt = TrainingStep.capture(request(frozen.modelSchema(), "w"), frozen.optimizer());
        assertEquals(DataType.BFLOAT16, rebuilt.schema().entry("optimizer/sgd/momentum/w").descriptor().dataType());

        var nesterov = ((Sgd) frozen.optimizer()).nesterov(true);
        var capturedNesterov = TrainingStep.capture(request(frozen.modelSchema(), "w"), nesterov);
        assertEquals(DataType.BFLOAT16, capturedNesterov.schema().entry("optimizer/sgd/momentum/w").descriptor().dataType());
        var impossibleLegacy = assertThrows(IllegalArgumentException.class, () -> new TrainingStep(frozen.graph(),
                frozen.modelSchema(), nesterov, frozen.parameters(), frozen.lossScaling(), frozen.metrics(),
                frozen.learningRate(), frozen.parameterGroups(), frozen.accumulationClear()));
        assertEquals("Nesterov is invalid after BFLOAT16 rounding", impossibleLegacy.getMessage());

        var migrated = directory.resolve("migrated-bfloat16-momentum.synmodel");
        ArtifactMigration.migrate(file, migrated);
        var current = Artifacts.load(migrated);
        assertEquals(reopened.program(), current.program());
        for (var entry : reopened.state().schema().entries())
            assertArrayEquals(bytes(reopened.state(), entry.name()), bytes(current.state(), entry.name()));
        assertArrayEquals(legacy, Files.readAllBytes(file));
    }

    @Test void preservesASymbolicMomentUpdateAndItsSpecializationAcrossTheCodec() throws Exception {
        var weight = Tensor.input(DataType.FLOAT32, Shape.of(4));
        var model = new StateSchema(List.of(new StateEntry("w", StateRole.PARAMETER, weight.descriptor())));
        var optimizer = new Sgd(.125, .5, 0);
        var request = new TrainingRequest(weight.sum(), List.of(), model, Map.of("w", weight), List.of("w"));
        var step = TrainingStep.capture(request, optimizer);
        var dimension = new DynamicDimension("moment_extent");
        var moment = Tensor.input(step.schema().entry("optimizer/sgd/momentum/w").descriptor());
        var counter = Tensor.input(DataType.INT64, Shape.scalar());
        var captured = GraphCapture.capture(CaptureRequest.forward(List.of(request.loss(),
                moment.add(weight).reshape(Shape.ofDimensions(dimension)), counter.add(Tensor.scalar(ScalarValue.int64(1)))))
                .withInputs(List.of(moment, counter, weight)));
        var graph = new StatefulGraph(captured, step.schema(), List.of(
                new StateBinding(0, OptionalInt.of(1)), new StateBinding(1, OptionalInt.of(2)),
                new StateBinding(2, OptionalInt.empty())), 1);
        var training = new TrainingStep(graph, model, optimizer, List.of("w"),
                Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty());
        var program = new ModelProgram(identity(model, false, 1), Optional.of(training), Map.of(dimension, 4L));
        var state = step.initialState(StateSnapshot.of(model, Map.of("w", new byte[16])));
        var file = directory.resolve("symbolic-moment.synmodel");
        Artifacts.save(file, new ModelArtifact(program, state));
        assertEquals(program, Artifacts.load(file).program());
    }

    private static StatefulGraph auxiliaryCandidate(StateSchema schema) {
        var slots = new LinkedHashMap<String, Tensor>();
        for (var entry : schema.entries()) slots.put(entry.name(), Tensor.input(entry.descriptor()));
        var loss = slots.get("w").cast(DataType.FLOAT32);
        return StateCapture.capture(CaptureRequest.forward(List.of(loss)).withInputs(List.copyOf(slots.values())),
                schema, slots, slots);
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
        for (int version : new int[] {21, 99}) {
            byte[] corrupt = valid.clone();
            ByteBuffer.wrap(corrupt).putInt(8, version);
            assertRejectedByReaders(path, resign(corrupt, 0), version == 21 ? "requires ArtifactMigration" : "Unsupported artifact version");
        }
        byte[] checksum = valid.clone();
        checksum[checksum.length - 1] ^= 1;
        assertRejectedByReaders(path, checksum, "Artifact checksum mismatch");
        byte[] payload = valid.clone(); payload[payload.length - 65] ^= 1; corruptions.add(payload);
        corruptions.add(Arrays.copyOf(valid, valid.length + 1));
        int checkpoint = checkpointOffset(valid);
        for (int length : new int[] {0, 7, 8, 11, 12, 13, checkpoint - 1, checkpoint,
                checkpoint + 8, checkpoint + 16, valid.length - 65, valid.length - 33, valid.length - 1}) {
            corruptions.add(Arrays.copyOf(valid, length));
        }
        for (byte[] corrupt : corruptions) assertRejectedByReaders(path, corrupt, null);
        // A stream can also end early despite its caller knowing the intended frame size.
        byte[] incomplete = Arrays.copyOf(valid, valid.length - 1);
        assertThrows(IOException.class,
                () -> Artifacts.readFrom(new ByteArrayInputStream(incomplete), valid.length, ArtifactLimits.defaults()));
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
        assertRejectedByReaders(path, resign(corrupt, 0), "Checkpoint SHA-256 mismatch");
    }

    @Test void validatesWholeChecksumEvenWhenInnerChecksumIsRecomputed() throws Exception {
        Path path = directory.resolve("outer-corrupt.model");
        Artifacts.save(path, oneValue());
        byte[] corrupt = Files.readAllBytes(path);
        corrupt[corrupt.length - 65] ^= 1;
        resignCheckpoint(corrupt);
        assertRejectedByReaders(path, corrupt, "Artifact checksum mismatch");
    }

    @Test void identifiesTheCanonicalSlotWithAnIncompatibleRoleAndValidChecksums() throws Exception {
        Path path = directory.resolve("snapshot-slot.model");
        Artifacts.save(path, oneValue());
        var entry = Artifacts.load(path).state().schema().entry("weight");
        assertEquals(StateRole.PARAMETER, entry.role());
        byte[] corrupt = Files.readAllBytes(path);
        int nameStart = checkpointOffset(corrupt) + 8 + 3 * Integer.BYTES; // magic, version, count, name length
        int roleOffset = nameStart + entry.name().length();
        var wire = ByteBuffer.wrap(corrupt);
        assertEquals(1, wire.getInt(roleOffset)); // SYNSTATE V1 PARAMETER
        wire.putInt(roleOffset, 2); // SYNSTATE V1 BUFFER
        resignCheckpoint(corrupt);
        assertRejectedByReaders(path, resign(corrupt, 0), "State schema mismatch: weight");
    }

    @Test void rejectsIncompatibleNestedSchemaVersionAndHostileLengthsWithValidChecksums() throws Exception {
        Path path = directory.resolve("schema.model");
        Artifacts.save(path, oneValue());
        byte[] valid = Files.readAllBytes(path);
        int state = checkpointOffset(valid);
        var corruptions = new ArrayList<byte[]>();
        byte[] version = valid.clone(); ByteBuffer.wrap(version).putInt(state + 8, 99);
        resignCheckpoint(version);
        assertRejectedByReaders(path, resign(version, 0), "Unsupported checkpoint version");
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
        byte[] encoded = Files.readAllBytes(good);
        long size = encoded.length;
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
            assertThrows(IOException.class, () -> Artifacts.open(good, limit));
            assertThrows(IOException.class, () -> Artifacts.readFrom(new ByteArrayInputStream(encoded), size, limit));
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
        assertThrows(IllegalArgumentException.class, () -> new TrainingStep(graph, schema, new Sgd(0.1),
                List.of(), Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty()));
        assertThrows(IllegalArgumentException.class, () -> new TrainingStep(graph, schema, new Sgd(0.1),
                List.of("buffer"), Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty()));
        assertThrows(IllegalArgumentException.class, () -> new TrainingStep(graph, schema, new Sgd(0.1),
                List.of("weight", "weight"), Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty()));
        var wrongLoss = new StateSchema(List.of(entry("weight", StateRole.PARAMETER, DataType.INT32, Shape.scalar())));
        assertThrows(IllegalArgumentException.class, () -> new TrainingStep(identity(wrongLoss, false, 1), wrongLoss,
                new Sgd(0.1), List.of("weight"), Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty()));
        var vectorWeight = Tensor.input(DataType.FLOAT32, Shape.of(1));
        var vectorModel = new StateSchema(List.of(new StateEntry("weight", StateRole.PARAMETER, vectorWeight.descriptor())));
        var optimizer = new Sgd(0.1);
        var vectorStep = TrainingStep.capture(new TrainingRequest(vectorWeight.sum(), List.of(), vectorModel,
                Map.of("weight", vectorWeight), List.of("weight")), optimizer);
        var counter = Tensor.input(DataType.INT64, Shape.scalar());
        var vectorLossGraph = StateCapture.capture(CaptureRequest.forward(List.of(vectorWeight))
                .withInputs(List.of(vectorWeight, counter)), vectorStep.schema(),
                Map.of("weight", vectorWeight, "optimizer/sgd/step", counter),
                Map.of("optimizer/sgd/step", counter.add(Tensor.scalar(ScalarValue.int64(1)))));
        var vectorFailure = assertThrows(IllegalArgumentException.class, () ->
                new TrainingStep(vectorLossGraph, vectorModel, optimizer, List.of("weight"), Optional.empty(),
                        List.of(), Optional.empty(), List.of(), Optional.empty()));
        assertEquals("training loss must be a floating scalar", vectorFailure.getMessage());
        var selected = new ArrayList<>(List.of("weight"));
        var step = TrainingStep.capture(request(schema, "weight"), new Sgd(0.1));
        var training = new TrainingStep(step.graph(), schema, step.optimizer(), selected, Optional.empty(),
                List.of(), Optional.empty(), List.of(), Optional.empty());
        selected.clear();
        assertEquals(List.of("weight"), training.parameters());
        assertThrows(UnsupportedOperationException.class, () -> training.parameters().clear());
        var program = new ModelProgram(graph, Optional.of(training), Map.of());
        assertThrows(IllegalArgumentException.class, () -> new ModelArtifact(program,
                StateSnapshot.of(new StateSchema(List.of()), Map.of())));
        var conflicting = new StateSchema(List.of(entry("weight", StateRole.BUFFER, DataType.FLOAT32, Shape.scalar())));
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram(identity(conflicting, false, 1),
                Optional.of(training), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> new TrainingStep(writable, conflicting,
                new Sgd(0.1), List.of("weight"), Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty()));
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
        var modelSchema = new StateSchema(List.of(parameter));
        var step = TrainingStep.capture(request(modelSchema, "weight"), new Sgd(0.1, 0.9, 0));
        String moment = "optimizer/sgd/momentum/weight";
        var slotSchema = new StateSchema(List.of(step.schema().entry(moment)));
        var program = new ModelProgram(identity(slotSchema, false, 1), Optional.of(step), Map.of());
        var artifact = new ModelArtifact(program, StateSnapshot.of(step.schema(),
                Map.of("weight", lanes(8, 1), moment, lanes(8, Long.MIN_VALUE), "optimizer/sgd/step", lanes(8, 0))));
        Path path = directory.resolve("advanced.model");
        Artifacts.save(path, artifact);
        var inference = Artifacts.load(path).inferenceOnly();
        assertEquals(slotSchema, inference.program().schema());
        assertEquals(slotSchema, inference.state().schema());
        assertArrayEquals(lanes(8, Long.MIN_VALUE), bytes(inference.state(), moment));
    }

    @Test void resetKeepsExtraPredictionStateAndResetsTheOptimizerStep() {
        var parameter = entry("weight", StateRole.PARAMETER, DataType.FLOAT32, Shape.scalar());
        var calibration = entry("calibration", StateRole.BUFFER, DataType.FLOAT32, Shape.scalar());
        var sourceOnly = entry("source/offset", StateRole.BUFFER, DataType.FLOAT32, Shape.scalar());
        var step = entry("optimizer/sgd/step", StateRole.BUFFER, DataType.INT64, Shape.scalar());
        var inferenceSchema = new StateSchema(List.of(parameter, calibration));
        var full = new StateSchema(List.of(parameter, calibration, sourceOnly, step));
        var training = new TrainingStep(identity(full, true, 1), new StateSchema(List.of(parameter)),
                new Sgd(.1), List.of(parameter.name()), Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty());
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
        var training = new TrainingStep(identity(full, true, 1), model,
                new Sgd(.1), List.of(parameter.name()), Optional.empty(), List.of(), Optional.empty(), List.of(), Optional.empty());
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
        var sgd = TrainingStep.capture(request(schema, "weight"), new Sgd(.1));
        var failure = assertThrows(IllegalArgumentException.class, () -> new TrainingStep(sgd.graph(),
                schema, sgd.optimizer(), sgd.parameters(), Optional.of(LossScaling.dynamic()), List.of(), Optional.empty(),
                List.of(), Optional.empty()));
        assertTrue(failure.getMessage().contains("training/loss_scale/scale"), failure::getMessage);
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

    private static void assertRejectedByReaders(Path path, byte[] corrupt, String diagnostic) throws IOException {
        Files.write(path, corrupt);
        var loaded = assertThrows(IOException.class, () -> Artifacts.load(path));
        var opened = assertThrows(IOException.class, () -> Artifacts.open(path));
        var streamed = assertThrows(IOException.class, () -> Artifacts.readFrom(new ByteArrayInputStream(corrupt),
                corrupt.length, ArtifactLimits.defaults()));
        if (diagnostic != null) {
            for (var failure : List.of(loaded, opened, streamed))
                assertTrue(failure.getMessage().contains(diagnostic), failure::getMessage);
        }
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
            assertEquals(Arrays.stream(expected).sorted().toList(), children
                    .filter(child -> !child.getFileName().toString().equals(".synaptik-model-write.lock")).sorted().toList());
        }
    }
}
