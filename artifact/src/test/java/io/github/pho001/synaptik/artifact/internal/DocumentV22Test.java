package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.EvaluationProgram;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelPreparation;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.RunSection;
import io.github.pho001.synaptik.artifact.StatefulTraining;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.metrics.MetricValue;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataOutputStream;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class DocumentV22Test {
    private static final ArtifactLimits LIMITS = ArtifactLimits.defaults();
    private static final int SOURCE = 0;
    private static final int INFERENCE = 1;
    private static final int TRAINING = 2;
    private static final int EVALUATION = 3;
    private static final int STATEFUL = 4;
    private static final int DESCRIPTIONS = 5;
    private static final Dimension BATCH = new DynamicDimension("batch");
    @TempDir Path directory;

    @Test void refusesWholePhaseSwapsWithChecksummedDocumentsAndUnchangedSelection() throws Exception {
        var model = model(.25, false);
        var baseline = fixture(model, false, false);
        var loss = fixture(model, true, false);
        var metric = fixture(model, false, true);
        var prediction = fixture(model(.25, true), false, false);
        var base = admitted(baseline);
        var lossWire = admitted(loss);
        var metricWire = admitted(metric);
        var inferenceWire = admitted(prediction);
        assertArrayEquals(base.parts().get(SOURCE), lossWire.parts().get(SOURCE));
        assertArrayEquals(base.parts().get(SOURCE), metricWire.parts().get(SOURCE));
        assertArrayEquals(base.parts().get(TRAINING), metricWire.parts().get(TRAINING));
        checkSwap(base, inferenceWire, INFERENCE, "inference");
        checkSwap(base, lossWire, TRAINING, "training");
        checkSwap(base, metricWire, EVALUATION, "evaluation");

        var otherDropout = admitted(fixture(model(.5, false), false, false));
        assertArrayEquals(base.parts().get(INFERENCE), otherDropout.parts().get(INFERENCE));
        // Even the same executable with another source's receipt does not match this source.
        rejects(base.withReceipt(INFERENCE, otherDropout.receipt(INFERENCE)).bytes(), "inference");
        rejects(base.withReceipt(TRAINING, otherDropout.receipt(TRAINING))
                .withPart(TRAINING, otherDropout.parts().get(TRAINING)).bytes(), "training");
        rejects(base.withReceipt(EVALUATION, otherDropout.receipt(EVALUATION))
                .withPart(EVALUATION, otherDropout.parts().get(EVALUATION)).bytes(), "evaluation");
    }

    @Test void trainingOriginCommitsToOptimizerOrderButNotDisplayNames() throws Exception {
        var canonical = model(.25, false);
        var order = canonical.trainableParameters().reversed();
        var canonicalWire = admitted(fixture(canonical, false, false));
        var ordered = admitted(fixture(canonical.withTrainableParameters(order), false, false));
        assertArrayEquals(receipt("training", canonicalWire.parts().get(SOURCE), canonicalWire.parts().get(TRAINING)),
                canonicalWire.receipt(TRAINING));
        assertArrayEquals(canonicalWire.parts().get(SOURCE), ordered.parts().get(SOURCE));
        rejects(ordered.withPart(DESCRIPTIONS, canonicalWire.parts().get(DESCRIPTIONS)).bytes(), "training phase origin");

        var reopened = read(ordered.bytes());
        var program = reopened.program();
        var source = program.source().orElseThrow();
        var revision = ModelRevision.open(reopened);
        var encoder = revision.definition().children().getFirst().useId().orElseThrow();
        var renamed = admitted(revision.withUseName(encoder, "new-label").build(true).artifact());
        assertArrayEquals(ordered.receipt(TRAINING), renamed.receipt(TRAINING));
        assertArrayEquals(ordered.parts().get(TRAINING), renamed.parts().get(TRAINING));

        // Reusing the loaded receipt object and every admitted section must not bypass the writer check.
        var model = Model.fromSource(source, reopened.state().project(source.computation().schema()));
        var changed = model.withTrainableParameters(canonical.trainableParameters()).source();
        var stale = new ModelProgram(program.tensorInference(), program.training(), program.dimensions(),
                program.evaluation(), program.portNames(), program.metadata(), program.inputDefaults(),
                program.annotations(), program.structuredInference(), program.statefulTraining(), changed, program.phaseOrigins());
        var failure = assertThrows(IOException.class, () -> encode(new ModelArtifact(stale, reopened.state())));
        assertTrue(failure.getMessage().contains("training phase origin"), failure::getMessage);
    }

    @Test void rejectsMissingAddedCorruptAndInconsistentSectionsOnBothReadPaths() throws Exception {
        var original = fixture(model(.25, false), false, false);
        var baseline = admitted(original);
        var inferenceOnly = admitted(original.inferenceOnly());
        for (int section = INFERENCE; section <= EVALUATION; section++) {
            String phase = List.of("inference", "training", "evaluation").get(section - 1);
            rejects(baseline.withPart(section, new byte[0]).bytes(), phase);
            byte[] corrupt = baseline.parts().get(section).clone();
            corrupt[0] = 127;
            rejects(baseline.withPart(section, corrupt).bytes(), phase);
            var intact = baseline.parts().get(section);
            rejects(baseline.withPart(section, Arrays.copyOf(intact, intact.length + 1)).bytes(), phase);
            rejects(baseline.withReceipt(section, new byte[32]).bytes(), phase);
            if (section != INFERENCE) {
                rejects(inferenceOnly.withPart(section, baseline.parts().get(section)).bytes(), phase);
                rejects(inferenceOnly.withReceipt(section, baseline.receipt(section)).bytes(), phase);
            }
        }
        var noInferenceDeclaration = baseline.withoutDeclaration(INFERENCE);
        rejects(noInferenceDeclaration.bytes(), "inference");
        var phaseOffset = baseline.offset(TRAINING);
        for (long size : new long[] {-1, Long.MAX_VALUE}) {
            var corrupt = baseline.bytes();
            ByteBuffer.wrap(corrupt).putLong(phaseOffset, size);
            rejects(resign(corrupt), "training");
        }
        byte[] badRunExtent = baseline.bytes();
        long impossible = badRunExtent.length;
        ByteBuffer.wrap(badRunExtent).putLong(baseline.offset(baseline.parts().size()), impossible);
        rejects(resign(badRunExtent), "run");

        var fixed = new ModelArtifact(original.program().withDimensions(Map.of(BATCH, 3L)), original.state());
        var fixedWire = admitted(fixed);
        assertNotEquals(original.program().phaseOrigins(), fixed.program().phaseOrigins());
        rejects(fixedWire.withPart(DESCRIPTIONS, baseline.parts().get(DESCRIPTIONS)).bytes(), "dimension bindings");
        rejects(fixedWire.withPart(INFERENCE, baseline.parts().get(INFERENCE)).bytes(), "inference");
    }

    @Test void rejectsGatherOutputAnchorPointingAtTheIndicesInput() throws Exception {
        var data = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(1));
        var model = Model.builder().inputExact(data).input("ids", indices)
                .named("selected").gather("ids", 0).build();
        var path = directory.resolve("gather.synmodel");
        Artifacts.save(path, ModelPreparation.inference(model, model.initialState()));
        var source = Artifacts.load(path).program().source().orElseThrow();
        var ids = source.inputs().stream().filter(input -> input.name().equals("ids")).findFirst().orElseThrow();
        var wrongResult = source.graph().inputs().get(ids.graphInputIndex());
        var wire = Wire.parse(Files.readAllBytes(path));
        var original = wire.parts().get(DESCRIPTIONS);
        var descriptions = (ProgramSections.DescriptionsV23) ProgramCodec.readPart(new ByteArrayInputStream(original),
                ProgramSections.DescriptionsV23.class, original.length, new ProgramCodec.Budget(LIMITS),
                new ProgramCodec.Extents(), false, 23);
        var structure = descriptions.authoredStructure().orElseThrow();
        var children = new ArrayList<>(structure.children());
        var gather = children.getLast();
        assertEquals("selected", gather.layer().name());
        assertNotEquals(gather.layer().outputs().getFirst(), source.graph().value(wrongResult).descriptor());
        var anchor = gather.anchor().orElseThrow();
        children.set(children.size() - 1, new ModelStructure(gather.layer(), gather.children(), gather.attributes(),
                gather.useId(), gather.stateUses(), Optional.of(new ModelStructure.Anchor(anchor.region(), wrongResult))));
        var changed = new ModelStructure(structure.layer(), children, structure.attributes(), structure.useId(),
                structure.stateUses(), structure.anchor());
        var invalid = new ProgramSections.DescriptionsV23(Optional.of(changed), descriptions.metadata(),
                descriptions.annotations(), descriptions.ports(), descriptions.declaredDimensions(), Optional.empty());
        var encoded = new ByteArrayOutputStream();
        ProgramCodec.writePart(encoded, invalid, ProgramSections.DescriptionsV23.class, new ProgramCodec.Budget(LIMITS),
                new ProgramCodec.Extents(), false, false, false);

        // Only descriptions change: the admitted phase receipts and nested checkpoint stay intact.
        rejects(wire.withPart(DESCRIPTIONS, encoded.toByteArray()).bytes(), "Invalid anchor at selected.output");
    }

    @Test void validatesStatefulInterchangeSectionPresenceAndExtentWithoutAuthoredOrigins() throws Exception {
        var input = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(input)).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var inference = new ModelProgram(graph, Optional.empty(), Map.of());
        var step = new StatefulTraining.Step(graph, List.of("x"), List.of("y"));
        var stateful = inference.withStatefulTraining(new StatefulTraining(schema, Map.of(),
                List.of(new StatefulTraining.Algorithm("identity", Optional.empty(), Optional.of(step)))));
        var snapshot = StateSnapshot.of(schema, Map.of());
        var wire = admitted(new ModelArtifact(stateful, snapshot));
        var plain = admitted(new ModelArtifact(inference, snapshot));
        assertEquals(stateful, read(wire.bytes()).program());
        rejects(wire.withPart(STATEFUL, new byte[0]).bytes(), "stateful training");
        rejects(plain.withPart(STATEFUL, wire.parts().get(STATEFUL)).bytes(), "stateful training");
        var corrupt = wire.bytes();
        ByteBuffer.wrap(corrupt).putLong(wire.offset(STATEFUL), Long.MAX_VALUE);
        rejects(resign(corrupt), "stateful training");
    }

    @Test void doesNotBlessAProgramWithAnIndependentlySuppliedTrainingStep() throws Exception {
        var model = model(.25, false);
        var original = fixture(model, false, false);
        var changed = fixture(model, true, false);
        var program = original.program();
        var forged = new ModelProgram(program.tensorInference(), changed.program().training(), program.dimensions(),
                program.evaluation(), program.portNames(), program.metadata(), program.inputDefaults(),
                program.annotations(), program.structuredInference(), program.statefulTraining(), program.source(), program.phaseOrigins());
        assertThrows(IllegalArgumentException.class, () -> forged.withDimensions(Map.of(BATCH, 3L)));
        var file = directory.resolve("preserved.synmodel");
        var token = Artifacts.save(file, original);
        var failure = assertThrows(IOException.class, () -> Artifacts.replace(file, token, new ModelArtifact(forged, original.state())));
        assertTrue(failure.getMessage().contains("training phase origin"), failure::getMessage);
        assertEquals(token, Artifacts.open(file).version());
    }

    @ParameterizedTest
    @ValueSource(ints = {22, 23})
    void usesTheExactAdmittedSectionBytesWhenResavingWithNewPresentation(int version) throws Exception {
        var artifact = fixture(model(.25, false), false, false);
        var wire = admitted(artifact);
        var p = artifact.program();
        var encoded = new ByteArrayOutputStream();
        // Use the same typed payload with expanded definitions instead of references. Its
        // logical values are identical but a fresh serializer would choose different bytes.
        ProgramCodec.writePart(encoded, new ProgramSections.Inference(p.tensorInference(), p.structuredInference(),
                p.dimensions(), p.inputDefaults()), ProgramSections.Inference.class, new ProgramCodec.Budget(LIMITS),
                new ProgramCodec.Extents(), false, false, true);
        byte[] expanded = encoded.toByteArray();
        assertFalse(Arrays.equals(expanded, wire.parts().get(INFERENCE)));
        var revised = wire.withPart(INFERENCE, expanded)
                .withReceipt(INFERENCE, receipt("inference", wire.parts().get(SOURCE), expanded));
        ModelArtifact restored;
        if (version == 22) {
            var from = directory.resolve("expanded-v22.synmodel");
            var to = directory.resolve("expanded-v23.synmodel");
            Files.write(from, v22Descriptions(revised, p, Optional.empty()).bytes());
            ArtifactMigration.migrate(from, to);
            var converted = Wire.parse(Files.readAllBytes(to));
            for (int section = SOURCE; section <= EVALUATION; section++)
                assertArrayEquals(revised.parts().get(section), converted.parts().get(section));
            for (int phase = INFERENCE; phase <= EVALUATION; phase++)
                assertArrayEquals(revised.receipt(phase), converted.receipt(phase));
            restored = Artifacts.load(to);
        } else {
            restored = read(revised.bytes());
        }
        assertEquals(p.inference(), restored.program().inference());
        var described = restored.program().withMetadata(new ModelMetadata("description", "", "", "", 0, "",
                Map.of(), "", Map.of()));
        var rewritten = admitted(new ModelArtifact(described, restored.state()));
        assertArrayEquals(expanded, rewritten.parts().get(INFERENCE));
        assertArrayEquals(wire.parts().get(SOURCE), rewritten.parts().get(SOURCE));
        var projected = admitted(restored.inferenceOnly());
        assertArrayEquals(expanded, projected.parts().get(INFERENCE));
    }

    @Test void rejectsDescriptionsFromTheWrongDocumentVersion() throws Exception {
        var current = admitted(fixture(model(.25, false), false, false));
        assertEquals(935, ByteBuffer.wrap(current.parts().get(DESCRIPTIONS)).getInt(Byte.BYTES));

        // A V23 descriptions record cannot be admitted merely by asserting that the frame is V22.
        byte[] mislabeled = current.withVersion(22).bytes();
        var historicalFailure = assertThrows(IOException.class, () ->
                ArtifactMigration.readFrom(new ByteArrayInputStream(mislabeled), mislabeled.length, LIMITS));
        assertTrue(historicalFailure.getMessage().contains("descriptions"), historicalFailure::getMessage);

        try (var archived = getClass().getResourceAsStream("/legacy/authored-run-v22.synmodel")) {
            assertNotNull(archived);
            var legacyDescriptions = Wire.parse(archived.readAllBytes()).parts().get(DESCRIPTIONS);
            assertEquals(933, ByteBuffer.wrap(legacyDescriptions).getInt(Byte.BYTES));
            rejects(current.withPart(DESCRIPTIONS, legacyDescriptions).bytes(), "descriptions");
        }
    }

    @Test void rejectsV22WithBothAuthoredAndHistoricalHierarchies() throws Exception {
        var model = model(.25, false);
        var artifact = fixture(model, false, false);
        var hierarchy = LegacyV22Fixture.historicalSequence(model, List.of(), Map.of());
        var bytes = v22Descriptions(admitted(artifact), artifact.program(), Optional.of(hierarchy)).bytes();
        var failure = assertThrows(IOException.class, () ->
                ArtifactMigration.readFrom(new ByteArrayInputStream(bytes), bytes.length, LIMITS));
        assertTrue(failure.getMessage().contains("both authored and historical hierarchies"), failure::getMessage);
    }

    @Test void preservesUnknownDimensionIdentityAcrossSectionBoundaries() throws Exception {
        var axis = DimensionExpressions.unknown(1, Optional.empty());
        var input = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(axis));
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(input)).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var program = new ModelProgram(graph, Optional.empty(), Map.of(axis, 3L));
        var roundTrip = read(encode(new ModelArtifact(program, StateSnapshot.of(schema, Map.of())))).program();
        var key = roundTrip.dimensions().keySet().iterator().next();
        var decoded = roundTrip.inference().graph().graph();
        assertSame(key, decoded.value(decoded.inputs().getFirst()).descriptor().shape().dimensions().getFirst());
    }

    @Test void continuationBindingsUsePositionalIdentitiesForEquallyBoundAnonymousAxes() throws Exception {
        var rows = DimensionExpressions.unknown(1, Optional.empty());
        var columns = DimensionExpressions.unknown(1, Optional.empty());
        var descriptor = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(rows, columns));
        var input = Tensor.input(descriptor);
        var schema = new StateSchema(List.of());
        var graph = StateCapture.capture(CaptureRequest.forward(List.of(input)).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var hierarchy = new ModelStructure(new LayerInfo("identity", "Identity", List.of(descriptor),
                List.of(descriptor), List.of()), List.of(), Map.of());
        var bindings = new LinkedHashMap<Dimension, Long>();
        bindings.put(columns, 3L);
        bindings.put(rows, 3L);
        var program = new ModelProgram(graph, Optional.empty(), bindings);
        var reordered = new ModelProgram(graph, Optional.empty(), bindings.reversed());
        var artifact = new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
        var legacy = LegacyV22Fixture.encode(new ArtifactMigration.Archive(artifact, Optional.of(hierarchy)), LIMITS);
        var archive = ArtifactMigration.readFrom(new ByteArrayInputStream(legacy), legacy.length, LIMITS);

        byte[] expected = continuation(program, false);
        assertArrayEquals(expected, continuation(archive.model().program(), false));
        assertArrayEquals(expected, continuation(reordered, false));
        var path = directory.resolve("anonymous.synmodel");
        Artifacts.save(path, artifact);
        assertArrayEquals(expected, continuation(Artifacts.load(path).program(), false));

        assertFalse(Arrays.equals(continuation(program.withDimensions(Map.of(rows, 2L, columns, 3L)), false),
                continuation(program.withDimensions(Map.of(rows, 3L, columns, 2L)), false)));
    }

    @Test void continuationBindingsUseAxesDeclaredOnlyByEvaluation() throws Exception {
        var rows = DimensionExpressions.unknown(1, Optional.empty());
        var columns = DimensionExpressions.unknown(1, Optional.empty());
        var input = Tensor.input(DataType.FLOAT32, Shape.scalar());
        var desired = Tensor.input(DataType.FLOAT32, Shape.ofDimensions(rows, columns));
        var schema = new StateSchema(List.of());
        var inference = StateCapture.capture(CaptureRequest.forward(List.of(input)).withInputs(List.of(input)),
                schema, Map.of(), Map.of());
        var evaluation = StateCapture.capture(CaptureRequest.forward(List.of(input.add(desired.sum()),
                Tensor.scalar(ScalarValue.int64(1)))).withInputs(List.of(input, desired)), schema, Map.of(), Map.of());
        var metrics = Optional.of(new EvaluationProgram(evaluation, List.of("error")));
        var bindings = new LinkedHashMap<Dimension, Long>();
        bindings.put(columns, 3L);
        bindings.put(rows, 3L);
        var program = new ModelProgram(inference, Optional.empty(), bindings, metrics);
        var reordered = new ModelProgram(inference, Optional.empty(), bindings.reversed(), metrics);
        assertArrayEquals(continuation(program, true), continuation(reordered, true));
    }

    @Test void streamedRunRequiresAnExplicitBaseBeforePathPublication() throws Exception {
        var artifact = fixture(model(.25, false), false, false);
        var first = directory.resolve("original.synmodel");
        var token = Artifacts.save(first, artifact.withRunSection(new RunSection(new byte[] {1, 7, 3})));
        var streamed = read(Files.readAllBytes(first));
        var section = streamed.runSection().orElseThrow();
        assertTrue(section.directory().isEmpty());

        var elsewhere = Files.createDirectory(directory.resolve("other")).resolve("copy.synmodel");
        var failure = assertThrows(IOException.class, () -> Artifacts.save(elsewhere, streamed));
        assertTrue(failure.getMessage().contains("Associate a directory"), failure::getMessage);
        assertFalse(Files.exists(elsewhere));
        assertThrows(IOException.class, () -> Artifacts.replace(first, token, streamed));
        assertEquals(token, Artifacts.versionToken(first));

        var copy = directory.resolve("same-origin.synmodel");
        Artifacts.save(copy, streamed.withRunSection(section.atDirectory(directory.toRealPath())));
        assertArrayEquals(section.bytes(), Artifacts.load(copy).runSection().orElseThrow().bytes());
    }

    @Test void detectsRunOnlyChangesAndCoordinatesTwoWritersUsingTheSameToken() throws Exception {
        var artifact = fixture(model(.25, false), false, false);
        var file = directory.resolve("run.synmodel");
        var section = new byte[] {1, 7, 3};
        var version = Artifacts.replace(file, null, artifact.withRunSection(new RunSection(section)));
        var opened = Artifacts.open(file);
        assertEquals(version, opened.version());
        assertEquals(version, Artifacts.versionToken(file));
        section[0] = 99;
        var loaded = opened.artifact().runSection().orElseThrow();
        assertEquals(directory.toRealPath(), loaded.directory().orElseThrow());
        byte[] copy = loaded.bytes();
        copy[1] = 99;
        assertArrayEquals(new byte[] {1, 7, 3}, loaded.bytes());
        assertTrue(read(encode(opened.artifact())).runSection().orElseThrow().directory().isEmpty());
        var sameDirectory = directory.resolve("copy.synmodel");
        Artifacts.save(sameDirectory, opened.artifact());
        assertArrayEquals(loaded.bytes(), Artifacts.load(sameDirectory).runSection().orElseThrow().bytes());
        var elsewhere = Files.createDirectory(directory.resolve("another")).resolve(file.getFileName());
        assertThrows(IOException.class, () -> Artifacts.save(elsewhere, opened.artifact()));
        assertFalse(Files.exists(elsewhere));
        assertThrows(IOException.class, () -> Artifacts.replace(file, null, artifact));

        var start = new CountDownLatch(1);
        try (var workers = Executors.newFixedThreadPool(2)) {
            var left = workers.submit(() -> tryReplace(start, file, version, artifact, 27));
            var right = workers.submit(() -> tryReplace(start, directory.resolve("./run.synmodel"), version, artifact, 45));
            start.countDown();
            int a = left.get(5, TimeUnit.SECONDS);
            int b = right.get(5, TimeUnit.SECONDS);
            assertTrue((a == 0) ^ (b == 0));
            assertArrayEquals(new byte[] {(byte) (a + b)}, Artifacts.load(file).runSection().orElseThrow().bytes());
            assertThrows(IOException.class, () -> Artifacts.replace(file, opened.version(), opened.artifact()));
        }
    }

    private static int tryReplace(CountDownLatch start, Path file, String version, ModelArtifact artifact, int run)
            throws Exception {
        start.await();
        try {
            Artifacts.replace(file, version, artifact.withRunSection(new RunSection(new byte[] {(byte) run})));
            return run;
        } catch (IOException conflict) {
            assertTrue(conflict.getMessage().contains("changed on disk"), conflict::getMessage);
            return 0;
        }
    }

    private static Model model(double probability, boolean relu) {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(BATCH, new StaticDimension(1)));
        var builder = Model.builder().input(input)
                .seed(42).named("encoder").linear(1).named("regularize").dropout(probability);
        if (relu) builder.named("relu").relu();
        return builder.named("result").identity().build();
    }

    private static ModelArtifact fixture(Model model, boolean shift, boolean squared) {
        var target = model.outputDescriptors().getFirst();
        var objective = new ModelPreparation.Objective(0, target, (prediction, desired) -> {
            var delta = prediction.sub(desired);
            var loss = delta.mul(delta).mean();
            return shift ? loss.add(ScalarValue.float32(1)) : loss;
        }, Map.of());
        var evaluation = new ModelPreparation.Evaluation(0, target, Map.of("error", (prediction, desired) -> {
            var delta = prediction.sub(desired);
            var total = squared ? delta.mul(delta).sum() : delta.abs().sum();
            return new MetricValue(total, Tensor.scalar(ScalarValue.int64(1)));
        }));
        return ModelPreparation.training(model, model.initialState(), objective, Optional.of(evaluation),
                new Sgd(.125), false, Optional.empty());
    }

    private static byte[] continuation(ModelProgram program, boolean validation) throws IOException {
        var out = new ByteArrayOutputStream();
        Artifacts.writeContinuationFingerprint(out, program, LIMITS, validation);
        return out.toByteArray();
    }

    private void checkSwap(Wire left, Wire right, int section, String phase) throws Exception {
        assertFalse(Arrays.equals(left.parts().get(section), right.parts().get(section)));
        rejects(left.withPart(section, right.parts().get(section)).bytes(), phase);
        rejects(right.withPart(section, left.parts().get(section)).bytes(), phase);
    }

    private void rejects(byte[] bytes, String phase) throws IOException {
        var stream = assertThrows(IOException.class, () -> read(bytes));
        assertTrue(stream.getMessage().contains(phase), stream::getMessage);
        var path = directory.resolve("rejected.synmodel");
        Files.write(path, bytes);
        var file = assertThrows(IOException.class, () -> Artifacts.load(path));
        assertTrue(file.getMessage().contains(phase), file::getMessage);
        var opened = assertThrows(IOException.class, () -> Artifacts.open(path));
        assertTrue(opened.getMessage().contains(phase), opened::getMessage);
    }

    private static Wire admitted(ModelArtifact artifact) throws Exception {
        var bytes = encode(artifact);
        assertEquals(artifact.program().phaseOrigins(), read(bytes).program().phaseOrigins());
        return Wire.parse(bytes);
    }

    private static Wire v22Descriptions(Wire wire, ModelProgram program, Optional<ModelStructure> hierarchy)
            throws IOException {
        var descriptions = new ProgramSections.Descriptions(program.source().map(Model.Source::structure),
                hierarchy, program.metadata(), program.annotations(), program.portNames(), program.dimensions());
        var historical = new ByteArrayOutputStream();
        ProgramCodec.writePart(historical, descriptions, ProgramSections.Descriptions.class,
                new ProgramCodec.Budget(LIMITS), new ProgramCodec.Extents(), false, false, false);
        return wire.withPart(DESCRIPTIONS, historical.toByteArray()).withVersion(22);
    }

    private static byte[] encode(ModelArtifact artifact) throws IOException {
        var out = new ByteArrayOutputStream();
        Artifacts.writeTo(out, artifact, LIMITS);
        return out.toByteArray();
    }

    private static ModelArtifact read(byte[] wire) throws IOException {
        return Artifacts.readFrom(new ByteArrayInputStream(wire), wire.length, LIMITS);
    }

    private static byte[] receipt(String phase, byte[] source, byte[] body) throws Exception {
        var digest = MessageDigest.getInstance("SHA-256");
        byte[] sourceHash = digest.digest(source);
        byte[] phaseHash = digest.digest(body);
        digest.update(("synmodel-origin/v1/" + phase + '\0').getBytes(StandardCharsets.US_ASCII));
        digest.update(sourceHash);
        return digest.digest(phaseHash);
    }

    private static byte[] resign(byte[] bytes) throws Exception {
        var digest = MessageDigest.getInstance("SHA-256");
        digest.update(bytes, 0, bytes.length - 32);
        System.arraycopy(digest.digest(), 0, bytes, bytes.length - 32, 32);
        return bytes;
    }

    /** Independent framing manipulator: leaves the nested checkpoint and undeclared receipts untouched. */
    private record Wire(byte[] header, byte[][] receipts, List<byte[]> parts, byte[] tail) {
        static Wire parse(byte[] bytes) {
            var in = ByteBuffer.wrap(bytes);
            byte[] header = new byte[13];
            in.get(header);
            int flags = header[12];
            var receipts = new byte[4][];
            if ((flags & 1) != 0) {
                for (int phase = INFERENCE; phase <= EVALUATION; phase++) {
                    in.get(receipts[phase] = new byte[32]);
                }
            }
            var parts = new ArrayList<byte[]>();
            for (int section = 0; section < 7; section++) {
                byte[] part = new byte[Math.toIntExact(in.getLong())];
                in.get(part);
                parts.add(part);
            }
            return new Wire(header, receipts, List.copyOf(parts), Arrays.copyOfRange(bytes, in.position(), bytes.length));
        }

        int offset(int section) {
            int offset = header.length;
            for (byte[] receipt : receipts) if (receipt != null) offset += receipt.length;
            for (int index = 0; index < section; index++) offset += Long.BYTES + parts.get(index).length;
            return offset;
        }

        byte[] receipt(int section) { return receipts[section]; }

        Wire withReceipt(int section, byte[] value) {
            var changed = receipts.clone();
            changed[section] = value;
            return new Wire(header, changed, parts, tail);
        }

        Wire withPart(int section, byte[] body) {
            var changed = new ArrayList<>(parts);
            changed.set(section, body);
            return new Wire(header, receipts, changed, tail);
        }

        Wire withVersion(int version) {
            byte[] changed = header.clone();
            ByteBuffer.wrap(changed).putInt(Long.BYTES, version);
            return new Wire(changed, receipts, parts, tail);
        }

        Wire withoutDeclaration(int section) {
            byte[] changed = header.clone();
            changed[12] &= (byte) ~(1 << section);
            return new Wire(changed, receipts, parts, tail);
        }

        byte[] bytes() throws Exception {
            var bytes = new ByteArrayOutputStream();
            var out = new DataOutputStream(bytes);
            out.write(header);
            for (byte[] receipt : receipts) if (receipt != null) out.write(receipt);
            for (byte[] part : parts) {
                out.writeLong(part.length);
                out.write(part);
            }
            out.write(tail);
            return resign(bytes.toByteArray());
        }
    }
}
