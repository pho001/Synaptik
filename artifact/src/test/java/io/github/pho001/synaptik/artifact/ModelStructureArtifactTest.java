package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.LayerInfo;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.training.TrainingRequest;
import io.github.pho001.synaptik.training.TrainingStep;
import io.github.pho001.synaptik.training.optimizer.Sgd;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class ModelStructureArtifactTest {
    private static final ArtifactLimits LIMITS = ArtifactLimits.defaults();
    private static final Dimension BATCH = new DynamicDimension("batch");
    private static final TensorDescriptor PUBLIC = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(BATCH));
    private static final TensorDescriptor SCALAR = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
    private static final TensorDescriptor DEFAULT_VECTOR = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
    private static final StateSchema SCHEMA = new StateSchema(List.of(
            new StateEntry("shared", StateRole.PARAMETER, SCALAR),
            new StateEntry("dormant", StateRole.BUFFER, SCALAR)));

    @TempDir Path directory;

    @Test void explicitPortNamesRoundTripWithoutChangingDefaultNamesOrProfileIdentity() throws Exception {
        var unnamed = rawProgram();
        var defaulted = read(artifactBytes(new ModelArtifact(unnamed, state()))).program();
        assertTrue(defaulted.metadata().isEmpty());
        assertEquals(List.of("input_0"), defaulted.inputNames());
        assertEquals(List.of("output_0"), defaulted.outputNames());

        var inputs = new ArrayList<>(List.of("vstup_číslo"));
        var named = unnamed.withPortNames(inputs, List.of("scores"));
        inputs.clear();
        var restored = read(artifactBytes(new ModelArtifact(named, state()))).program();
        assertEquals(named, restored);
        assertTrue(restored.metadata().isEmpty());
        assertEquals(List.of("vstup_číslo"), restored.inputNames());
        assertEquals(Artifacts.programFingerprint(unnamed), Artifacts.programFingerprint(named));
        assertThrows(IllegalArgumentException.class, () -> unnamed.withPortNames(List.of(), List.of("scores")));
        assertThrows(IllegalArgumentException.class, () -> unnamed.withPortNames(List.of(""), List.of("scores")));
        assertThrows(IllegalArgumentException.class, () -> unnamed.withPortNames(List.of("input"), List.of("bad\nname")));
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram.PortNames(List.of("x", "x"), List.of()));
    }

    @Test void detachedSourceDescriptionRoundTripsWithoutChangingProfileIdentity() throws Exception {
        var properties = new LinkedHashMap<>(Map.of("locale", "čeština", "license", ""));
        var graphProperties = new HashMap<>(Map.of("layout", "NCHW"));
        var description = new ModelMetadata("classify", "Test exporter", "1.1", "example.org",
                Long.MAX_VALUE, "Model\nnotes", properties, "Graph\nnotes", graphProperties);
        var local = new HashMap<>(Map.of("locale", "app-only"));
        var configured = description.withApplicationProperties(local);
        local.clear();
        assertEquals(Map.of("locale", "app-only"), configured.applicationProperties());
        assertThrows(UnsupportedOperationException.class, () -> configured.applicationProperties().clear());
        assertEquals(description, configured.withApplicationProperties(Map.of()));
        properties.clear();
        graphProperties.clear();
        assertEquals(Map.of("locale", "čeština", "license", ""), description.properties());
        assertEquals(Map.of("layout", "NCHW"), description.graphProperties());
        assertThrows(UnsupportedOperationException.class, () -> description.properties().clear());
        assertThrows(UnsupportedOperationException.class, () -> description.graphProperties().clear());

        var raw = rawProgram();
        var described = raw.withMetadata(description);
        var named = described.withPortNames(List.of("image"), List.of("score"));
        for (var program : List.of(described, named, named.withMetadata(configured))) {
            var bytes = artifactBytes(new ModelArtifact(program, state()));
            var restored = read(bytes).program();
            assertEquals(program, restored);
            assertEquals(Artifacts.programFingerprint(raw), Artifacts.programFingerprint(restored));
            assertEquals(Artifacts.programFingerprint(raw), Artifacts.programFingerprint(program));
        }
    }

    @Test void defaultedInputsRoundTripAlongsideNamesAndMetadataWithoutChangingProfileIdentity() throws Exception {
        var raw = inputDefaultProgram();
        var named = raw.withPortNames(List.of("left", "right"), List.of("score"));
        var declarations = new ArrayList<>(List.of(new ModelProgram.InputDefault(1, "input_0", "defaults/a"),
                new ModelProgram.InputDefault(3, "café", "defaults/z")));
        var expectedDefaults = List.copyOf(declarations);
        var description = new ModelMetadata("defaulted", "", "", "", 0, "", Map.of("locale", "cs"), "", Map.of());
        var defaulted = named.withMetadata(description).withInputDefaults(declarations);
        declarations.clear();
        var revised = defaulted.withPortNames(List.of("x", "y"), List.of("result"));
        var state = StateSnapshot.of(raw.schema(), Map.of("defaults/a", new byte[Float.BYTES],
                "defaults/z", new byte[2 * Float.BYTES]));

        for (var program : List.of(defaulted, revised)) {
            byte[] bytes = artifactBytes(new ModelArtifact(program, state));
            var restored = read(bytes).program();
            assertEquals(program, restored);
            assertEquals(description, restored.metadata().orElseThrow());
            assertEquals(expectedDefaults, restored.inputDefaults());
            assertEquals(program.inputNames(), restored.inputNames());
            assertEquals(List.of(new ValueType.Tensor(SCALAR), new ValueType.Tensor(PUBLIC)), restored.inputTypes());
            assertEquals(List.of(new ValueType.Tensor(SCALAR)), restored.outputTypes());
            assertEquals(List.of("input_0", "café"), List.copyOf(restored.overrideInputTypes().keySet()));
            assertEquals(Map.of("input_0", new ValueType.Tensor(SCALAR), "café", new ValueType.Tensor(DEFAULT_VECTOR)),
                    restored.overrideInputTypes());
            assertThrows(UnsupportedOperationException.class, () -> restored.inputDefaults().clear());
            assertEquals(Artifacts.programFingerprint(raw), Artifacts.programFingerprint(restored));
        }

        for (var program : List.of(raw, named, named.withMetadata(description))) {
            var ordinaryDefaults = List.of(new ModelProgram.InputDefault(1, "a", "defaults/a"));
            var cleared = program.withInputDefaults(ordinaryDefaults).withInputDefaults(List.of());
            assertArrayEquals(artifactBytes(new ModelArtifact(program, state)),
                    artifactBytes(new ModelArtifact(cleared, state)));
        }
    }

    @Test void defaultedInputDeclarationsRejectInvalidPositionsNamesAndStateBindings() {
        var raw = inputDefaultProgram();
        var a = new ModelProgram.InputDefault(1, "a", "defaults/a");
        var z = new ModelProgram.InputDefault(3, "z", "defaults/z");
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram.InputDefault(-1, "bad", "defaults/z"));
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram.InputDefault(0, " ", "defaults/z"));
        assertThrows(IllegalArgumentException.class, () -> new ModelProgram.InputDefault(0, "bad\nname", "defaults/z"));
        assertThrows(IllegalArgumentException.class, () -> raw.withInputDefaults(List.of(z, a)));
        assertThrows(IllegalArgumentException.class, () ->
                raw.withInputDefaults(List.of(a, new ModelProgram.InputDefault(1, "z", "defaults/z"))));
        assertThrows(IllegalArgumentException.class, () ->
                raw.withInputDefaults(List.of(a, new ModelProgram.InputDefault(4, "z", "defaults/z"))));
        assertThrows(IllegalArgumentException.class, () ->
                raw.withInputDefaults(List.of(a, new ModelProgram.InputDefault(3, "a", "defaults/z"))));
        assertThrows(IllegalArgumentException.class, () ->
                raw.withInputDefaults(List.of(a, new ModelProgram.InputDefault(3, "z", "defaults/a"))));
        assertThrows(IllegalArgumentException.class, () ->
                raw.withInputDefaults(List.of(new ModelProgram.InputDefault(1, "input_0", "defaults/a"))));
        assertThrows(IllegalArgumentException.class, () ->
                raw.withInputDefaults(List.of(a)).withPortNames(List.of("a", "other"), List.of("score")));
        assertThrows(IllegalArgumentException.class, () ->
                raw.withInputDefaults(List.of(new ModelProgram.InputDefault(1, "a", "missing"))));
        assertThrows(IllegalArgumentException.class, () ->
                rawProgram().withInputDefaults(List.of(new ModelProgram.InputDefault(1, "a", "shared"))));

        var inference = rawProgram().inference();
        var writable = new StatefulGraph(inference.graph(), inference.schema(),
                List.of(new StateBinding(2, OptionalInt.of(1)), inference.bindings().get(1)), 1);
        var failure = assertThrows(IllegalArgumentException.class, () -> new ModelProgram(writable, Optional.empty(), Map.of(),
                Optional.empty(), Optional.empty(), Optional.empty(),
                List.of(new ModelProgram.InputDefault(1, "a", "dormant"))));
        assertTrue(failure.getMessage().contains("read-only inference buffer"));
    }

    @Test void capturedInferenceKeepsDefaultsAndRejectsReplacingItsDefinition() {
        var step = trainingStep();
        var program = new ModelProgram(inferenceGraph(), Optional.of(step), Map.of())
                .withPortNames(List.of("image"), List.of("score"));
        var defaults = List.of(new ModelProgram.InputDefault(1, "input_0", "dormant"));
        var artifact = new ModelArtifact(program.withInputDefaults(defaults), step.initialState(state()));
        assertEquals(defaults, artifact.inferenceOnly().program().inputDefaults());

        var revision = ModelRevision.open(artifact);
        var captured = revision.build(true).artifact();
        assertEquals(defaults, captured.program().inputDefaults());
        assertEquals(List.of("image"), captured.program().inputNames());
        var fresh = ModelRevision.createNative(List.of(PUBLIC), PrecisionPolicy.FLOAT32).definition();
        assertThrows(IllegalArgumentException.class, () -> revision.withDefinition(fresh));
        var root = revision.definition();
        var layer = root.layer();
        for (var invalid : List.of("output/1", "output/00", "output/-1", "output/+0", "output/")) {
            var attributes = new LinkedHashMap<>(root.attributes());
            attributes.put(invalid, "captured:0");
            var failure = assertThrows(IllegalArgumentException.class,
                    () -> revision.withDefinition(new ModelStructure(layer, List.of(), attributes)));
            assertTrue(failure.getMessage().contains("Invalid captured output destination " + invalid));
        }
        var differentInputs = new LayerInfo(layer.name(), layer.kind(), List.of(SCALAR), layer.outputs(), layer.stateNames());
        var differentState = new LayerInfo(layer.name(), layer.kind(), layer.inputs(), layer.outputs(), List.of("not-saved"));
        for (var invalid : List.of(differentInputs, differentState)) {
            var failure = assertThrows(IllegalArgumentException.class,
                    () -> revision.withDefinition(new ModelStructure(invalid, List.of(), root.attributes())));
            assertTrue(failure.getMessage().contains("select outputs"));
        }
        var attributes = new LinkedHashMap<>(root.attributes());
        attributes.put("precision", "FLOAT64");
        assertThrows(IllegalArgumentException.class,
                () -> revision.withDefinition(new ModelStructure(layer, List.of(), attributes)));

        var duplicated = new LayerInfo(layer.name(), layer.kind(), layer.inputs(),
                List.of(layer.outputs().getFirst(), layer.outputs().getFirst()), layer.stateNames());
        var projection = revision.withDefinition(new ModelStructure(duplicated, List.of(),
                Map.of("output/0", "captured:0", "output/1", "captured:0")));
        assertEquals(root.attributes().get("precision"), projection.definition().attributes().get("precision"));
        var selected = projection.build(true).artifact();
        assertEquals(2, selected.program().inference().forwardOutputCount());
        assertEquals(defaults, selected.program().inputDefaults());
        assertEquals(captured.state().schema(), selected.state().schema());
    }

    @Test void detachedSourceDescriptionsShareProgramStringAndElementBudgets() throws Exception {
        var raw = rawProgram();
        var properties = new HashMap<String, String>();
        for (int i = 0; i < 64; i++) properties.put("key" + i, "");
        var described = raw.withMetadata(new ModelMetadata("", "", "", "", 0, "\u00e9".repeat(50),
                properties, "", Map.of()));
        byte[] bytes = artifactBytes(new ModelArtifact(described, state()));
        for (var limit : List.of(
                limits(LIMITS.maxObjects(), LIMITS.maxCollectionElements(), 64, LIMITS.maxTotalStringBytes(),
                        LIMITS.maxDepth(), LIMITS.maxRank(), LIMITS.maxFileBytes()),
                limits(LIMITS.maxObjects(), 128, LIMITS.maxStringBytes(), LIMITS.maxTotalStringBytes(),
                        LIMITS.maxDepth(), LIMITS.maxRank(), LIMITS.maxFileBytes()))) {
            assertDoesNotThrow(() -> Artifacts.writeTo(new ByteArrayOutputStream(), new ModelArtifact(raw, state()), limit));
            assertThrows(IOException.class,
                    () -> Artifacts.writeTo(new ByteArrayOutputStream(), new ModelArtifact(described, state()), limit));
            assertThrows(IOException.class, () -> Artifacts.readFrom(new ByteArrayInputStream(bytes), bytes.length, limit));
        }
    }

    private static ArtifactLimits limits(int objects, int elements, int string, long strings, int depth, int rank, long bytes) {
        return new ArtifactLimits(bytes, objects, elements, string, strings, depth, rank, LIMITS.stateLimits());
    }

    private static ModelProgram rawProgram() {
        return new ModelProgram(inferenceGraph(), Optional.empty(), Map.of());
    }

    private static ModelProgram inputDefaultProgram() {
        var first = new ValueId(0);
        var second = new ValueId(1);
        var a = new ValueId(2);
        var z = new ValueId(3);
        var values = List.of(new GraphValue(first, SCALAR), new GraphValue(second, PUBLIC),
                new GraphValue(a, SCALAR), new GraphValue(z, DEFAULT_VECTOR));
        var graph = new Graph(values, List.of(), List.of(z, first, a, second), List.of(first));
        var schema = new StateSchema(List.of(new StateEntry("defaults/a", StateRole.BUFFER, SCALAR),
                new StateEntry("defaults/z", StateRole.BUFFER, DEFAULT_VECTOR)));
        var inference = new StatefulGraph(new CapturedGraph(graph, List.of(first), List.of()), schema,
                List.of(new StateBinding(2, OptionalInt.empty()), new StateBinding(0, OptionalInt.empty())), 1);
        return new ModelProgram(inference, Optional.empty(), Map.of());
    }

    private static StatefulGraph inferenceGraph() {
        var input = new ValueId(0);
        var shared = new ValueId(1);
        var dormant = new ValueId(2);
        var outputs = List.of(input, shared);
        var graph = new Graph(List.of(new GraphValue(input, PUBLIC), new GraphValue(shared, SCALAR),
                new GraphValue(dormant, SCALAR)), List.of(), List.of(shared, input, dormant), outputs);
        return new StatefulGraph(new CapturedGraph(graph, outputs, List.of()), SCHEMA,
                List.of(new StateBinding(2, OptionalInt.empty()), new StateBinding(0, OptionalInt.empty())), 1);
    }

    private static TrainingStep trainingStep() {
        var shared = Tensor.input(SCALAR);
        var dormant = Tensor.input(SCALAR);
        return TrainingStep.capture(new TrainingRequest(shared, List.of(), SCHEMA,
                Map.of("shared", shared, "dormant", dormant), List.of("shared")), new Sgd(.1));
    }

    private static StateSnapshot state() {
        return StateSnapshot.of(SCHEMA, Map.of("shared", new byte[] {1, 2, 3, 4}, "dormant", new byte[4]));
    }

    private static byte[] artifactBytes(ModelArtifact artifact) throws IOException {
        var output = new ByteArrayOutputStream();
        Artifacts.writeTo(output, artifact, LIMITS);
        return output.toByteArray();
    }

    private static ModelArtifact read(byte[] bytes) throws IOException {
        return Artifacts.readFrom(new ByteArrayInputStream(bytes), bytes.length, LIMITS);
    }
}
