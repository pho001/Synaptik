package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import io.github.pho001.synaptik.training.Sgd;
import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.stream.Stream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class HistoricalModelMigrationExecutionTest {
    // Workbench kept the original distributed binaries here.
    private static final Path WORKBENCH = Path.of("../extensions/workbench/src/test/resources/legacy");
    private static final Path GOLDEN = Path.of("../artifact/src/test/resources/legacy");

    @TempDir Path temp;

    @Test
    void migratesToneClassifierWithNamedDynamicPortsAndAnEditableActivation() throws IOException {
        var migrated = migrate(WORKBENCH.resolve("tone-classifier-v6.synmodel"), 6);
        var first = Artifacts.load(migrated);
        assertPorts(first.program(), List.of("features"), List.of(tensor(DataType.FLOAT32, dynamic("batch", 12))),
                List.of("prediction"), List.of(tensor(DataType.FLOAT32, dynamic("batch", 2))));
        var revision = authoredDefinition(first);
        var root = revision.definition();
        assertEquals("Sequential", root.layer().kind());
        assertEquals(List.of("Linear", "Tanh", "Linear"), root.children().stream().map(child -> child.layer().kind()).toList());
        var second = renameUse(first, revision, root.children().get(1), "classifier-activation");

        var features = new float[24];
        for (int i = 0; i < 12; i++) {
            features[i] = (i - 5) * .25f;
            features[i + 12] = (i - 5) * -.5f;
        }
        // Evaluate W2 * tanh(W0 * x + b0) + b2 using the fixture's row-major weights.
        var expected = new float[]{1.2083321f, .33353517f, -1.3550124f, -.47246143f};
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var file : List.of(migrated, second)) {
                try (var compiled = Execution.on(runtime).load(file).compileInference()) {
                    var prediction = compiled.run(List.of(HostValue.floats(Shape.of(2, 12), features))).getFirst();
                    assertEquals(Shape.of(2, 2), prediction.descriptor().shape());
                    assertArrayEquals(expected, prediction.toFloatArray(), 2e-6f);
                }
            }
        }
    }

    @Test
    void migratesGustyWithOrderedWiredBranchesAndExactState() throws IOException {
        var migrated = migrate(WORKBENCH.resolve("gusty-forecast-v5.synmodel"), 5);
        var first = Artifacts.load(migrated);
        var station = Shape.of(4, 96, 56);
        var history = Shape.of(4, 96, 53);
        var outlook = Shape.of(4, 1, 53);
        var forecast = Shape.of(4, 1, 3);
        assertPorts(first.program(), List.of("input_0", "input_1", "input_2"),
                List.of(tensor(DataType.FLOAT32, station), tensor(DataType.FLOAT32, history), tensor(DataType.FLOAT32, outlook)),
                List.of("output_0"), List.of(tensor(DataType.FLOAT32, forecast)));
        var revision = authoredDefinition(first);
        assertEquals("Wired", revision.definition().layer().kind());
        var head = revision.definition().children().stream()
                .filter(use -> use.layer().name().equals("head/dense1")).findFirst().orElseThrow();
        var second = renameUse(first, revision, head, "head/feature-mix");

        // Row 0 has no signal; each other row pulses only one branch in its final time step.
        // Earlier LSTM steps stay at zero (the fixture has zero biases and zero initial carries).
        // For each branch, compute h = sigmoid(o) * tanh(sigmoid(i) * tanh(g)) from the input
        // weights' first column. Then apply the saved dense/ReLU/normalization head and expm1.
        var inputs = List.of(pulse(station, 1, 1), pulse(history, 2, -2), pulse(outlook, 3, 3));
        var expected = new float[]{8.628299f, 8.628299f, 8.628299f, 8.654898f, 8.608090f, 8.650688f,
                8.633595f, 8.519534f, 8.638375f, 8.692972f, 8.521538f, 8.664452f};
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var file : List.of(migrated, second)) {
                try (var compiled = Execution.on(runtime).load(file).compileInference()) {
                    var prediction = compiled.run(inputs).getFirst();
                    assertEquals(forecast, prediction.descriptor().shape());
                    assertArrayEquals(expected, prediction.toFloatArray(), 2e-5f);
                }
            }
        }
    }

    @Test
    void promotesGustysWiredSourceAndKeepsTheFrozenForecast() throws IOException {
        var path = WORKBENCH.resolve("gusty-forecast-v5.synmodel");
        var saved = ArtifactMigration.load(path);
        var promoted = ArtifactMigration.promoteDefinition(saved);
        var first = temp.resolve("promoted-gusty.synmodel");
        Artifacts.save(first, promoted);

        var reopened = Artifacts.load(first);
        assertTrue(reopened.program().structure().isEmpty());
        assertEquals(saved.program().inference(), reopened.program().inference());
        var revision = ModelRevision.open(reopened);
        var source = revision.authoredSource().orElseThrow();
        var head = source.structure().children().stream()
                .filter(use -> use.layer().name().equals("head/dense1")).findFirst().orElseThrow();
        var second = temp.resolve("promoted-gusty-renamed.synmodel");
        Artifacts.save(second, revision.withUseName(head.useId().orElseThrow(), "head/feature-mix").build(true).artifact());
        var edited = Artifacts.load(second);
        assertState(saved.state(), edited.state());
        assertEquals(saved.program().inference(), edited.program().inference());
        assertTrue(ModelRevision.open(edited).authoredSource().orElseThrow().structure().children().stream()
                .anyMatch(use -> use.layer().name().equals("head/feature-mix") && use.useId().equals(head.useId())));

        var inputs = List.of(pulse(Shape.of(4, 96, 56), 1, 1),
                pulse(Shape.of(4, 96, 53), 2, -2), pulse(Shape.of(4, 1, 53), 3, 3));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var original = Execution.on(runtime).load(saved).compileInference();
             var converted = Execution.on(runtime).load(edited).compileInference()) {
            assertArrayEquals(original.run(inputs).getFirst().toFloatArray(),
                    converted.run(inputs).getFirst().toFloatArray());
        }
    }

    @Test
    void keepsV1ExecutableWithoutInventingAnEditableNnDefinition() throws IOException {
        var migrated = migrate(GOLDEN.resolve("model-v1.synmodel"), 1);
        var first = Artifacts.load(migrated);
        var matrix = Shape.of(2, 1);
        var port = tensor(DataType.FLOAT64, matrix);
        assertPorts(first.program(), List.of("input_0"), List.of(port), List.of("output_0"), List.of(port));
        var second = saveAgain(first);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var file : List.of(migrated, second)) {
                var artifact = Artifacts.load(file);
                assertTrue(artifact.program().structure().isEmpty());
                assertTrue(artifact.program().training().isPresent());
                var revision = ModelRevision.open(artifact);
                assertEquals("Captured", revision.definition().layer().kind());
                assertTrue(revision.authoredSource().isEmpty());
                assertTrue(revision.importDiagnostic().contains("captured inference"), revision::importDiagnostic);
                var inference = revision.build(true);
                var noObjectiveEdit = assertThrows(IllegalStateException.class, () -> inference.prepareTraining(0,
                        port.descriptor(), (prediction, target) -> prediction.sub(target).mean(), new Sgd(.125)));
                assertTrue(noObjectiveEdit.getMessage().contains("Replace the captured block with an NN definition"));
                try (var compiled = Execution.on(runtime).load(file).compileInference()) {
                    // Scalar affine map followed by saved batch norm with epsilon=1; dropout is inactive.
                    assertArrayEquals(new double[]{-1.229257473805868, 1.256353577508957},
                            compiled.run(List.of(HostValue.doubles(matrix, -1, 2))).getFirst().toDoubleArray(), 1e-12);
                }
            }
        }
    }

    @Test
    void migratesSymbolicFullGoldenWithExactInt64ValueAndDescriptorBinding() throws IOException {
        var migrated = migrate(GOLDEN.resolve("nn-symbolic-full.synmodel"), 5);
        var first = Artifacts.load(migrated);
        var batch = new DynamicDimension("B");
        assertPorts(first.program(), List.of("input_0"),
                List.of(tensor(DataType.BFLOAT16, Shape.ofDimensions(batch, new StaticDimension(1), new StaticDimension(3)))),
                List.of("output_0"), List.of(tensor(DataType.INT64, dynamic("B", 3))));
        var revision = authoredDefinition(first);
        var constant = findUse(revision.definition(), "full");
        var second = renameUse(first, revision, constant, "expanded-constant");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var file : List.of(migrated, second)) {
                try (var compiled = Execution.on(runtime).load(file).compileInference()) {
                    for (int rows : new int[]{1, 2}) {
                        var input = HostValue.fromNestedArray(DataType.BFLOAT16, new float[rows][1][3]);
                        var output = compiled.run(List.of(input)).getFirst();
                        assertEquals(Shape.of(rows, 3), output.descriptor().shape());
                        var expected = new long[rows * 3];
                        Arrays.fill(expected, 9_007_199_254_740_993L); // 2^53 + 1, not round-trippable through double.
                        assertArrayEquals(expected, output.toLongArray());
                    }
                }
            }
        }
    }

    @Test
    void keepsVerifiedStructureAndPendingTrainingStateWhenMigratingV21() throws IOException {
        // This is a genuine V21 export with an inspection hierarchy, not an authored source.
        var historical = temp.resolve("training-partial-v21.synmodel");
        try (var fixture = getClass().getResourceAsStream("training-partial-v21.synmodel")) {
            Files.copy(fixture, historical);
        }
        var migrated = migrate(historical, 21);
        var first = Artifacts.load(migrated);
        var shape = Shape.of(1, 1);
        var port = tensor(DataType.FLOAT64, shape);
        assertPorts(first.program(), List.of("input_0"), List.of(port), List.of("output_0"), List.of(port));
        var second = saveAgain(first);
        var revision = authoredDefinition(Artifacts.load(second));
        assertEquals("Sequential", revision.definition().layer().kind());
        assertEquals("projection", revision.definition().children().getFirst().layer().name());
        var projection = revision.build(true).model().orElseThrow();
        var precision = projection.precision();
        var relu = Model.builder().inputExact(port.descriptor()).precision(precision).named("clip-negative").relu().build();
        var rebuilt = ModelRevision.createNative(List.of(port.descriptor()), first.program().inputNames(), precision)
                .withBlockAtPublication(0, "restored-projection", projection, 0, List.of())
                .withLayerAtPublication(0, relu)
                .build(true);
        var edited = temp.resolve("edited-inference.synmodel");
        Artifacts.save(edited, rebuilt.artifact());
        var editedArtifact = Artifacts.load(edited);
        assertEquals("clip-negative", findUse(authoredDefinition(editedArtifact).definition(), "ReLU").layer().name());
        assertPorts(editedArtifact.program(), List.of("input_0"), List.of(port), List.of("output_0"), List.of(port));
        assertTrue(editedArtifact.program().training().isEmpty(), "an explicit inference edit does not carry the old training step");
        assertState(first.state().project(first.program().inference().schema()), editedArtifact.state());

        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"))) {
            for (var file : List.of(migrated, second, edited)) {
                try (var compiled = Execution.on(runtime).load(file).compileInference()) {
                    // The saved ACCUMULATE did not step: w=2, b=.25 (see TrainingStepPersistenceTest).
                    assertArrayEquals(new double[]{4.25},
                            compiled.run(List.of(HostValue.doubles(shape, 2))).getFirst().toDoubleArray());
                    assertArrayEquals(new double[]{file.equals(edited) ? 0 : -3.75},
                            compiled.run(List.of(HostValue.doubles(shape, -2))).getFirst().toDoubleArray());
                }
            }
        }
    }

    private Path migrate(Path source, int historicalVersion) throws IOException {
        var originalBytes = Files.readAllBytes(source);
        assertEquals(historicalVersion, ByteBuffer.wrap(originalBytes).getInt(8));
        var refused = assertThrows(IOException.class, () -> Artifacts.load(source));
        assertTrue(refused.getMessage().contains("ArtifactMigration"), refused::getMessage);
        var legacy = ArtifactMigration.load(source);
        var destination = temp.resolve("migrated.synmodel");
        ArtifactMigration.migrate(source, destination);
        assertArrayEquals(originalBytes, Files.readAllBytes(source));
        assertEquals(23, ByteBuffer.wrap(Files.readAllBytes(destination)).getInt(8));
        var reopened = Artifacts.load(destination);
        var originalProgram = legacy.program();
        var convertedProgram = reopened.program();
        assertTrue(convertedProgram.structure().isEmpty());
        assertEquals(originalProgram.inference(), convertedProgram.inference());
        assertEquals(originalProgram.training(), convertedProgram.training());
        assertEquals(originalProgram.evaluation(), convertedProgram.evaluation());
        assertEquals(Artifacts.programFingerprint(originalProgram), Artifacts.programFingerprint(convertedProgram));
        assertPorts(convertedProgram, originalProgram.inputNames(), originalProgram.inputTypes(),
                originalProgram.outputNames(), originalProgram.outputTypes());
        assertState(legacy.state(), reopened.state());
        return destination;
    }

    private Path saveAgain(ModelArtifact first) throws IOException {
        var second = temp.resolve("saved-again.synmodel");
        Artifacts.save(second, first);
        var reopened = Artifacts.load(second);
        assertEquals(first.program(), reopened.program());
        assertState(first.state(), reopened.state());
        return second;
    }

    private Path renameUse(ModelArtifact first, ModelRevision revision, ModelStructure use, String name) throws IOException {
        var id = use.useId().orElseThrow();
        var edited = revision.withUseName(id, name).build(true).artifact();
        var second = temp.resolve("edited.synmodel");
        Artifacts.save(second, edited);
        var reopened = Artifacts.load(second);
        var program = first.program();
        assertPorts(reopened.program(), program.inputNames(), program.inputTypes(), program.outputNames(), program.outputTypes());
        assertEquals(Artifacts.programFingerprint(program), Artifacts.programFingerprint(reopened.program()));
        var renamed = uses(authoredDefinition(reopened).definition())
                .filter(candidate -> candidate.useId().filter(id::equals).isPresent()).findFirst().orElseThrow();
        assertEquals(name, renamed.layer().name());
        assertState(first.state(), reopened.state());
        return second;
    }

    private static ModelRevision authoredDefinition(ModelArtifact artifact) {
        var revision = ModelRevision.open(artifact);
        assertEquals("", revision.importDiagnostic());
        assertTrue(revision.authoredSource().isPresent());
        return revision;
    }

    private static ModelStructure findUse(ModelStructure root, String kind) {
        return uses(root).filter(use -> use.layer().kind().equals(kind)).findFirst().orElseThrow();
    }

    private static Stream<ModelStructure> uses(ModelStructure root) {
        return Stream.concat(Stream.of(root), root.children().stream().flatMap(HistoricalModelMigrationExecutionTest::uses));
    }

    private static void assertState(StateSnapshot expected, StateSnapshot actual) {
        assertEquals(expected.schema(), actual.schema());
        for (var entry : expected.schema().entries()) {
            assertEquals(-1L, expected.data(entry.name()).mismatch(actual.data(entry.name())), entry.name());
        }
    }

    private static void assertPorts(ModelProgram program, List<String> inputs, List<ValueType> inputTypes,
                                    List<String> outputs, List<ValueType> outputTypes) {
        assertEquals(inputs, program.inputNames());
        assertEquals(inputTypes, program.inputTypes());
        assertEquals(outputs, program.outputNames());
        assertEquals(outputTypes, program.outputTypes());
    }

    private static Shape dynamic(String symbol, int width) {
        return Shape.ofDimensions(new DynamicDimension(symbol), new StaticDimension(width));
    }

    private static ValueType.Tensor tensor(DataType type, Shape shape) {
        return new ValueType.Tensor(new TensorDescriptor(type, shape));
    }

    private static HostValue pulse(Shape shape, int row, float value) {
        int steps = Math.toIntExact(shape.dimension(1).staticSize().orElseThrow());
        int features = Math.toIntExact(shape.dimension(2).staticSize().orElseThrow());
        var values = new float[Math.toIntExact(shape.elementCount())];
        values[((row + 1) * steps - 1) * features] = value;
        return HostValue.floats(shape, values);
    }
}
