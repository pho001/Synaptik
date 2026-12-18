package io.github.pho001.synaptik.extensions.workbench.model;

import io.github.pho001.synaptik.artifact.ArtifactLimits;
import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.io.BufferedInputStream;
import java.io.DataInputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class ShippedToneModelTest {
    private static final Path SHIPPED = Path.of("examples/audio-classification/tone-classifier.synmodel");
    private static final Path GOLDEN = Path.of("../../artifact/src/test/resources/legacy/tone-classifier-v22.synmodel");

    @Test
    void shipsNativeSourceWithFrozenPhasesAndStateAfterAnEdit(@TempDir Path temp) throws IOException {
        var golden = ArtifactMigration.load(GOLDEN);
        ModelArtifact shipped;
        try (var input = new DataInputStream(new BufferedInputStream(Files.newInputStream(SHIPPED)))) {
            input.mark(Long.BYTES + Integer.BYTES);
            input.skipNBytes(Long.BYTES);
            assertEquals(23, input.readInt());
            input.reset();
            shipped = Artifacts.readFrom(input, Files.size(SHIPPED), ArtifactLimits.defaults());
        }
        assertFrozenContent(golden, shipped);
        assertEquals(List.of("features"), shipped.program().inputNames());
        assertEquals(List.of(batchPort(12)), shipped.program().inputTypes());
        assertEquals(List.of("prediction"), shipped.program().outputNames());
        assertEquals(List.of(batchPort(2)), shipped.program().outputTypes());
        assertTrue(shipped.program().structure().isEmpty());

        var revision = ModelRevision.open(shipped);
        var source = revision.authoredSource().orElseThrow();
        var root = source.structure();
        assertEquals("Wired", root.layer().kind());
        assertEquals(List.of("Linear", "Tanh", "Linear", "ScopeInput"),
                root.children().stream().map(child -> child.layer().kind()).toList());
        var activation = root.children().get(1);
        var activationId = activation.useId().orElseThrow();
        assertTrue(revision.canInsertBeforeUse(activationId, 0));
        var features = new Anchor(List.of(), source.graph().inputs().get(source.inputs().getFirst().graphInputIndex()));
        var refusal = assertThrows(IllegalArgumentException.class, () -> revision.withOperand(activationId, 0, features));
        assertTrue(refusal.getMessage().contains("preserve the consumer's inlet descriptor"), refusal::getMessage);
        var edited = Artifacts.load(saveEditedCopy(revision, temp));
        var editedSource = ModelRevision.open(edited).authoredSource().orElseThrow();
        var renamed = editedSource.structure().children().get(1);
        assertEquals("classifier-activation", renamed.layer().name());
        assertEquals(activation.useId(), renamed.useId());
        assertEquals(source.computation(), editedSource.computation());
        assertEquals(shipped.program().phaseOrigins(), edited.program().phaseOrigins());
        assertFrozenContent(golden, edited);
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void predictsFrozenToneScoresFromShippedAndEditedFiles(String backend, @TempDir Path temp) throws IOException {
        assumeTrue(Runtimes.catalog().stream().anyMatch(provider -> provider.id().equals(backend)), backend + " is not installed");
        var edited = saveEditedCopy(ModelRevision.open(Artifacts.load(SHIPPED)), temp);
        var features = new float[24];
        for (int i = 0; i < 12; i++) {
            features[i] = (i - 5) * .25f;
            features[i + 12] = (i - 5) * -.5f;
        }
        // W2 * tanh(W0 * x + b0) + b2 with the frozen row-major weights.
        var expected = new float[]{1.2083321f, .33353517f, -1.3550124f, -.47246143f};
        var input = List.of(HostValue.floats(Shape.of(2, 12), features));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            for (var path : List.of(SHIPPED, edited)) {
                try (var compiled = execution.load(path).compileInference()) {
                    var outputs = compiled.run(input);
                    assertEquals(1, outputs.size());
                    var prediction = outputs.getFirst();
                    assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2)), prediction.descriptor());
                    assertArrayEquals(expected, prediction.toFloatArray(), 2e-6f);
                }
            }
        }
    }

    private static Path saveEditedCopy(ModelRevision revision, Path temp) throws IOException {
        var activation = revision.authoredSource().orElseThrow().structure().children().get(1);
        var path = temp.resolve("renamed-tone-classifier.synmodel");
        Artifacts.save(path, revision.withUseName(activation.useId().orElseThrow(), "classifier-activation")
                .build(true).artifact());
        return path;
    }

    private static ValueType.Tensor batchPort(int width) {
        var shape = Shape.ofDimensions(new DynamicDimension("batch"), new StaticDimension(width));
        return new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, shape));
    }

    private static void assertFrozenContent(ModelArtifact golden, ModelArtifact actual) {
        var expectedProgram = golden.program();
        var program = actual.program();
        assertEquals(expectedProgram.inference(), program.inference());
        assertEquals(expectedProgram.training(), program.training());
        assertEquals(expectedProgram.statefulTraining(), program.statefulTraining());
        assertEquals(expectedProgram.evaluation(), program.evaluation());
        assertEquals(expectedProgram.portNames(), program.portNames());
        assertEquals(expectedProgram.dimensions(), program.dimensions());
        assertEquals(expectedProgram.metadata(), program.metadata());
        assertEquals(expectedProgram.inputDefaults(), program.inputDefaults());
        assertEquals(expectedProgram.annotations(), program.annotations());
        assertEquals(Artifacts.programFingerprint(expectedProgram), Artifacts.programFingerprint(program));
        assertEquals(golden.storedValues(), actual.storedValues());
        assertEquals(golden.runSection(), actual.runSection());
        assertEquals(golden.state().schema(), actual.state().schema());
        for (var entry : golden.state().schema().entries()) {
            var name = entry.name();
            assertEquals(-1L, golden.state().data(name).mismatch(actual.state().data(name)), name);
        }
    }
}
