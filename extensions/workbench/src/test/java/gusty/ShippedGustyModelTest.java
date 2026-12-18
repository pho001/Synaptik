package gusty;

import io.github.pho001.synaptik.artifact.ArtifactMigration;
import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

class ShippedGustyModelTest {
    private static final Path SHIPPED = Path.of("examples/gusty/forecast.synmodel");
    // The pre-promotion V22 delivery decoded to exactly the same program and state as this V5 archive.
    private static final Path ARCHIVE = Path.of("src/test/resources/legacy/gusty-forecast-v5.synmodel");

    @Test void nativeDeliveryRetainsExactFrozenProgramAndState() throws IOException {
        var archived = ArtifactMigration.load(ARCHIVE);
        var shipped = Artifacts.load(SHIPPED);
        var rejected = assertThrows(IOException.class, () -> ArtifactMigration.load(SHIPPED));
        assertTrue(rejected.getMessage().contains("V23") || rejected.getMessage().contains("version 23"), rejected::getMessage);
        var old = archived.program();
        var current = shipped.program();
        assertSignature(shipped, 4);
        assertEquals(old.tensorInference(), current.tensorInference());
        assertEquals(old.structuredInference(), current.structuredInference());
        assertEquals(old.training(), current.training());
        assertEquals(old.statefulTraining(), current.statefulTraining());
        assertEquals(old.evaluation(), current.evaluation());
        // Promotion makes the implicit V5 port names explicit without changing the public signature.
        assertEquals(old.inputNames(), current.inputNames());
        assertEquals(old.outputNames(), current.outputNames());
        assertEquals(old.dimensions(), current.dimensions());
        assertEquals(old.metadata(), current.metadata());
        assertEquals(old.inputDefaults(), current.inputDefaults());
        assertEquals(old.annotations(), current.annotations());
        assertTrue(current.structure().isEmpty());
        assertEquals(archived.runSection(), shipped.runSection());
        assertSameState(archived, shipped);

        var revision = ModelRevision.open(shipped);
        assertEquals("", revision.importDiagnostic());
        var source = revision.authoredSource().orElseThrow();
        var head = source.structure().children().stream()
                .filter(use -> use.layer().name().equals("head/forecast")).findFirst().orElseThrow();
        var ports = new AuthoredPorts(source.graph());
        var node = ports.producer(head.anchor().orElseThrow().result());
        while (node.operation() instanceof GraphOperation.Alias) node = ports.producer(node.inputs().getFirst());
        var transform = assertInstanceOf(GraphOperation.Primitive.class, node.operation());
        assertEquals(new Operation.ExpandDims(1), transform.operation());
        var edited = revision.withTransformAxes(head.useId().orElseThrow(), 2).build(true).artifact();
        assertEquals(List.of(floats(4, 3, 1)), edited.program().outputTypes());
        assertSameState(shipped, edited);
    }

    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void frozenForecastDistinguishesTheThreeInputs(String backend) throws IOException {
        assumeTrue(Runtimes.catalog().stream().anyMatch(provider -> provider.id().equals(backend)), backend + " is not installed");
        var shipped = Artifacts.load(SHIPPED);
        // Forecasts captured from the pre-promotion V22 delivery: a zero row, then one row per perturbed branch.
        var expected = new float[]{8.6283f, 8.6283f, 8.6283f,
                8.6921f, 8.6091f, 8.648073f,
                8.630272f, 8.591289f, 8.7041f,
                8.706627f, 8.538457f, 8.62347f};
        var inputs = List.of(pulse(96, 56, 1, 5, 1.25f), pulse(96, 53, 2, 13, -2.5f), pulse(1, 53, 3, 20, 3.75f));
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend));
             var inference = Execution.on(runtime).load(shipped).compileInference()) {
            assertArrayEquals(expected, inference.run(inputs).getFirst().toFloatArray(), 1e-5f);
        }
    }

    @Test void converterResizesTheShippedSourceWithoutReplacingAnyState(@TempDir Path temp) throws IOException {
        var target = temp.resolve("gusty-batch-three.synmodel");
        ConvertGusty.main(new String[]{SHIPPED.toString(), target.toString(), "3"});
        var resized = Artifacts.load(target);
        assertSignature(resized, 3);
        assertSameState(Artifacts.load(SHIPPED), resized);
    }

    private static void assertSignature(ModelArtifact artifact, int batch) {
        var program = artifact.program();
        assertEquals(List.of("input_0", "input_1", "input_2"), program.inputNames());
        assertEquals(List.of(floats(batch, 96, 56), floats(batch, 96, 53), floats(batch, 1, 53)), program.inputTypes());
        assertEquals(List.of("output_0"), program.outputNames());
        assertEquals(List.of(floats(batch, 1, 3)), program.outputTypes());
    }

    private static ValueType.Tensor floats(long... shape) {
        return new ValueType.Tensor(new TensorDescriptor(DataType.FLOAT32, Shape.of(shape)));
    }

    private static HostValue pulse(int steps, int features, int row, int feature, float value) {
        var values = new float[4 * steps * features];
        int start = row * steps * features;
        values[start + feature + 1] = -value * .5f;
        values[start + (steps - 1) * features + feature] = value;
        return HostValue.floats(Shape.of(4, steps, features), values);
    }

    private static void assertSameState(ModelArtifact expected, ModelArtifact actual) {
        assertEquals(expected.storedValues(), actual.storedValues());
        assertEquals(expected.state().schema(), actual.state().schema());
        for (var entry : expected.state().schema().entries()) {
            assertEquals(-1L, expected.state().data(entry.name()).mismatch(actual.state().data(entry.name())), entry.name());
        }
    }
}
