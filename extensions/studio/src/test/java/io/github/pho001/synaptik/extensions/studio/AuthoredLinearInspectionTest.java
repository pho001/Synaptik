package io.github.pho001.synaptik.extensions.studio;

import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import static org.junit.jupiter.api.Assertions.*;

class AuthoredLinearInspectionTest {
    @ParameterizedTest
    @ValueSource(strings = {"xla", "iree"})
    void studioOpensAllFourNamedUsesAndSavedInferenceMatchesTheDiagonalReference(String backend, @TempDir Path temp) throws Exception {
        var inputShape = Shape.of(2, 8, 128);
        var idsShape = Shape.of(3);
        var model = Model.builder().input(DataType.FLOAT32, 2, 8, 128)
                .input("ids", new TensorDescriptor(DataType.INT64, idsShape)).seed(42)
                .named("encoder").linear(64).named("activation").gelu()
                .named("selected").gather("ids", 1).named("head").linear(10).build();
        var diagonal = model.initialState(Map.of(
                "encoder/weight", diagonal(64, 128), "encoder/bias", new byte[64 * Float.BYTES],
                "head/weight", diagonal(10, 64), "head/bias", new byte[10 * Float.BYTES]));
        var path = temp.resolve("diagonal.synmodel");
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(backend))) {
            var execution = Execution.on(runtime);
            try (var session = execution.inference(model).initialState(diagonal).compile()) {
                session.save(path);
            }
            var document = ArtifactInspection.open(path).document();
            var inspector = new ModelInspector(document, ViewOptions.defaults());
            var frame = inspector.frame(140, 40, "", true).lines().stream().map(Object::toString).toList();
            for (var name : List.of("encoder", "activation", "selected", "head"))
                assertTrue(frame.stream().anyMatch(row -> row.contains(name)), () -> name + " missing in " + frame);

            var source = document.model().program().source().orElseThrow();
            assertEquals(model.source().orElseThrow(), source);
            var uses = source.structure().children();
            assertEquals(List.of("encoder", "activation", "selected", "head"), uses.stream().map(use -> use.layer().name()).toList());
            assertEquals(4, uses.stream().map(use -> use.useId().orElseThrow()).distinct().count());
            var activation = uses.get(1).anchor().orElseThrow().result();
            var graph = source.graph();
            var gelu = graph.nodes().stream().filter(node -> node.outputs().contains(activation)).findFirst().orElseThrow();
            assertEquals(new GraphOperation.Primitive(new ElementwiseOperation.Gelu()), gelu.operation());
            assertEquals(List.of(uses.getFirst().anchor().orElseThrow().result()), gelu.inputs());
            var gather = graph.nodes().stream().filter(node -> node.outputs().contains(uses.get(2).anchor().orElseThrow().result()))
                    .findFirst().orElseThrow();
            var indexing = assertInstanceOf(GraphOperation.Primitive.class, gather.operation()).operation();
            assertEquals(1, assertInstanceOf(IndexOperation.Gather.class, indexing).axis());
            assertEquals(List.of(activation, graph.inputs().get(source.inputs().get(1).graphInputIndex())), gather.inputs());
            assertEquals(List.of(new ModelStructure.StateUse("weight", "encoder/weight"),
                    new ModelStructure.StateUse("bias", "encoder/bias")), uses.getFirst().stateUses());
            assertEquals(List.of(new ModelStructure.StateUse("weight", "head/weight"),
                    new ModelStructure.StateUse("bias", "head/bias")), uses.getLast().stateUses());
            var slots = source.stateSlots();
            assertEquals(slots.get("encoder/weight").ownerId(), slots.get("encoder/bias").ownerId());
            assertEquals(slots.get("head/weight").ownerId(), slots.get("head/bias").ownerId());
            assertNotEquals(slots.get("encoder/weight").ownerId(), slots.get("head/weight").ownerId());
            for (var entry : diagonal.schema().entries())
                assertEquals(-1L, diagonal.data(entry.name()).mismatch(document.model().state().data(entry.name())), entry.name());

            var data = new float[2 * 8 * 128];
            for (int batch = 0; batch < 2; batch++)
                for (int time = 0; time < 8; time++)
                    for (int feature = 0; feature < 128; feature++)
                        data[(batch * 8 + time) * 128 + feature] = -1 + batch + time / 8f + feature / 128f;
            var reference = new float[2 * 3 * 10];
            var indices = new long[]{0, 1, 0};
            int position = 0;
            for (int batch = 0; batch < 2; batch++)
                for (long time : indices)
                    for (int feature = 0; feature < 10; feature++)
                        reference[position++] = exactGelu(data[(batch * 8 + (int) time) * 128 + feature]);
            try (var reopened = execution.load(document.model()).compileInference()) {
                var actual = reopened.run(List.of(HostValue.floats(inputShape, data), HostValue.longs(idsShape, indices))).getFirst();
                assertEquals(Shape.of(2, 3, 10), actual.descriptor().shape());
                assertArrayEquals(reference, actual.toFloatArray(), 3e-6f);
            }
        }
    }

    private static byte[] diagonal(int rows, int columns) {
        var matrix = new float[rows * columns];
        for (int row = 0; row < rows; row++) matrix[row * (columns + 1)] = 1;
        return HostValue.floats(Shape.of(rows, columns), matrix).toByteArray();
    }

    private static float exactGelu(double input) {
        // Independent erf Taylor series; all reference inputs have |x| <= 1.
        double z = input / Math.sqrt(2);
        double term = z, sum = z;
        for (int n = 1; n <= 14; n++) {
            term *= -z * z / n;
            sum += term / (2 * n + 1);
        }
        return (float) (.5 * input * (1 + 2 * sum / Math.sqrt(Math.PI)));
    }
}
