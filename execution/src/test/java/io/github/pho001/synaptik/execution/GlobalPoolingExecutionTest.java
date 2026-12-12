package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.Pooling;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.UnaryOperator;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;
import static org.junit.jupiter.api.Assertions.*;

class GlobalPoolingExecutionTest {
    private interface Factory {
        Model create(String name, TensorDescriptor input, PrecisionPolicy policy);
    }

    private record Variant(String kind, Shape shape, UnaryOperator<ModelBuilder> append, Factory factory, float[] expected) {}

    private static List<Variant> variants() {
        var line = Shape.of(2, 3, 8);
        var plane = Shape.of(2, 3, 2, 4);
        var volume = Shape.of(2, 3, 2, 2, 2);
        float[] means = {-20.5f, -12.5f, -4.5f, 3.5f, 11.5f, 19.5f};
        float[] maxima = {-17, -9, -1, 7, 15, 23};
        return List.of(
                new Variant("globalAveragePool1d", line, ModelBuilder::globalAveragePool1d, Pooling::globalAveragePool1d, means),
                new Variant("globalMaxPool1d", line, ModelBuilder::globalMaxPool1d, Pooling::globalMaxPool1d, maxima),
                new Variant("globalAveragePool2d", plane, ModelBuilder::globalAveragePool2d, Pooling::globalAveragePool2d, means),
                new Variant("globalMaxPool2d", plane, ModelBuilder::globalMaxPool2d, Pooling::globalMaxPool2d, maxima),
                new Variant("globalAveragePool3d", volume, ModelBuilder::globalAveragePool3d, Pooling::globalAveragePool3d, means),
                new Variant("globalMaxPool3d", volume, ModelBuilder::globalMaxPool3d, Pooling::globalMaxPool3d, maxima));
    }

    @ParameterizedTest @MethodSource("variants")
    void requiresExactActivationRank(Variant variant) {
        int rank = variant.shape().rank();
        for (int wrongRank : List.of(rank - 1, rank + 1)) {
            long[] extents = new long[wrongRank];
            Arrays.fill(extents, 1);
            extents[0] = variant.shape().elementCount();
            var wrongInput = new TensorDescriptor(DataType.FLOAT32, Shape.of(extents));
            assertThrows(IllegalArgumentException.class,
                    () -> variant.factory().create("pool", wrongInput, PrecisionPolicy.FLOAT32));
            var builder = Model.builder().input(new TensorDescriptor(DataType.FLOAT32, variant.shape()))
                    .reshape(wrongInput.shape());
            var pooled = variant.append().apply(builder);
            assertThrows(IllegalArgumentException.class, pooled::build);
        }
    }

    @ParameterizedTest @MethodSource("variants")
    void poolsOnlySpatialAxesAfterCastAndReopensAsANamedLayer(Variant variant, @TempDir Path directory) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT64, variant.shape());
        var builder = Model.builder().input(input).precision(PrecisionPolicy.FLOAT64).cast(DataType.FLOAT32).named("pool");
        var model = variant.append().apply(builder).build();
        var expectedOutput = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var path = directory.resolve("pool.synmodel");
        double[] values = new double[Math.toIntExact(variant.shape().elementCount())];
        Arrays.setAll(values, i -> i - 24);
        try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).inference(model).compile()) {
            var output = session.run(List.of(HostValue.doubles(variant.shape(), values))).getFirst();
            assertEquals(expectedOutput, output.descriptor());
            assertArrayEquals(variant.expected(), output.toFloatArray());
            session.save(path);
        }

        var saved = Artifacts.load(path);
        var revision = ModelRevision.open(saved);
        assertEquals("", revision.importDiagnostic());
        var pool = revision.definition().children().getLast();
        String dimensions = Integer.toString(variant.shape().rank() - 2);
        assertEquals("pool", pool.layer().name());
        assertEquals(variant.kind(), pool.layer().kind());
        assertEquals(Map.of("spatialDimensions", dimensions, "input/0", "previous"), pool.attributes());
        var castInput = new TensorDescriptor(DataType.FLOAT32, variant.shape());
        var standalone = variant.factory().create("pool", castInput, PrecisionPolicy.FLOAT64);
        assertEquals(expectedOutput, standalone.outputDescriptor());
        assertEquals(Map.of("spatialDimensions", dimensions), standalone.structure().attributes());
        var rebuilt = revision.build(true);
        assertEquals(expectedOutput, rebuilt.model().orElseThrow().outputDescriptor());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }
}
