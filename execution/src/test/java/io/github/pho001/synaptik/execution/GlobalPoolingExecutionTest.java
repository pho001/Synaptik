package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.tensor.Tensor;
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
    private record Variant(String kind, Shape shape, UnaryOperator<ModelBuilder> append,
                           DataType mixedOutputType, float[] expected) {}

    private static List<Variant> variants() {
        var line = Shape.of(2, 3, 8);
        var plane = Shape.of(2, 3, 2, 4);
        var volume = Shape.of(2, 3, 2, 2, 2);
        float[] means = {-20.484375f, -12.5f, -4.5f, 3.5f, 11.5f, 19.5f};
        float[] maxima = {-17, -9, -1, 7, 15, 23};
        return List.of(
                new Variant("globalAveragePool1d", line, ModelBuilder::globalAveragePool1d, DataType.FLOAT32, means),
                new Variant("globalMaxPool1d", line, ModelBuilder::globalMaxPool1d, DataType.BFLOAT16, maxima),
                new Variant("globalAveragePool2d", plane, ModelBuilder::globalAveragePool2d, DataType.FLOAT32, means),
                new Variant("globalMaxPool2d", plane, ModelBuilder::globalMaxPool2d, DataType.BFLOAT16, maxima),
                new Variant("globalAveragePool3d", volume, ModelBuilder::globalAveragePool3d, DataType.FLOAT32, means),
                new Variant("globalMaxPool3d", volume, ModelBuilder::globalMaxPool3d, DataType.BFLOAT16, maxima));
    }

    private static double[] samples(Shape shape) {
        double[] values = new double[Math.toIntExact(shape.elementCount())];
        Arrays.setAll(values, i -> i - 24);
        // All inputs fit BFLOAT16. The first spatial mean rounds from -20.484375 to -20.5.
        values[0] = -23.875;
        return values;
    }

    @ParameterizedTest @MethodSource("variants")
    void exactBfloat16PoolingReducesOnlySpatialAxesUnderBothPolicies(Variant variant) {
        var input = Tensor.input(DataType.BFLOAT16, variant.shape());
        var data = HostValue.fromNestedArray(DataType.BFLOAT16, samples(variant.shape())).reshape(variant.shape());
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (var policy : List.of(PrecisionPolicy.BFLOAT16, PrecisionPolicy.MIXED_BFLOAT16)) {
                var builder = Model.builder().inputExact(input.descriptor()).precision(policy).named("pool");
                var model = variant.append().apply(builder).build();
                var actual = execution.compute(model.forward(input), Map.of(input, data));
                var type = policy == PrecisionPolicy.BFLOAT16 ? DataType.BFLOAT16 : variant.mixedOutputType();
                assertEquals(new TensorDescriptor(type, Shape.of(2, 3)), actual.descriptor());
                assertArrayEquals(HostValue.fromNestedArray(type, variant.expected()).toByteArray(), actual.toByteArray());
            }
        }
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
                    () -> variant.append().apply(Model.builder().inputExact(wrongInput)).build());
            var builder = Model.builder().input(new TensorDescriptor(DataType.FLOAT32, variant.shape()))
                    .reshape(wrongInput.shape());
            var pooled = variant.append().apply(builder);
            assertThrows(IllegalArgumentException.class, pooled::build);
        }
    }

    @ParameterizedTest @MethodSource("variants")
    void poolsOnlySpatialAxesAfterCastAndReopensAsANamedLayer(Variant variant, @TempDir Path directory) throws IOException {
        var input = new TensorDescriptor(DataType.FLOAT64, variant.shape());
        var builder = Model.builder().inputExact(input).precision(PrecisionPolicy.FLOAT64).cast(DataType.FLOAT32).named("pool");
        var model = variant.append().apply(builder).build();
        var expectedOutput = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
        var path = directory.resolve("pool.synmodel");
        try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).inference(model).compile()) {
            var output = session.run(List.of(HostValue.doubles(variant.shape(), samples(variant.shape())))).getFirst();
            assertEquals(expectedOutput, output.descriptor());
            assertArrayEquals(variant.expected(), output.toFloatArray());
            session.save(path);
        }

        var saved = Artifacts.load(path);
        var revision = ModelRevision.open(saved);
        assertTrue(revision.authoredSource().isPresent());
        var pool = revision.definition().children().getLast();
        String dimensions = Integer.toString(variant.shape().rank() - 2);
        assertEquals("pool", pool.layer().name());
        assertEquals(variant.kind(), pool.layer().kind());
        assertEquals(Map.of("spatialDimensions", dimensions, "poolingPrecision", "FLOAT64"), pool.attributes());
        var castInput = new TensorDescriptor(DataType.FLOAT32, variant.shape());
        var exact = Model.builder().inputExact(castInput).precision(PrecisionPolicy.FLOAT64).named("pool");
        var standalone = variant.append().apply(exact).build();
        assertEquals(expectedOutput, standalone.outputDescriptor());
        assertEquals(pool.layer(), standalone.structure().children().getFirst().layer());
        var rebuilt = revision.build(true);
        assertEquals(expectedOutput, rebuilt.model().orElseThrow().outputDescriptor());
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
    }
}
