package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.initialization.Initializers;
import io.github.pho001.synaptik.nn.layers.Selection;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentInitialState;
import io.github.pho001.synaptik.nn.layers.recurrent.RecurrentOptions;
import io.github.pho001.synaptik.nn.layers.recurrent.SequenceLengths;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelBuilder;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.xla.XlaBackend;
import java.io.IOException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.function.Supplier;
import java.util.function.UnaryOperator;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.EnumSource;
import org.junit.jupiter.params.provider.ValueSource;
import static org.junit.jupiter.api.Assertions.*;

/** Public fluent consumers, checked against independent host window/recurrence calculus. */
class ConfiguredLayerExecutionTest {
    @ParameterizedTest
    @ValueSource(strings = {"INT32", "INT64"})
    void exactIntegerSumKeepsItsDtypeAndLowBitsUnderAutocast(DataType type) {
        long first = type == DataType.INT64 ? 9_007_199_254_740_993L : 16_777_217L;
        var data = HostValue.fromNestedArray(type, new long[][]{{first, -2, 4}, {4, -7, 0}});
        var input = Tensor.input(data.descriptor());
        var sum = Model.builder().inputExact(input.descriptor()).precision(PrecisionPolicy.MIXED_BFLOAT16)
                .sum(-1, false).build();
        try (var runtime = XlaBackend.open()) {
            var actual = Execution.on(runtime).compute(sum.forward(input), Map.of(input, data));
            var expected = HostValue.fromNestedArray(type, new long[]{first + 2, -3});
            assertEquals(expected.descriptor(), actual.descriptor());
            assertArrayEquals(expected.toByteArray(), actual.toByteArray());
        }
    }

    @ParameterizedTest
    @CsvSource({"BFLOAT16, BFLOAT16", "MIXED_BFLOAT16, FLOAT32"})
    void exactBfloat16SumAndMeanUseTheModelAutocast(PrecisionPolicy policy, DataType outputType) {
        var data = HostValue.fromNestedArray(DataType.BFLOAT16, new float[][]{{256, 1}, {-1, -2}});
        var input = Tensor.input(data.descriptor());
        var sum = Model.builder().inputExact(input.descriptor()).precision(policy).sum(-1, false).build();
        var mean = Model.builder().inputExact(input.descriptor()).precision(policy).mean(-1, true).build();
        try (var runtime = XlaBackend.open()) {
            var results = Execution.on(runtime).compute(List.of(sum.forward(input), mean.forward(input)), Map.of(input, data));
            var expectedSum = HostValue.fromNestedArray(outputType, new float[]{257, -3});
            var expectedMean = HostValue.fromNestedArray(outputType, new float[][]{{128.5f}, {-1.5f}});
            assertEquals(expectedSum.descriptor(), results.getFirst().descriptor());
            assertArrayEquals(expectedSum.toByteArray(), results.getFirst().toByteArray());
            assertEquals(expectedMean.descriptor(), results.getLast().descriptor());
            assertArrayEquals(expectedMean.toByteArray(), results.getLast().toByteArray());
        }
    }

    @ParameterizedTest
    @CsvSource({"BFLOAT16, BFLOAT16", "MIXED_BFLOAT16, FLOAT32"})
    void exactFloatingReductionsUseTheModelAutocast(PrecisionPolicy policy, DataType outputType) {
        record Reduction(UnaryOperator<ModelBuilder> append, float first, float second) {}
        var data = HostValue.fromNestedArray(DataType.BFLOAT16, new float[][]{{4, 4}, {-1, 256}});
        var input = Tensor.input(data.descriptor());
        var cases = List.of(
                new Reduction(b -> b.logSumExp(-1, false), (float) (4 + Math.log(2)), 256),
                new Reduction(b -> b.variance(-1, false), 0, 16_512.25f),
                new Reduction(b -> b.standardDeviation(-1, false), 0, 128.5f),
                new Reduction(b -> b.l1Norm(-1, false), 8, 257),
                new Reduction(b -> b.l2Norm(-1, false), (float) Math.sqrt(32), (float) Math.sqrt(65_537)));
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (var reduction : cases) {
                var builder = Model.builder().inputExact(input.descriptor()).precision(policy);
                var model = reduction.append().apply(builder).build();
                var output = execution.compute(model.forward(input), Map.of(input, data));
                var expected = HostValue.fromNestedArray(outputType, new float[]{reduction.first(), reduction.second()});
                var kind = model.layers().getLast().kind();
                assertEquals(expected.descriptor(), output.descriptor(), kind);
                assertArrayEquals(expected.toByteArray(), output.toByteArray(), kind);
            }
        }
    }

    @ParameterizedTest
    @CsvSource({"INT32, FLOAT64", "INT32, MIXED_FLOAT16", "INT64, MIXED_BFLOAT16", "FLOAT16, MIXED_FLOAT16",
            "BFLOAT16, MIXED_BFLOAT16", "FLOAT32, MIXED_BFLOAT16"})
    void exactMinMaxAndProdPreserveValuesAndDtype(DataType type, PrecisionPolicy policy) {
        long first = type == DataType.INT64 ? 9_007_199_254_740_993L : 2;
        var data = HostValue.fromNestedArray(type, new long[][]{{first, -3, 4}, {-5, 2, -1}});
        var input = Tensor.input(data.descriptor());
        Supplier<ModelBuilder> builder = () -> Model.builder().inputExact(input.descriptor()).precision(policy);
        var expectedRows = List.of(new long[]{-5, -3, -1}, new long[]{first, 2, 4}, new long[]{-5 * first, -6, -4});

        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (boolean keep : List.of(false, true)) {
                int[] axes = {-2};
                var reductions = List.of(builder.get().min(axes, keep), builder.get().max(axes, keep),
                        builder.get().prod(axes, keep));
                axes[0] = -1;
                var outputs = reductions.stream().map(b -> b.build().forward(input)).toList();
                var results = execution.compute(outputs, Map.of(input, data));
                for (int i = 0; i < results.size(); i++) {
                    var row = expectedRows.get(i);
                    var expected = HostValue.fromNestedArray(type, keep ? new long[][]{row} : row);
                    assertEquals(expected.descriptor(), results.get(i).descriptor());
                    assertArrayEquals(expected.toByteArray(), results.get(i).toByteArray());
                }
            }
            int[] none = {};
            var unreduced = List.of(builder.get().min(none, false), builder.get().max(none, false),
                    builder.get().prod(none, false));
            var outputs = unreduced.stream().map(b -> b.build().forward(input)).toList();
            for (var output : execution.compute(outputs, Map.of(input, data))) {
                assertEquals(data.descriptor(), output.descriptor());
                assertArrayEquals(data.toByteArray(), output.toByteArray());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactZerosAndOnesUseOnlyTheReferenceDescriptor(PrecisionPolicy policy) {
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (var type : DataType.values()) {
                var input = Tensor.input(type, Shape.of(2, 3));
                var zeros = Model.builder().inputExact(input.descriptor()).precision(policy).zerosLike().build();
                var ones = Model.builder().inputExact(input.descriptor()).precision(policy).onesLike().build();
                var results = execution.compute(List.of(zeros.forward(input), ones.forward(input)), Map.of());
                assertEquals(input.descriptor(), results.getFirst().descriptor());
                assertEquals(input.descriptor(), results.getLast().descriptor());
                var expectedZeros = HostValue.fromNestedArray(type, new int[][]{{0, 0, 0}, {0, 0, 0}});
                var expectedOnes = HostValue.fromNestedArray(type, new int[][]{{1, 1, 1}, {1, 1, 1}});
                assertArrayEquals(expectedZeros.toByteArray(), results.getFirst().toByteArray(), type.name());
                assertArrayEquals(expectedOnes.toByteArray(), results.getLast().toByteArray(), type.name());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactFullAndIotaUseTheRequestedTypesAndIgnoreReferenceValues(PrecisionPolicy policy) {
        var input = Tensor.input(DataType.BOOL, Shape.scalar());
        var shape = Shape.of(2, 3);
        long value = 9_007_199_254_740_993L;
        var fill = Model.builder().inputExact(input.descriptor()).precision(policy).full(shape, ScalarValue.int64(value)).build();
        var grid = Model.builder().inputExact(input.descriptor()).precision(policy).iota(shape, -2, DataType.INT64).build();

        try (var runtime = XlaBackend.open()) {
            var outputs = Execution.on(runtime).compute(List.of(fill.forward(input), grid.forward(input)), Map.of());
            var expected = new TensorDescriptor(DataType.INT64, shape);
            assertEquals(expected, outputs.getFirst().descriptor());
            assertEquals(expected, outputs.getLast().descriptor());
            assertArrayEquals(new long[]{value, value, value, value, value, value}, outputs.getFirst().toLongArray());
            assertArrayEquals(new long[]{0, 0, 0, 1, 1, 1}, outputs.getLast().toLongArray());
        }
    }

    @Test
    void constantSourcesRespectTheCastReferenceAndTheirExplicitParameters() {
        var input = Tensor.input(DataType.FLOAT64, Shape.of(2, 3));
        Supplier<ModelBuilder> afterCast = () -> Model.builder().input(input.descriptor())
                .precision(PrecisionPolicy.FLOAT64).reshape(3, 2).cast(DataType.FLOAT32);
        long fill = 9_007_199_254_740_993L;
        var zeros = afterCast.get().zerosLike().build().forward(input);
        var ones = afterCast.get().onesLike().build().forward(input);
        var filled = afterCast.get().full(Shape.of(2), ScalarValue.int64(fill)).build().forward(input);
        var coordinates = afterCast.get().iota(Shape.of(2, 3, 1), -2, DataType.INT32).build().forward(input);

        try (var runtime = XlaBackend.open()) {
            var outputs = Execution.on(runtime).compute(List.of(zeros, ones, filled, coordinates),
                    Map.of(input, HostValue.doubles(input.descriptor().shape(), 2, 3, 4, 5, 6, 7)));
            var reference = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 2));
            assertEquals(List.of(reference, reference, new TensorDescriptor(DataType.INT64, Shape.of(2)),
                    new TensorDescriptor(DataType.INT32, Shape.of(2, 3, 1))),
                    outputs.stream().map(HostValue::descriptor).toList());
            assertArrayEquals(new float[]{0, 0, 0, 0, 0, 0}, outputs.get(0).toFloatArray());
            assertArrayEquals(new float[]{1, 1, 1, 1, 1, 1}, outputs.get(1).toFloatArray());
            assertArrayEquals(new long[]{fill, fill}, outputs.get(2).toLongArray());
            assertArrayEquals(new int[]{0, 1, 2, 0, 1, 2}, outputs.get(3).toIntArray());
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {true, false})
    void activationsKeepFloat32AndDistinguishBothGeluVariants(boolean exactInput) {
        record Activation(UnaryOperator<ModelBuilder> append, double expected) {}
        double x = -3;
        double sigmoid = 1 / (1 + Math.exp(-x));
        var cases = List.of(new Activation(ModelBuilder::identity, x),
                new Activation(ModelBuilder::tanh, Math.tanh(x)), new Activation(ModelBuilder::sigmoid, sigmoid),
                new Activation(ModelBuilder::gelu, -0.0040496941),
                new Activation(ModelBuilder::geluTanhApproximation, -0.0036373921),
                new Activation(ModelBuilder::silu, x * sigmoid));
        var shape = Shape.of(1);
        var input = Tensor.input(exactInput ? DataType.FLOAT32 : DataType.FLOAT64, shape);
        var bindings = Map.of(input, exactInput ? HostValue.floats(shape, (float) x) : HostValue.doubles(shape, x));
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (var activation : cases) {
                var builder = Model.builder().precision(PrecisionPolicy.FLOAT64);
                if (exactInput) builder.inputExact(input.descriptor());
                else builder.input(input.descriptor()).cast(DataType.FLOAT32);
                var model = activation.append().apply(builder).build();
                var kind = model.layers().getLast().kind();
                var output = execution.compute(model.forward(input), bindings);
                assertEquals(new TensorDescriptor(DataType.FLOAT32, shape), output.descriptor(), kind);
                assertEquals(activation.expected(), output.toFloatArray()[0], 1e-6, kind);
            }
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactGathersReadDataThenIndicesWithoutRounding(PrecisionPolicy policy) {
        var data = Tensor.input(DataType.FLOAT32, Shape.of(2, 3));
        var columns = Tensor.input(DataType.INT64, Shape.of(2, 1));
        var tuples = Tensor.input(DataType.INT32, Shape.of(2, 1));
        Supplier<ModelBuilder> exact = () -> Model.builder().inputExact(data.descriptor()).precision(policy);
        var gather = exact.get().input("columns", columns.descriptor()).gather("columns", -1).build();
        var elements = exact.get().input("columns", columns.descriptor()).gatherElements("columns", -1).build();
        var nd = exact.get().input("tuples", tuples.descriptor()).gatherNd("tuples", 1).build();
        assertEquals(List.of(data.descriptor(), columns.descriptor()), gather.inputDescriptors());
        assertEquals(gather.inputDescriptors(), elements.inputDescriptors());
        assertEquals(List.of(data.descriptor(), tuples.descriptor()), nd.inputDescriptors());

        var inputs = List.of(data, columns);
        float exactValue = Math.nextUp(1f);
        var bindings = Map.of(data, HostValue.floats(data.descriptor().shape(), 0, 1, exactValue, 3, 4, 5),
                columns, HostValue.longs(columns.descriptor().shape(), 2, 0),
                tuples, HostValue.ints(tuples.descriptor().shape(), 2, 1));
        try (var runtime = XlaBackend.open()) {
            var outputs = Execution.on(runtime).compute(List.of(gather.forward(inputs).getFirst(),
                    elements.forward(inputs).getFirst(), nd.forward(List.of(data, tuples)).getFirst()), bindings);
            assertEquals(List.of(Shape.of(2, 2, 1), Shape.of(2, 1), Shape.of(2)).stream()
                    .map(data.descriptor()::withShape).toList(), outputs.stream().map(HostValue::descriptor).toList());
            assertArrayEquals(new float[]{exactValue, 0, 5, 3}, outputs.get(0).toFloatArray());
            assertArrayEquals(new float[]{exactValue, 3}, outputs.get(1).toFloatArray());
            assertArrayEquals(new float[]{exactValue, 4}, outputs.get(2).toFloatArray());
        }
    }

    @Test
    void gathersReadTheirNamedIndicesAfterCastAndReopening(@TempDir Path directory) throws IOException {
        var dataShape = Shape.of(2, 3, 2);
        var rows = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var indices = new TensorDescriptor(DataType.INT32, Shape.of(2, 2, 1));
        var model = Model.builder().input(new TensorDescriptor(DataType.FLOAT64, dataShape)).precision(PrecisionPolicy.FLOAT64)
                .input("rows", rows).input("coordinates", indices).input("columns", indices)
                .cast(DataType.FLOAT32).named("takeRows").gather("rows", -2)
                .named("takeColumns").gatherElements("columns", -1)
                .named("takeCoordinates").gatherNd("coordinates", 1).build();
        var inputs = List.of(HostValue.doubles(dataShape, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
                HostValue.longs(rows.shape(), 2, 0), HostValue.ints(indices.shape(), 1, 0, 1, 0),
                HostValue.ints(indices.shape(), 1, 0, 0, 1));
        var expected = new float[]{1, 6, 8, 11};
        var path = directory.resolve("gathers.synmodel");
        try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).inference(model).compile()) {
            var output = session.run(inputs).getFirst();
            assertEquals(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2, 1)), output.descriptor());
            assertArrayEquals(expected, output.toFloatArray());
            session.save(path);
        }

        var saved = Artifacts.load(path);
        var revision = ModelRevision.open(saved);
        assertTrue(revision.authoredSource().isPresent());
        var steps = revision.definition().children().subList(1, 4);
        assertEquals(List.of("takeRows", "takeColumns", "takeCoordinates"), steps.stream().map(s -> s.layer().name()).toList());
        assertEquals(List.of("gather", "gatherElements", "gatherNd"), steps.stream().map(s -> s.layer().kind()).toList());
        assertEquals(List.of(rows, indices, indices), steps.stream().map(s -> s.layer().inputs().get(1)).toList());
        var rowOutput = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2, 2));
        var columnOutput = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 2, 1));
        assertEquals(List.of(rowOutput, columnOutput, columnOutput), steps.stream().map(s -> s.layer().outputs().getFirst()).toList());
        assertEquals(List.of(Map.of("axis", "-2"), Map.of("axis", "-1"), Map.of("batchDimensions", "1")),
                steps.stream().map(s -> s.attributes()).toList());
        var source = revision.authoredSource().orElseThrow();
        var ports = new AuthoredPorts(source.graph());
        assertEquals(List.of("rows", "columns", "coordinates"), steps.stream().map(step -> {
            var indicesInput = ports.inputs(step).getLast();
            return source.inputs().stream().filter(inputPort -> source.graph().inputs().get(inputPort.graphInputIndex()).equals(indicesInput))
                    .findFirst().orElseThrow().name();
        }).toList());
        var rebuilt = revision.build(true);
        assertEquals(saved.program().inference(), rebuilt.artifact().program().inference());
        try (var runtime = XlaBackend.open(); var session = Execution.on(runtime).inference(rebuilt.model().orElseThrow()).compile()) {
            assertArrayEquals(expected, session.run(inputs).getFirst().toFloatArray());
        }
    }

    @Test
    void topKReturnsSortedValuesAndOriginalIndicesAlongTheCastActivationAxis() {
        var shape = Shape.of(3, 4);
        var input = Tensor.input(DataType.FLOAT64, shape);
        Supplier<ModelBuilder> afterCast = () -> Model.builder().input(input.descriptor())
                .precision(PrecisionPolicy.FLOAT64).cast(DataType.FLOAT32);
        var values = afterCast.get().topKValues(2, -2).build().forward(input);
        var indices = afterCast.get().topKIndices(2, -2).build().forward(input);
        var narrowed = input.cast(DataType.FLOAT32);
        var standalone = Selection.topK("rank", narrowed.descriptor(), 2, -2, PrecisionPolicy.FLOAT64);
        assertEquals(Map.of("k", "2", "axis", "-2"), standalone.structure().attributes());
        var tuple = standalone.forward(List.of(narrowed));

        try (var runtime = XlaBackend.open()) {
            // The first two entries in column 1 tie only after the FLOAT32 cast.
            var outputs = Execution.on(runtime).compute(List.of(values, indices, tuple.getFirst(), tuple.getLast()),
                    Map.of(input, HostValue.doubles(shape, 1, 1, 7, 0, 9, 1.00000001, -1, 8, 3, -4, 6, 2)));
            var resultShape = Shape.of(2, 4);
            for (var output : List.of(outputs.get(0), outputs.get(2))) {
                assertEquals(new TensorDescriptor(DataType.FLOAT32, resultShape), output.descriptor());
                assertArrayEquals(new float[]{9, 1, 7, 8, 3, 1, 6, 2}, output.toFloatArray());
            }
            for (var output : List.of(outputs.get(1), outputs.get(3))) {
                assertEquals(new TensorDescriptor(DataType.INT64, resultShape), output.descriptor());
                assertArrayEquals(new long[]{1, 0, 0, 1, 2, 1, 2, 2}, output.toLongArray());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(PrecisionPolicy.class)
    void exactSelectionPreservesFloatPrecisionAndAcceptsScalarClassIds(PrecisionPolicy policy) {
        var shape = Shape.of(2, 3);
        var input = Tensor.input(DataType.FLOAT32, shape);
        Supplier<ModelBuilder> builder = () -> Model.builder().inputExact(input.descriptor()).precision(policy);
        var selected = builder.get().select(-1, -2).build().forward(input);
        var maxima = builder.get().argMax(-1, true).build().forward(input);
        var minima = builder.get().argMin(-1, false).build().forward(input);
        var id = Tensor.input(DataType.INT64, Shape.scalar());
        var mask = Model.builder().inputExact(id.descriptor()).precision(policy).oneHot(3).build().forward(id);

        float above = Math.nextUp(1f), below = Math.nextDown(1f);
        var bindings = Map.of(input, HostValue.floats(shape, 1, above, 1, 1, below, 1),
                id, HostValue.longs(Shape.scalar(), 1));
        try (var runtime = XlaBackend.open()) {
            var outputs = Execution.on(runtime).compute(List.of(selected, maxima, minima, mask), bindings);
            assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2)),
                    new TensorDescriptor(DataType.INT64, Shape.of(2, 1)), new TensorDescriptor(DataType.INT64, Shape.of(2)),
                    new TensorDescriptor(DataType.BOOL, Shape.of(3))), outputs.stream().map(HostValue::descriptor).toList());
            assertArrayEquals(new float[]{above, below}, outputs.get(0).toFloatArray());
            assertArrayEquals(new long[]{1, 0}, outputs.get(1).toLongArray());
            assertArrayEquals(new long[]{0, 1}, outputs.get(2).toLongArray());
            assertArrayEquals(new byte[]{0, 1, 0}, outputs.get(3).toByteArray());
        }
    }

    @Test
    void selectionAfterCastPreservesCoordinatesAndReturnsTypedIndicesAndIndicators() {
        var shape = Shape.of(2, 3, 4);
        var input = Tensor.input(DataType.FLOAT64, shape);
        var selected = Model.builder().input(input.descriptor()).precision(PrecisionPolicy.FLOAT64)
                .cast(DataType.FLOAT32).select(-1, -2).build().forward(input);
        var maxima = Model.builder().input(selected.descriptor()).argMax(-1, true).build().forward(selected);
        var minima = Model.builder().input(selected.descriptor()).argMin(-1, false).build().forward(selected);
        var indicators = Model.builder().input(minima.descriptor()).oneHot(5).build().forward(minima);

        var data = HostValue.doubles(shape,
                0, 0, 9, 0,  0, 0, 4, 0,  0, 0, 9, 0,
                0, 0, 2, 0,  0, 0, 2, 0,  0, 0, 8, 0);
        try (var runtime = XlaBackend.open()) {
            var outputs = Execution.on(runtime).compute(List.of(selected, maxima, minima, indicators), Map.of(input, data));
            assertEquals(List.of(new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3)),
                    new TensorDescriptor(DataType.INT64, Shape.of(2, 1)),
                    new TensorDescriptor(DataType.INT64, Shape.of(2)),
                    new TensorDescriptor(DataType.BOOL, Shape.of(2, 5))),
                    outputs.stream().map(HostValue::descriptor).toList());
            assertArrayEquals(new float[]{9, 4, 9, 2, 2, 8}, outputs.get(0).toFloatArray());
            assertArrayEquals(new long[]{0, 2}, outputs.get(1).toLongArray());
            assertArrayEquals(new long[]{1, 0}, outputs.get(2).toLongArray());
            assertArrayEquals(new byte[]{0, 1, 0, 0, 0, 1, 0, 0, 0, 0}, outputs.get(3).toByteArray());
        }
    }

    @Test
    void groupedStridedPaddedDilatedConvolutionsExecuteAndDifferentiateInEveryRank() {
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            for (int rank = 1; rank <= 3; rank++) for (boolean bias : List.of(false, true)) {
                long[] shape = new long[rank + 2];
                Arrays.fill(shape, 4); shape[0] = 1; shape[1] = 4;
                ModelBuilder builder = Model.builder().input(DataType.FLOAT64, shape);
                switch (rank) {
                    case 1 -> builder.conv1d(4, 2, new Conv1dAttrs(2, 1, 2, 2), bias);
                    case 2 -> builder.conv2d(4, 2, 2, new Conv2dAttrs(2, 2, 1, 1, 2, 2, 2), bias);
                    case 3 -> builder.conv3d(4, 2, 2, 2, new Conv3dAttrs(2, 2, 2, 1, 1, 1, 2, 2, 2, 2), bias);
                }
                Model model = builder.build();
                List<Tensor> inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
                Tensor x = inputs.getFirst(), weight = model.stateInputs().get("layers/0/weight");
                Tensor offset = model.stateInputs().get("layers/0/bias");
                double[] values = sequence((int) x.descriptor().shape().elementCount(), .03125);
                double[] weights = sequence((int) weight.descriptor().shape().elementCount(), -.015625);
                double[] offsets = {.125, -.25, .375, -.5};
                var bindings = new LinkedHashMap<Tensor, HostValue>();
                put(bindings, x, values); put(bindings, weight, weights);
                if (bias) put(bindings, offset, offsets);
                Tensor output = model.forward(inputs).getFirst();
                int windows = power(2, rank), kernels = power(2, rank), spatial = power(4, rank);
                double[] expected = new double[4 * windows], dx = new double[values.length], dw = new double[weights.length], db = new double[4];
                for (int outChannel = 0; outChannel < 4; outChannel++) for (int window = 0; window < windows; window++) {
                    int out = outChannel * windows + window;
                    expected[out] = bias ? offsets[outChannel] : 0;
                    for (int in = 0; in < 2; in++) for (int k = 0; k < kernels; k++) {
                        int source = windowSource(window, k, rank, 2, 4);
                        if (source >= 0) expected[out] += values[(outChannel / 2 * 2 + in) * spatial + source]
                                * weights[(outChannel * 2 + in) * kernels + k];
                    }
                    for (int in = 0; in < 2; in++) for (int k = 0; k < kernels; k++) {
                        int source = windowSource(window, k, rank, 2, 4);
                        if (source < 0) continue;
                        int xi = (outChannel / 2 * 2 + in) * spatial + source, wi = (outChannel * 2 + in) * kernels + k;
                        dx[xi] += 2 * expected[out] * weights[wi];
                        dw[wi] += 2 * expected[out] * values[xi];
                    }
                    db[outChannel] += 2 * expected[out];
                }
                long[] outputShape = new long[rank + 2]; Arrays.fill(outputShape, 2); outputShape[0] = 1; outputShape[1] = 4;
                assertEquals(Shape.of(outputShape), output.descriptor().shape());
                assertArrayEquals(expected, execution.compute(output, bindings).toDoubleArray(), 1e-11);
                var targets = new ArrayList<>(List.of(x, weight)); if (bias) targets.add(offset);
                var result = execution.backward(output.mul(output).sum(), targets, bindings);
                assertArrayEquals(dx, result.gradients().get(0).toDoubleArray(), 1e-10);
                assertArrayEquals(dw, result.gradients().get(1).toDoubleArray(), 1e-10);
                if (bias) assertArrayEquals(db, result.gradients().get(2).toDoubleArray(), 1e-10);
            }
        }
    }

    @Test
    void groupedTransposedConvolutionUsesInputFirstWeightsAndDifferentiatesAsymmetricWindows() {
        var shape = Shape.of(1, 2, 2);
        var x = Tensor.input(DataType.FLOAT32, shape);
        var geometry = new TransposedConvolution(List.of(new TransposedConvolution.Axis(2, 1, 1, 0, 1, -1, 2)),
                SpatialOperation.PoolPadding.EXPLICIT, 2, true);
        var model = Model.builder().input(x.descriptor()).precision(PrecisionPolicy.FLOAT32)
                .seed(7).biases(Initializers.constant(.25)).named("up").convTranspose(4, geometry).build();
        var weight = model.stateInputs().get("up/weight");
        var bias = model.stateInputs().get("up/bias");
        var output = model.forward(x);
        var gradient = output.sum().backward();
        var bindings = Map.of(x, HostValue.floats(shape, 1, 3, 2, 4),
                weight, HostValue.floats(Shape.of(2, 2, 2), 2, 5, 7, 11, 13, 17, 19, 23),
                bias, HostValue.copyOf(bias.descriptor(), model.initialState().data("up/bias")));
        for (String provider : List.of("xla", "iree")) try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
            var result = Execution.on(runtime).compute(
                    List.of(output, gradient.get(x), gradient.get(weight), gradient.get(bias)), bindings);
            assertEquals(Shape.of(1, 4, 4), result.getFirst().descriptor().shape(), provider);
            assertArrayEquals(new float[]{5.25f, 6.25f, 15.25f, .25f, 11.25f, 21.25f, 33.25f, .25f,
                    34.25f, 52.25f, 68.25f, .25f, 46.25f, 76.25f, 92.25f, .25f}, result.getFirst().toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{16, 25, 40, 72}, result.get(1).toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{3, 4, 3, 4, 4, 6, 4, 6}, result.get(2).toFloatArray(), 0, provider);
            assertArrayEquals(new float[]{4, 4, 4, 4}, result.get(3).toFloatArray(), 0, provider);
        }
    }

    @Test
    void windowPoolingPreparesFloat64BeforeTakingTheMaximumOrMean() {
        var shape = Shape.of(1, 1, 4);
        var input = Tensor.input(DataType.FLOAT32, shape);
        var window = new MaxPool1dAttrs(2, 2, 0, 1, false);
        var policy = PrecisionPolicy.FLOAT64;
        var exact = Model.builder().inputExact(input.descriptor()).precision(policy).named("pool").maxPool1d(window).build();
        var maximum = Model.builder().input(input.descriptor()).precision(policy).named("pool").maxPool1d(window).build();
        var mean = Model.builder().input(input.descriptor()).precision(policy).named("pool")
                .averagePool1d(new AveragePool1dAttrs(2, 2, 0, 1, false)).build();
        float next = Math.nextUp(1f);

        try (var runtime = XlaBackend.open()) {
            var outputs = Execution.on(runtime).compute(List.of(exact.forward(input), maximum.forward(input), mean.forward(input)),
                    Map.of(input, HostValue.floats(shape, -2, -3, 1, next)));
            assertEquals(DataType.FLOAT32, outputs.getFirst().descriptor().dataType());
            assertEquals(DataType.FLOAT64, outputs.get(1).descriptor().dataType());
            assertEquals(DataType.FLOAT64, outputs.getLast().descriptor().dataType());
            assertArrayEquals(new float[]{-2, next}, outputs.getFirst().toFloatArray(), 0);
            assertArrayEquals(new double[]{-2, next}, outputs.get(1).toDoubleArray(), 0);
            assertArrayEquals(new double[]{-2.5, (1.0 + next) / 2}, outputs.getLast().toDoubleArray(), 0);
        }
    }

    @ParameterizedTest
    @CsvSource({"FLOAT64, FLOAT64", "FLOAT16, MIXED_FLOAT16", "BFLOAT16, BFLOAT16",
            "BFLOAT16, MIXED_BFLOAT16", "FLOAT32, MIXED_BFLOAT16"})
    void everyPoolingRankHonorsStridePaddingDilationCeilAndDifferentiatesItsWindows(DataType type, PrecisionPolicy policy) {
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            for (int rank = 1; rank <= 3; rank++) for (boolean maximum : List.of(false, true)) {
                long[] shape = new long[rank + 2]; Arrays.fill(shape, 4); shape[0] = shape[1] = 1;
                var builder = Model.builder().inputExact(new TensorDescriptor(type, Shape.of(shape))).precision(policy);
                switch (rank) {
                    case 1 -> { if (maximum) builder.maxPool1d(new MaxPool1dAttrs(2, 2, 1, 2, true));
                                else builder.averagePool1d(new AveragePool1dAttrs(2, 2, 1, 2, true)); }
                    case 2 -> { if (maximum) builder.maxPool2d(new MaxPool2dAttrs(2, 2, 2, 2, 1, 1, 2, 2, true));
                                else builder.averagePool2d(new AveragePool2dAttrs(2, 2, 2, 2, 1, 1, 2, 2, true)); }
                    case 3 -> { if (maximum) builder.maxPool3d(new MaxPool3dAttrs(2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, true));
                                else builder.averagePool3d(new AveragePool3dAttrs(2, 2, 2, 2, 2, 2, 1, 1, 1, 2, 2, 2, true)); }
                }
                Model model = builder.build();
                Tensor x = Tensor.input(model.inputDescriptor()), output = model.forward(x);
                double[] values = sequence(power(4, rank), type == DataType.FLOAT32 ? 1 + 1.0 / 512 : .125);
                double[] expected = new double[power(3, rank)], gradient = new double[values.length];
                int kernels = power(2, rank);
                for (int window = 0; window < expected.length; window++) {
                    int selected = -1;
                    for (int k = 0; k < kernels; k++) {
                        int source = windowSource(window, k, rank, 3, 4);
                        if (source < 0) continue;
                        if (maximum) {
                            if (selected < 0 || values[source] > values[selected]) selected = source;
                        } else { expected[window] += values[source] / kernels; gradient[source] += 1.0 / kernels; }
                    }
                    if (maximum) { expected[window] = values[selected]; gradient[selected]++; }
                }
                long[] outputShape = new long[rank + 2]; Arrays.fill(outputShape, 3); outputShape[0] = outputShape[1] = 1;
                var descriptor = new TensorDescriptor(type, Shape.of(outputShape));
                assertEquals(descriptor, model.outputDescriptor());
                var bindings = Map.of(x, typed(x, values));
                var actual = execution.compute(output, bindings);
                assertEquals(descriptor, actual.descriptor());
                assertArrayEquals(typed(output, expected).toByteArray(), actual.toByteArray());
                var adjoint = execution.backward(output.sum(), List.of(x), bindings).gradients().getFirst();
                assertArrayEquals(typed(x, gradient).toByteArray(), adjoint.toByteArray());
            }
        }
    }

    @ParameterizedTest
    @EnumSource(RecurrentDirection.class)
    void finalHiddenUsesTheLastValidStateWithImplicitAndExplicitLengths(RecurrentDirection direction) {
        var features = HostValue.doubles(Shape.of(3, 2, 1), .2, -.1, .5, .3, -.2, .7);
        var fullLengths = HostValue.longs(Shape.of(2), 3, 3);
        var mixedLengths = HostValue.longs(Shape.of(2), 3, 1);
        var families = List.<BiFunction<ModelBuilder, RecurrentOptions, ModelBuilder>>of(
                ModelBuilder::rnn, ModelBuilder::gru, ModelBuilder::lstm);
        Supplier<ModelBuilder> builder = () -> Model.builder().input(features.descriptor()).seed(42);
        try (var runtime = XlaBackend.open()) {
            var execution = Execution.on(runtime);
            for (var family : families) {
                var full = family.apply(builder.get(),
                        new RecurrentOptions(1, direction, RecurrentInitialState.ZERO, SequenceLengths.FULL));
                var shared = family.apply(builder.get(),
                        new RecurrentOptions(1, direction, RecurrentInitialState.ZERO, SequenceLengths.SHARED_INPUT));
                try (var dense = execution.inference(shared.build()).compile();
                     var implicit = execution.inference(full.finalHidden().build()).compile();
                     var explicit = execution.inference(shared.finalHidden().build()).compile()) {
                    var states = dense.run(List.of(features, fullLengths)).getFirst().toDoubleArray();
                    // Time-major [3,2,1]: forward finishes at t=2 and reverse at t=0.
                    int lastPair = direction == RecurrentDirection.FORWARD ? 4 : 0;
                    var terminal = implicit.run(List.of(features)).getFirst();
                    assertEquals(Shape.of(2, 1), terminal.descriptor().shape());
                    assertArrayEquals(new double[]{states[lastPair], states[lastPair + 1]}, terminal.toDoubleArray(), 1e-12);
                    assertArrayEquals(terminal.toDoubleArray(),
                            explicit.run(List.of(features, fullLengths)).getFirst().toDoubleArray(), 1e-12);
                    var prefixStates = dense.run(List.of(features, mixedLengths)).getFirst().toDoubleArray();
                    assertNotEquals(states[lastPair + 1], prefixStates[1], 1e-12);
                    assertArrayEquals(new double[]{states[lastPair], prefixStates[1]},
                            explicit.run(List.of(features, mixedLengths)).getFirst().toDoubleArray(), 1e-12);
                }
            }
        }
    }

    @Test
    void reverseAndForwardRecurrentFamiliesUseRuntimeHiddenAndCellIncludingZeroLengthGradients() {
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            for (int gates : List.of(1, 3, 4)) for (RecurrentDirection direction : RecurrentDirection.values())
                    for (boolean lengths : List.of(false, true)) {
                var options = new RecurrentOptions(1, direction, RecurrentInitialState.INPUT,
                        lengths ? SequenceLengths.SHARED_INPUT : SequenceLengths.FULL);
                ModelBuilder builder = Model.builder().input(DataType.FLOAT64, 3, 2, 1);
                switch (gates) {
                    case 1 -> builder.rnn(options);
                    case 3 -> builder.gru(options);
                    case 4 -> builder.lstm(options);
                }
                Model model = lengths ? builder.finalHidden().build() : builder.lastTimeStep().build();
                List<Tensor> inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
                int initial = lengths ? 2 : 1;
                var targets = new ArrayList<>(List.of(inputs.getFirst(), inputs.get(initial)));
                var arrays = new ArrayList<>(List.of(new double[]{.2, -.1, .5, .3, -.2, .7}, new double[]{.25, -.375}));
                if (gates == 4) { targets.add(inputs.get(initial + 1)); arrays.add(new double[]{.5, -.25}); }
                // StateSchema sorts by name, not recurrent argument order.
                targets.add(model.stateInputs().get("layers/0/inputWeight"));
                targets.add(model.stateInputs().get("layers/0/hiddenWeight"));
                targets.add(model.stateInputs().get("layers/0/bias"));
                arrays.add(sequence(gates, .125)); arrays.add(sequence(gates, -.0625)); arrays.add(sequence(gates, .03125));
                var bindings = new LinkedHashMap<Tensor, HostValue>();
                if (lengths) bindings.put(inputs.get(1), HostValue.longs(Shape.of(2), 2, 0));
                for (int i = 0; i < targets.size(); i++) put(bindings, targets.get(i), arrays.get(i));
                Tensor output = model.forward(inputs).getFirst();
                double[] expected = recurrentOracle(gates, direction, lengths, arrays);
                assertArrayEquals(expected, execution.compute(output, bindings).toDoubleArray(), 1e-12);
                var result = execution.backward(output.sum(), targets, bindings);
                for (int i = 0; i < targets.size(); i++) {
                    double[] gradient = new double[arrays.get(i).length];
                    for (int j = 0; j < gradient.length; j++) {
                        double old = arrays.get(i)[j], epsilon = 1e-5;
                        arrays.get(i)[j] = old + epsilon; double plus = Arrays.stream(recurrentOracle(gates, direction, lengths, arrays)).sum();
                        arrays.get(i)[j] = old - epsilon; double minus = Arrays.stream(recurrentOracle(gates, direction, lengths, arrays)).sum();
                        arrays.get(i)[j] = old; gradient[j] = (plus - minus) / (2 * epsilon);
                    }
                    assertArrayEquals(gradient, result.gradients().get(i).toDoubleArray(), 2e-9, "gates=" + gates + " direction=" + direction + " target=" + i);
                }
                arrays.get(1)[0] += .5;
                put(bindings, inputs.get(initial), arrays.get(1));
                double[] changed = execution.compute(output, bindings).toDoubleArray();
                assertArrayEquals(recurrentOracle(gates, direction, lengths, arrays), changed, 1e-12);
                assertNotEquals(expected[0], changed[0]);
                if (lengths) assertEquals(-.375, changed[1]);
            }
        }
    }

    @Test
    void configuredGroupedConvolutionPreservesEveryComputeAndParameterDtype() {
        try (var runtime = XlaBackend.open()) {
            for (PrecisionPolicy policy : PrecisionPolicy.values()) {
                Model model = Model.builder().input(DataType.FLOAT32, 1, 2, 2).precision(policy)
                        .conv1d(2, 1, new Conv1dAttrs(1, 0, 1, 2), false).build();
                Tensor x = Tensor.input(model.inputDescriptor()), weight = model.stateInputs().get("layers/0/weight");
                Tensor output = model.forward(x);
                var bindings = Map.of(x, HostValue.floats(Shape.of(1, 2, 2), 1, 2, 3, 4),
                        weight, typed(weight, .5, -.25));
                HostValue actual = Execution.on(runtime).compute(output, bindings);
                assertEquals(policy.computeType(), actual.descriptor().dataType());
                assertArrayEquals(typed(output, .5, 1, -.75, -1).toByteArray(), actual.toByteArray());
                HostValue gradient = Execution.on(runtime).backward(output.sum(), List.of(weight), bindings).gradients().getFirst();
                assertEquals(policy.parameterType(), gradient.descriptor().dataType());
                assertArrayEquals(typed(weight, 3, 7).toByteArray(), gradient.toByteArray());
            }
        }
    }

    @Test
    void runtimeRecurrentStateAndItsGradientsFollowEveryPrecisionPolicy() {
        try (var runtime = XlaBackend.open()) {
            Execution execution = Execution.on(runtime);
            for (PrecisionPolicy policy : PrecisionPolicy.values()) for (int gates : List.of(1, 3, 4)) {
                var options = new RecurrentOptions(1, RecurrentDirection.REVERSE, RecurrentInitialState.INPUT,
                        SequenceLengths.SHARED_INPUT);
                ModelBuilder builder = Model.builder().input(DataType.FLOAT32, 2, 1, 1).precision(policy);
                switch (gates) {
                    case 1 -> builder.rnn(options);
                    case 3 -> builder.gru(options);
                    case 4 -> builder.lstm(options);
                }
                Model model = builder.finalHidden().build();
                List<Tensor> inputs = model.inputDescriptors().stream().map(Tensor::input).toList();
                var bindings = new LinkedHashMap<Tensor, HostValue>();
                bindings.put(inputs.get(0), HostValue.floats(Shape.of(2, 1, 1), 1, 2));
                bindings.put(inputs.get(1), HostValue.longs(Shape.of(1), 1));
                bindings.put(inputs.get(2), typed(inputs.get(2), .5));
                if (gates == 4) bindings.put(inputs.get(3), typed(inputs.get(3), .25));
                for (Tensor parameter : model.stateInputs().values()) bindings.put(parameter,
                        typed(parameter, new double[(int) parameter.descriptor().shape().elementCount()]));
                Tensor output = model.forward(inputs).getFirst();
                assertEquals(policy.computeType(), output.descriptor().dataType());
                double tanhCell = Math.tanh(.125);
                double expected = gates == 1 ? 0 : gates == 3 ? .25 : .5 * tanhCell;
                assertEquals(expected, execution.compute(output.cast(DataType.FLOAT64), bindings).toDoubleArray()[0], .001);
                List<Tensor> targets = gates == 4 ? List.of(inputs.get(2), inputs.get(3)) : List.of(inputs.get(2));
                var gradients = execution.backward(output.sum(), targets, bindings).gradients();
                for (HostValue gradient : gradients) assertEquals(policy.parameterType(), gradient.descriptor().dataType());
                assertArrayEquals(typed(inputs.get(2), gates == 3 ? .5 : 0).toByteArray(), gradients.get(0).toByteArray());
                if (gates == 4) {
                    Tensor cellGradient = Tensor.input(gradients.get(1).descriptor());
                    double actual = execution.compute(cellGradient.cast(DataType.FLOAT64), Map.of(cellGradient, gradients.get(1))).toDoubleArray()[0];
                    assertEquals(.25 * (1 - tanhCell * tanhCell), actual, .002);
                }
            }
        }
    }

    private static double[] recurrentOracle(int gates, RecurrentDirection direction, boolean lengths, List<double[]> arrays) {
        double[] x = arrays.get(0), initial = arrays.get(1), initialCell = gates == 4 ? arrays.get(2) : null;
        int parameters = gates == 4 ? 3 : 2;
        double[] w = arrays.get(parameters), u = arrays.get(parameters + 1), bias = arrays.get(parameters + 2), result = new double[2];
        for (int row = 0; row < 2; row++) {
            int length = lengths ? (row == 0 ? 2 : 0) : 3;
            double hidden = initial[row], cell = initialCell == null ? 0 : initialCell[row];
            double[] outputs = new double[3];
            for (int step = 0; step < length; step++) {
                int time = direction == RecurrentDirection.FORWARD ? step : length - 1 - step;
                double[] a = new double[gates], b = new double[gates];
                for (int gate = 0; gate < gates; gate++) { a[gate] = x[time * 2 + row] * w[gate] + bias[gate]; b[gate] = hidden * u[gate]; }
                if (gates == 1) hidden = Math.tanh(a[0] + b[0]);
                else if (gates == 3) {
                    double reset = sigmoid(a[0] + b[0]), update = sigmoid(a[1] + b[1]);
                    double candidate = Math.tanh(a[2] + reset * b[2]); hidden = candidate + update * (hidden - candidate);
                } else {
                    cell = sigmoid(a[1] + b[1]) * cell + sigmoid(a[0] + b[0]) * Math.tanh(a[2] + b[2]);
                    hidden = sigmoid(a[3] + b[3]) * Math.tanh(cell);
                }
                outputs[time] = hidden;
            }
            result[row] = lengths ? hidden : outputs[2];
        }
        return result;
    }

    private static double sigmoid(double x) { return 1 / (1 + Math.exp(-x)); }
    private static int power(int base, int exponent) { int result = 1; for (int i = 0; i < exponent; i++) result *= base; return result; }

    // All tested spatial axes have kernel=2, stride=2, padding=1, dilation=2.
    private static int windowSource(int window, int kernel, int rank, int outputExtent, int inputExtent) {
        int source = 0, multiplier = 1;
        for (int axis = 0; axis < rank; axis++) {
            int at = window % outputExtent * 2 - 1 + kernel % 2 * 2;
            if (at < 0 || at >= inputExtent) return -1;
            source += at * multiplier; multiplier *= inputExtent; window /= outputExtent; kernel /= 2;
        }
        return source;
    }

    private static double[] sequence(int size, double scale) {
        double[] result = new double[size]; for (int i = 0; i < size; i++) result[i] = (i + 1) * scale; return result;
    }

    private static void put(Map<Tensor, HostValue> bindings, Tensor tensor, double[] values) {
        bindings.put(tensor, HostValue.doubles(tensor.descriptor().shape(), values));
    }

    private static HostValue typed(Tensor tensor, double... values) {
        // Convert through the public exact primitive-carrier API, then retain the declared geometry.
        HostValue flat = HostValue.fromNestedArray(tensor.descriptor().dataType(), values);
        return HostValue.copyOf(tensor.descriptor(), flat.toByteArray());
    }
}
