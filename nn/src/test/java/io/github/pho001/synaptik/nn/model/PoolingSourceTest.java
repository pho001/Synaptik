package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.ir.GraphDependencies;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.AveragePool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.AveragePool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool2dAttrs;
import io.github.pho001.synaptik.tensor.operation.MaxPool3dAttrs;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

import java.util.List;
import java.util.Map;
import java.util.function.UnaryOperator;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.params.provider.Arguments.arguments;

class PoolingSourceTest {
    static Stream<Arguments> windows() {
        var line = Map.of("ceilMode", "true",
                "kernelWidth", "2", "strideWidth", "3", "paddingWidth", "1", "dilationWidth", "2");
        var plane = Map.of("ceilMode", "false",
                "kernelHeight", "3", "strideHeight", "2", "paddingHeight", "0", "dilationHeight", "1",
                "kernelWidth", "2", "strideWidth", "3", "paddingWidth", "1", "dilationWidth", "2");
        var volume = Map.ofEntries(Map.entry("ceilMode", "true"),
                Map.entry("kernelDepth", "2"), Map.entry("strideDepth", "4"),
                Map.entry("paddingDepth", "2"), Map.entry("dilationDepth", "3"),
                Map.entry("kernelHeight", "3"), Map.entry("strideHeight", "2"),
                Map.entry("paddingHeight", "0"), Map.entry("dilationHeight", "1"),
                Map.entry("kernelWidth", "2"), Map.entry("strideWidth", "3"),
                Map.entry("paddingWidth", "1"), Map.entry("dilationWidth", "2"));
        var max2d = new MaxPool2dAttrs(3, 2, 2, 3, 0, 1, 1, 2, false);
        var average2d = new AveragePool2dAttrs(3, 2, 2, 3, 0, 1, 1, 2, false);
        var max3d = new MaxPool3dAttrs(2, 3, 2, 4, 2, 3, 2, 0, 1, 3, 1, 2, true);
        var average3d = new AveragePool3dAttrs(2, 3, 2, 4, 2, 3, 2, 0, 1, 3, 1, 2, true);
        return Stream.of(
                pooling("MaxPool1d", b -> b.maxPool1d(new MaxPool1dAttrs(2, 3, 1, 2, true)),
                        Shape.of(2, 3, 6), Shape.of(2, 3, 3), line,
                        new SpatialOperation.MaxPool2d(new MaxPool2dAttrs(1, 2, 1, 3, 0, 1, 1, 2, true))),
                pooling("AveragePool1d", b -> b.averagePool1d(new AveragePool1dAttrs(2, 3, 1, 2, true)),
                        Shape.of(2, 3, 6), Shape.of(2, 3, 3), line,
                        new SpatialOperation.AveragePool2d(new AveragePool2dAttrs(1, 2, 1, 3, 0, 1, 1, 2, true))),
                pooling("MaxPool2d", b -> b.maxPool2d(max2d), Shape.of(2, 3, 7, 6), Shape.of(2, 3, 3, 2),
                        plane, new SpatialOperation.MaxPool2d(max2d)),
                pooling("AveragePool2d", b -> b.averagePool2d(average2d), Shape.of(2, 3, 7, 6), Shape.of(2, 3, 3, 2),
                        plane, new SpatialOperation.AveragePool2d(average2d)),
                pooling("MaxPool3d", b -> b.maxPool3d(max3d), Shape.of(2, 3, 11, 5, 6), Shape.of(2, 3, 4, 2, 3),
                        volume, new SpatialOperation.MaxPool3d(max3d)),
                pooling("AveragePool3d", b -> b.averagePool3d(average3d), Shape.of(2, 3, 11, 5, 6), Shape.of(2, 3, 4, 2, 3),
                        volume, new SpatialOperation.AveragePool3d(average3d)));
    }

    static Stream<Arguments> globals() {
        var line = Shape.of(2, 3, 5);
        var plane = Shape.of(2, 3, 5, 7);
        var volume = Shape.of(2, 3, 5, 7, 9);
        return Stream.of(
                global("globalMaxPool1d", ModelBuilder::globalMaxPool1d, line, new ReductionOperation.Max(List.of(2), false)),
                global("globalAveragePool1d", ModelBuilder::globalAveragePool1d, line, new ReductionOperation.Mean(List.of(2), false)),
                global("globalMaxPool2d", ModelBuilder::globalMaxPool2d, plane, new ReductionOperation.Max(List.of(2, 3), false)),
                global("globalAveragePool2d", ModelBuilder::globalAveragePool2d, plane, new ReductionOperation.Mean(List.of(2, 3), false)),
                global("globalMaxPool3d", ModelBuilder::globalMaxPool3d, volume, new ReductionOperation.Max(List.of(2, 3, 4), false)),
                global("globalAveragePool3d", ModelBuilder::globalAveragePool3d, volume, new ReductionOperation.Mean(List.of(2, 3, 4), false)));
    }

    private static Arguments pooling(String kind, UnaryOperator<ModelBuilder> append, Shape input, Shape output,
                                     Map<String, String> settings, Operation operation) {
        return arguments(kind, append, input, output, settings, operation);
    }

    private static Arguments global(String kind, UnaryOperator<ModelBuilder> append, Shape input, Operation operation) {
        return pooling(kind, append, input, Shape.of(2, 3),
                Map.of("spatialDimensions", Integer.toString(input.rank() - 2)), operation);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource({"windows", "globals"})
    void poolingPublishesTheDeclaredGeometryAndUsesTheExactLogicalOperand(String kind, UnaryOperator<ModelBuilder> append,
            Shape inputShape, Shape outputShape, Map<String, String> settings, Operation operation) {
        assertPooling(kind, append, inputShape, outputShape, settings, operation, DataType.FLOAT32);
        if (kind.contains("Average")) {
            assertPooling(kind, append, inputShape, outputShape, settings, operation, DataType.BFLOAT16);
        }
    }

    private static void assertPooling(String kind, UnaryOperator<ModelBuilder> append, Shape inputShape, Shape outputShape,
            Map<String, String> settings, Operation operation, DataType inputType) {
        var declared = new TensorDescriptor(inputType, inputShape);
        for (boolean exact : new boolean[]{false, true}) {
            var builder = Model.builder().precision(PrecisionPolicy.FLOAT64);
            if (exact) builder.inputExact(declared);
            else builder.input(declared);
            var model = append.apply(builder.named("pool")).build();
            var source = model.source().orElseThrow();
            var graph = source.graph();
            var use = source.structure().children().getFirst();
            var ports = new AuthoredPorts(graph);
            var runtimeInput = graph.inputs().get(source.inputs().getFirst().graphInputIndex());
            var stepType = exact ? inputType : DataType.FLOAT64;
            var expectedInput = new TensorDescriptor(stepType, inputShape);
            var expectedOutput = new TensorDescriptor(stepType, outputShape);

            assertEquals("pool", use.layer().name());
            assertEquals(kind, use.layer().kind());
            assertTrue(use.useId().isPresent());
            var anchor = use.anchor().orElseThrow();
            assertEquals(List.of(), anchor.region());
            assertEquals(List.of(anchor.result()), source.computation().graph().forwardOutputs());
            assertEquals(expectedOutput, graph.value(anchor.result()).descriptor());
            assertEquals(expectedOutput, model.outputDescriptor());
            assertEquals(List.of(expectedOutput), use.layer().outputs());
            settings.forEach((name, value) -> assertEquals(value, use.attributes().get(name), name));

            assertEquals(declared, graph.value(runtimeInput).descriptor());
            assertEquals(List.of(expectedInput), use.layer().inputs());
            var logicalInputs = ports.inputs(use);
            assertEquals(1, logicalInputs.size());
            var data = logicalInputs.getFirst();
            assertEquals(expectedInput, graph.value(data).descriptor());
            if (exact) {
                assertEquals(runtimeInput, data);
            } else {
                var cast = ports.producer(data);
                assertNotNull(cast);
                assertEquals(new GraphOperation.Primitive(new Operation.Cast(DataType.FLOAT64)), cast.operation());
                assertEquals(List.of(runtimeInput), cast.inputs());
            }

            // The authored result may have aliases or rank adapters; follow its dependencies instead of prescribing them.
            var dependencies = GraphDependencies.from(graph, List.of(anchor.result()));
            var expectedOperation = new GraphOperation.Primitive(operation);
            assertTrue(graph.nodes().stream().anyMatch(node -> dependencies.includes(node.id())
                    && expectedOperation.equals(node.operation())
                    && GraphDependencies.from(graph, node.inputs()).uses(data)),
                    () -> "Published result does not pool its logical operand with " + operation);
        }
    }
}
