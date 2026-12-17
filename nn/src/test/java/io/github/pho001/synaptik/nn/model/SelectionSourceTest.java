package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.layers.Selection;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;
import org.junit.jupiter.params.provider.ValueSource;

import java.util.List;
import java.util.Map;
import java.util.function.BiFunction;
import java.util.stream.Stream;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertInstanceOf;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertSame;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.params.provider.Arguments.arguments;

class SelectionSourceTest {
    private static final TensorDescriptor DATA = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
    private static final TensorDescriptor TOP_VALUES = DATA.withShape(Shape.of(2, 2));
    private static final TensorDescriptor TOP_INDICES = new TensorDescriptor(DataType.INT64, TOP_VALUES.shape());

    @Test
    void standaloneTopKPublishesTwoAddressableResultsOfOneNativeOperation() {
        var source = Selection.topK("ranked", DATA, 2, -1, PrecisionPolicy.FLOAT32).source().orElseThrow();
        var use = source.structure();
        var ports = new AuthoredPorts(source.graph());
        assertEquals("ranked", use.layer().name());
        assertEquals("-1", use.attributes().get("axis"));
        assertEquals("2", use.attributes().get("k"));
        assertEquals(List.of(TOP_VALUES, TOP_INDICES), use.layer().outputs());

        var results = source.computation().graph().forwardOutputs().stream()
                .map(result -> unalias(ports, result)).toList();
        assertEquals(2, results.size());
        var values = results.getFirst();
        var indices = results.getLast();
        assertNotEquals(values, indices);
        var topK = ports.producer(values);
        assertSame(topK, ports.producer(indices));
        assertEquals(new GraphOperation.Primitive(new ReductionOperation.TopK(1, 2, true, true)), topK.operation());
        assertEquals(results, topK.outputs());
        assertEquals(1, source.inputs().size());
        var data = source.graph().inputs().get(source.inputs().getFirst().graphInputIndex());
        assertEquals(List.of(data), topK.inputs().stream().map(id -> unalias(ports, id)).toList());

        assertTrue(use.useId().isPresent());
        assertTrue(use.anchor().isEmpty());
        assertEquals(results, use.children().stream().map(child -> unalias(ports, rootResult(child))).toList());
    }

    @Test
    void encodedStandaloneTopKBothExposeOriginalDataRatherThanInternalOrderKeys() {
        var encoded = new TensorDescriptor(EncodedDataType.FLOAT8E4M3FN, DATA.shape());
        var source = Selection.topK("encoded", encoded, 1, -1, PrecisionPolicy.FLOAT32).source().orElseThrow();
        var ports = new AuthoredPorts(source.graph());
        var data = input(source, "input");
        var outputs = source.structure().children();
        var indexProducer = ports.producer(rootResult(outputs.getLast()));
        assertInstanceOf(ReductionOperation.TopK.class,
                assertInstanceOf(GraphOperation.Primitive.class, indexProducer.operation()).operation());
        assertNotEquals(data, unalias(ports, indexProducer.inputs().getFirst()));
        for (var output : outputs) {
            assertEquals(List.of(encoded), output.layer().inputs());
            assertEquals(List.of(data), ports.inputs(output));
        }
    }

    @ParameterizedTest
    @ValueSource(booleans = {false, true})
    void builderTopKPublishesOnlyTheRequestedNativeResult(boolean indices) {
        var builder = Model.builder().inputExact(DATA).named("ranked");
        var model = (indices ? builder.topKIndices(2, -1) : builder.topKValues(2, -1)).build();
        var source = model.source().orElseThrow();
        var use = source.structure().children().getFirst();
        var ports = new AuthoredPorts(source.graph());
        var result = publishedResult(source, use, indices ? TOP_INDICES : TOP_VALUES);
        var selected = unalias(ports, result);
        var topK = ports.producer(selected);
        assertEquals("-1", use.attributes().get("axis"));
        assertEquals("2", use.attributes().get("k"));
        assertEquals(List.of(input(source, "input")), ports.inputs(use));
        assertEquals(new GraphOperation.Primitive(new ReductionOperation.TopK(1, 2, true, true)), topK.operation());
        assertEquals(topK.outputs().get(indices ? 1 : 0), selected);
    }

    @Test
    void scalarOneHotPublishesABooleanClassVector() {
        var scalar = new TensorDescriptor(DataType.INT64, Shape.scalar());
        var source = Model.builder().inputExact(scalar).named("encode").oneHot(4).build().source().orElseThrow();
        var use = source.structure().children().getFirst();
        var ports = new AuthoredPorts(source.graph());
        var result = publishedResult(source, use, new TensorDescriptor(DataType.BOOL, Shape.of(4)));
        assertEquals("4", use.attributes().get("depth"));
        assertEquals(List.of(input(source, "input")), ports.inputs(use));
        assertEquals(new GraphOperation.Primitive(new IndexOperation.OneHot(4)),
                ports.producer(unalias(ports, result)).operation());
    }

    @Test
    void argMaxKeepsTheRequestedAxisAsASingletonAndPublishesInt64() {
        var source = Model.builder().inputExact(DATA).named("winner").argMax(-1, true).build().source().orElseThrow();
        var use = source.structure().children().getFirst();
        var ports = new AuthoredPorts(source.graph());
        var result = publishedResult(source, use, new TensorDescriptor(DataType.INT64, Shape.of(2, 1)));
        assertEquals("-1", use.attributes().get("axis"));
        assertEquals("true", use.attributes().get("keepDimensions"));
        assertEquals(List.of(input(source, "input")), ports.inputs(use));
        var primitive = assertInstanceOf(GraphOperation.Primitive.class, ports.producer(unalias(ports, result)).operation());
        var argMax = assertInstanceOf(ReductionOperation.ArgMax.class, primitive.operation());
        assertEquals(1, argMax.axis());
        assertTrue(argMax.keepDimensions());
    }

    static Stream<Arguments> gathers() {
        return Stream.of(
                gather("gather", (builder, ids) -> builder.gather(ids, -1),
                        new IndexOperation.Gather(-1), "axis", "-1", Shape.of(2, 2, 1)),
                gather("gatherElements", (builder, ids) -> builder.gatherElements(ids, -1),
                        new IndexOperation.GatherElements(-1), "axis", "-1", Shape.of(2, 1)),
                gather("gatherNd", (builder, ids) -> builder.gatherNd(ids, 1),
                        new IndexOperation.GatherNd(1), "batchDimensions", "1", Shape.of(2)));
    }

    private static Arguments gather(String kind, BiFunction<ModelBuilder, String, ModelBuilder> append,
                                    Operation operation, String attribute, String setting, Shape outputShape) {
        return arguments(kind, append, operation, attribute, setting, outputShape);
    }

    @ParameterizedTest(name = "{0}")
    @MethodSource("gathers")
    void gatherUsesTheNamedIndexPortEvenWhenAnotherInputHasTheSameDescriptor(String kind,
            BiFunction<ModelBuilder, String, ModelBuilder> append, Operation operation,
            String attribute, String setting, Shape outputShape) {
        var indexDescriptor = new TensorDescriptor(DataType.INT64, Shape.of(2, 1));
        for (String selection : List.of("left", "right")) {
            var builder = Model.builder().inputExact(DATA).input("left", indexDescriptor).input("right", indexDescriptor)
                    .named("lookup");
            var source = append.apply(builder, selection).build().source().orElseThrow();
            var use = source.structure().children().getFirst();
            var ports = new AuthoredPorts(source.graph());
            var left = input(source, "left");
            var right = input(source, "right");
            assertNotEquals(left, right);
            assertEquals(indexDescriptor, source.graph().value(left).descriptor());
            assertEquals(indexDescriptor, source.graph().value(right).descriptor());
            assertEquals(kind, use.layer().kind());
            assertEquals(Map.of(attribute, setting), use.attributes());
            assertEquals("data", AuthoredPorts.inputRole(use, 0));
            assertEquals("indices", AuthoredPorts.inputRole(use, 1));
            assertEquals(List.of(input(source, "input"), input(source, selection)), ports.inputs(use));
            var result = publishedResult(source, use, DATA.withShape(outputShape));
            assertEquals(new GraphOperation.Primitive(operation), ports.producer(unalias(ports, result)).operation());
        }
    }

    private static ValueId input(Model.Source source, String name) {
        return source.inputs().stream().filter(port -> port.name().equals(name)).findFirst()
                .map(port -> source.graph().inputs().get(port.graphInputIndex())).orElseThrow();
    }

    private static ValueId publishedResult(Model.Source source, ModelStructure use, TensorDescriptor descriptor) {
        var result = rootResult(use);
        assertEquals(List.of(result), source.computation().graph().forwardOutputs());
        assertEquals(descriptor, source.graph().value(result).descriptor());
        return result;
    }

    private static ValueId rootResult(ModelStructure use) {
        assertTrue(use.useId().isPresent(), () -> "Missing authored UUID for " + use.layer().name());
        var anchor = use.anchor().orElseThrow();
        assertEquals(List.of(), anchor.region());
        return anchor.result();
    }

    private static ValueId unalias(AuthoredPorts ports, ValueId result) {
        var producer = ports.producer(result);
        while (producer != null && producer.operation() instanceof GraphOperation.Alias) {
            result = producer.inputs().getFirst();
            producer = ports.producer(result);
        }
        return result;
    }
}
