package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorShapeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxShapeAnnotationTest {
    @TempDir Path directory;

    @Test void repairsOnlyAnnotationsOnTheInferredBatch() throws Exception {
        var source = source(batchReshape(-1));
        var original = Files.readAllBytes(source);
        var declared = Onnx.readWithBatchDiagnostics(source, false);
        assertEquals(new Onnx.BatchShapeConflict("middle", 0, 1, "batch"), declared.batchShapeConflicts().getFirst());
        var repaired = Onnx.readWithBatchDiagnostics(source, true);
        assertEquals(List.of(new Onnx.BatchShapeConflict("middle", 0, 1, "batch"),
                new Onnx.BatchShapeConflict("output", 0, 1, "batch")), repaired.batchShapeConflicts());
        assertArrayEquals(original, Files.readAllBytes(source));
        var input = HostValue.longs(Shape.of(2, 3), new long[]{1, 2, 3, 4, 5, 6});
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var strict = Execution.on(runtime).load(declared.model()).polymorphic().compileInference();
             var dynamic = Execution.on(runtime).load(repaired.model()).polymorphic().compileInference()) {
            assertThrows(IllegalArgumentException.class, () -> strict.run(List.of(input)));
            var actual = dynamic.run(List.of(input)).getFirst();
            assertEquals(Shape.of(2, 1, 3), actual.descriptor().shape());
            assertArrayEquals(input.toLongArray(), actual.toLongArray());
        }
    }

    @Test void repairKeepsTheElementCountRequiredByAReshapeOperation() throws Exception {
        var imported = Onnx.readWithBatchDiagnostics(source(batchReshape(1)), true);
        try (var runtime = Runtimes.open(RuntimeConfiguration.cpu("xla"));
             var session = Execution.on(runtime).load(imported.model()).polymorphic().compileInference()) {
            var single = HostValue.longs(Shape.of(1, 3), new long[]{1, 2, 3});
            assertEquals(Shape.of(1, 1, 3), session.run(List.of(single)).getFirst().descriptor().shape());
            var doubleBatch = HostValue.longs(Shape.of(2, 3), new long[]{1, 2, 3, 4, 5, 6});
            assertThrows(IllegalArgumentException.class, () -> session.run(List.of(doubleBatch)));
        }
    }

    private static GraphProto.Builder batchReshape(long leadingSize) {
        var input = symbolic("input", "batch");
        input.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().addDimBuilder().setDimValue(3);
        var middle = input.clone().setName("middle");
        axis(middle).setDimValue(1);
        var output = middle.clone().setName("output");
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder()
                .getDimBuilder(1).setDimValue(1);
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().addDimBuilder().setDimValue(3);
        return graph().addInput(input).addValueInfo(middle).addOutput(output)
                .addInitializer(TensorProto.newBuilder().setName("sizes").setDataType(OnnxTensor.INT64.number)
                        .addDims(3).addInt64Data(leadingSize).addInt64Data(1).addInt64Data(3))
                .addNode(NodeProto.newBuilder().setOpType("Identity").addInput("input").addOutput("middle"))
                .addNode(NodeProto.newBuilder().setOpType("Reshape").addInput("middle").addInput("sizes").addOutput("output"));
    }

    @Test void restoresNamedEqualityOnInputsOutputsAndAUsedIntermediate() throws Exception {
        var graph = graph().addInput(symbolic("a", "A")).addInput(symbolic("b", "B")).addInput(symbolic("ref", "Q"))
                .addValueInfo(symbolic("joined", "Q"))
                .addNode(concat("joined", "a", "b"))
                .addNode(concat("twice", "b", "b"))
                .addNode(concat("combined", "joined", "ref"))
                .addOutput(symbolic("twice", "Q")).addOutput(vector("combined"));
        var trip = roundTrip(graph);
        assertChecks(trip, 2);
        assertEquals("Q", extent(trip.exported().getInput(2)).getDimParam());
        assertEquals("Q", extent(trip.exported().getOutput(0)).getDimParam());
        assertEquals(1, trip.exported().getValueInfoCount());
        assertEquals("Q", extent(trip.exported().getValueInfo(0)).getDimParam());
        assertEquals(1, trip.exported().getValueInfo(0).getType().getTensorType().getShape().getDimCount());
        run(trip, List.of(sample(List.of(values(), values(), values()), new long[0], new long[0]),
                sample(List.of(values(1, 2), values(3, 4), values(5, 6, 7, 8)),
                       new long[]{3, 4, 3, 4}, new long[]{1, 2, 3, 4, 5, 6, 7, 8})),
                List.of(values(1), values(3, 4), values(5, 6, 7, 8)));
    }

    @Test void carriesForwardAliasedDerivedExtentsEvenWhenTheFirstValueIsDead() throws Exception {
        var graph = graph().addInput(symbolic("a", "A")).addInput(symbolic("b", "B")).addInput(symbolic("c", "C"))
                .addValueInfo(symbolic("unused", "joined_extent"))
                .addNode(concat("unused", "a", "b"))
                .addNode(concat("twice", "c", "c"))
                .addOutput(symbolic("twice", "joined_extent"));
        var trip = roundTrip(graph);
        assertChecks(trip, 1);
        var captured = trip.loaded().program().inference().graph().graph();
        assertEquals(1, captured.nodes().size(), "The source data computation was dead");
        assertEquals(1, trip.exported().getValueInfoCount());
        var witness = trip.exported().getValueInfo(0).getType().getTensorType().getShape();
        assertEquals(2, witness.getDimCount());
        assertEquals(0, witness.getDim(1).getDimValue());
        var exportedSymbol = extent(trip.exported().getOutput(0)).getDimParam();
        assertFalse(exportedSymbol.isEmpty());
        assertEquals(exportedSymbol, witness.getDim(0).getDimParam());
        run(trip, List.of(sample(List.of(values(), values(), values()), new long[0]),
                sample(List.of(values(1), values(2, 3, 4), values(5, 6)), new long[]{5, 6, 5, 6})),
                List.of(values(1, 2), values(3, 4, 5), values(6, 7)));
    }

    @Test void restoresADeclaredFixedDerivedOutputWithoutSpecializingItsInputs() throws Exception {
        var output = vector("joined");
        axis(output).setDimValue(4);
        var trip = roundTrip(graph().addInput(symbolic("a", "A")).addInput(symbolic("b", "B"))
                .addNode(concat("joined", "a", "b")).addOutput(output));
        assertChecks(trip, 1);
        assertEquals("A", extent(trip.exported().getInput(0)).getDimParam());
        assertEquals("B", extent(trip.exported().getInput(1)).getDimParam());
        assertEquals(4, extent(trip.exported().getOutput(0)).getDimValue());
        run(trip, List.of(sample(List.of(values(), values(1, 2, 3, 4)), new long[]{1, 2, 3, 4}),
                sample(List.of(values(1, 2), values(3, 4)), new long[]{1, 2, 3, 4})),
                List.of(values(1), values(2, 3)));
    }

    @Test void attributesTransitiveStaticDeclarationConflictsToTheSourceValueAndAxis() throws Exception {
        var two = vector("two");
        axis(two).setDimValue(2);
        var three = vector("three");
        axis(three).setDimValue(3);
        var graph = graph().addInput(symbolic("a", "A")).addInput(two).addInput(three)
                .addNode(concat("derived", "a", "a"))
                .addNode(node("Identity", "fixed_two", "two"))
                .addNode(node("Identity", "fixed_three", "three"))
                .addValueInfo(symbolic("derived", "S")).addValueInfo(symbolic("fixed_two", "S"))
                .addOutput(symbolic("fixed_three", "S"));
        var failure = assertThrows(IOException.class, () -> read(graph));
        assertTrue(failure.getMessage().contains("Port fixed_three axis 0"), failure::getMessage);
        assertTrue(failure.getMessage().contains("declares 2 but the tensor has 3"), failure::getMessage);
    }

    @Test void stillSpecializesAnExplicitConcretePackageBinding() throws Exception {
        var source = read(graph().addInput(symbolic("a", "A")).addNode(concat("twice", "a", "a"))
                .addOutput(vector("twice")));
        var program = source.program();
        var fixed = new ModelProgram(program.inference(), Optional.empty(), Map.of(new DynamicDimension("A"), 3L))
                .withPortNames(program.inputNames(), program.outputNames());
        var output = directory.resolve("concrete.onnx");
        Onnx.write(output, new ModelArtifact(fixed, source.state()));
        var exported = ModelProto.parseFrom(Files.readAllBytes(output)).getGraph();
        assertEquals(3, extent(exported.getInput(0)).getDimValue());
        assertEquals(6, extent(exported.getOutput(0)).getDimValue());
    }

    private record Trip(ModelArtifact loaded, ModelArtifact reimported, GraphProto exported) {}
    private record Sample(List<HostValue> inputs, List<long[]> outputs) {}

    private Trip roundTrip(GraphProto.Builder source) throws IOException {
        var saved = directory.resolve("model.synmodel");
        Artifacts.save(saved, read(source));
        var loaded = Artifacts.loadCurrent(saved);
        var exported = directory.resolve("export.onnx");
        Onnx.write(exported, loaded);
        var reimported = Onnx.read(exported);
        assertEquals(loaded.program().portNames(), reimported.program().portNames());
        return new Trip(loaded, reimported, ModelProto.parseFrom(Files.readAllBytes(exported)).getGraph());
    }

    private ModelArtifact read(GraphProto.Builder graph) throws IOException {
        return Onnx.read(source(graph));
    }

    private Path source(GraphProto.Builder graph) throws IOException {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        return source;
    }

    private static void assertChecks(Trip trip, int count) {
        for (var model : List.of(trip.loaded(), trip.reimported())) {
            var bindings = model.program().dimensions();
            assertEquals(count, bindings.size());
            bindings.forEach((dimension, extent) -> {
                assertTrue(dimension instanceof ExpressionDimension formula
                        && formula.expression() instanceof DimensionExpression.EqualityCheck, dimension::toString);
                assertEquals(0L, extent.longValue());
            });
        }
    }

    private static void run(Trip trip, List<Sample> samples, List<HostValue> invalid) {
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (var model : List.of(trip.loaded(), trip.reimported())) {
                    try (var session = Execution.on(runtime).load(model).polymorphic().compileInference()) {
                        for (var sample : samples) {
                            var actual = session.run(sample.inputs());
                            assertEquals(sample.outputs().size(), actual.size(), provider);
                            for (int i = 0; i < actual.size(); i++) {
                                var expected = sample.outputs().get(i);
                                assertEquals(Shape.of(expected.length), actual.get(i).descriptor().shape(), provider);
                                assertArrayEquals(expected, actual.get(i).toLongArray(), provider);
                            }
                        }
                        assertThrows(IllegalArgumentException.class, () -> session.run(invalid), provider);
                    }
                }
            }
        }
    }

    private static Sample sample(List<HostValue> inputs, long[]... outputs) {
        return new Sample(inputs, List.of(outputs));
    }

    private static HostValue values(long... data) {
        return HostValue.longs(Shape.of(data.length), data);
    }

    private static GraphProto.Builder graph() {
        return GraphProto.newBuilder().setName("shape_annotations");
    }

    private static ValueInfoProto.Builder vector(String name) {
        var info = ValueInfoProto.newBuilder().setName(name);
        info.getTypeBuilder().getTensorTypeBuilder().setElemType(OnnxTensor.INT64.number).getShapeBuilder().addDimBuilder();
        return info;
    }

    private static ValueInfoProto.Builder symbolic(String name, String dimension) {
        var info = vector(name);
        axis(info).setDimParam(dimension);
        return info;
    }

    private static TensorShapeProto.Dimension.Builder axis(ValueInfoProto.Builder info) {
        return info.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0);
    }

    private static TensorShapeProto.Dimension extent(ValueInfoProto info) {
        return info.getType().getTensorType().getShape().getDim(0);
    }

    private static NodeProto.Builder concat(String output, String... inputs) {
        return node("Concat", output, inputs).addAttribute(AttributeProto.newBuilder().setName("axis")
                .setType(AttributeProto.AttributeType.INT).setI(0));
    }

    private static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }
}
