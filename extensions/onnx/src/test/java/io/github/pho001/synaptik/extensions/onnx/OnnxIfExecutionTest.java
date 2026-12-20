package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.Artifacts;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelRevision;
import io.github.pho001.synaptik.execution.Execution;
import io.github.pho001.synaptik.execution.HostValue;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.AttributeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ModelProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.OperatorSetIdProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.ValueInfoProto;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.runtime.RuntimeConfiguration;
import io.github.pho001.synaptik.runtime.Runtimes;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

class OnnxIfExecutionTest {
    @TempDir Path directory;

    @Test void roundTripsNestedCapturesInitializersAndOrderedOutputs() throws Exception {
        var innerThen = GraphProto.newBuilder().setName("inner_then")
                .addInitializer(initializer("shift", 100, 200))
                .addNode(node("Add", "sum", "biased", "z"))
                .addNode(node("Sub", "shifted", "shift", "sum"))
                .addOutput(port("sum", OnnxTensor.FLOAT32, 2))
                .addOutput(port("shifted", OnnxTensor.FLOAT32, 2));
        var innerElse = GraphProto.newBuilder().setName("inner_else")
                .addNode(node("Sub", "difference", "y", "biased"))
                .addNode(node("Identity", "original_y", "y"))
                .addOutput(port("difference", OnnxTensor.FLOAT32, 2))
                .addOutput(port("original_y", OnnxTensor.FLOAT32, 2));
        var outerThen = GraphProto.newBuilder().setName("outer_then")
                .addInitializer(initializer("bias", 2, 4))
                .addNode(node("Add", "biased", "x", "bias"))
                .addNode(conditional("inner", innerThen, innerElse, "inner_first", "inner_second"))
                .addOutput(port("inner_first", OnnxTensor.FLOAT32, 2))
                .addOutput(port("inner_second", OnnxTensor.FLOAT32, 2));
        var outerElse = GraphProto.newBuilder().setName("outer_else")
                .addNode(node("Neg", "negated_w", "w"))
                .addNode(node("Identity", "original_w", "w"))
                .addOutput(port("negated_w", OnnxTensor.FLOAT32, 2))
                .addOutput(port("original_w", OnnxTensor.FLOAT32, 2));
        var graph = GraphProto.newBuilder().setName("nested_if")
                .addInput(port("outer", OnnxTensor.BOOL, 1)).addInput(port("inner", OnnxTensor.BOOL))
                .addInput(port("x", OnnxTensor.FLOAT32, 2)).addInput(port("y", OnnxTensor.FLOAT32, 2))
                .addInput(port("z", OnnxTensor.FLOAT32, 2)).addInput(port("w", OnnxTensor.FLOAT32, 2))
                .addNode(conditional("outer", outerThen, outerElse, "first", "second"))
                .addOutput(port("first", OnnxTensor.FLOAT32, 2)).addOutput(port("second", OnnxTensor.FLOAT32, 2));
        check(graph, List.of(
                new Sample(nestedInputs(true, true), List.of(floats(15, 31), floats(85, 169))),
                new Sample(nestedInputs(true, false), List.of(floats(28, 26), floats(40, 50))),
                new Sample(nestedInputs(false, true), List.of(floats(-5, -8), floats(5, 8)))), List.of());
    }

    @Test void aPrivateRandomUpdateIsNotAnEditablePublication() throws Exception {
        var yes = GraphProto.newBuilder().setName("sample").addNode(node("RandomUniformLike", "noise", "x"))
                .addOutput(port("noise", OnnxTensor.FLOAT32, 2));
        var no = GraphProto.newBuilder().setName("skip").addNode(node("Identity", "copy", "x"))
                .addOutput(port("copy", OnnxTensor.FLOAT32, 2));
        var graph = GraphProto.newBuilder().setName("random_if")
                .addInput(port("p", OnnxTensor.BOOL)).addInput(port("x", OnnxTensor.FLOAT32, 2))
                .addNode(conditional("p", yes, no, "y")).addOutput(port("y", OnnxTensor.FLOAT32, 2));
        var model = Onnx.read(source(graph));
        assertEquals(List.of("y"), model.program().outputNames());
        assertTrue(model.program().source().isEmpty());
        assertTrue(model.program().inference().bindings().stream().anyMatch(b -> b.updateIndex().isPresent()));
    }

    @Test void rejectsInvalidGatherOnlyWhenItsBranchIsSelected() throws Exception {
        var thenBranch = GraphProto.newBuilder().setName("gather")
                .addNode(node("Gather", "picked", "data", "index"))
                .addOutput(port("picked", OnnxTensor.FLOAT32, 1));
        var elseBranch = GraphProto.newBuilder().setName("fallback")
                .addNode(node("Identity", "unchanged", "safe"))
                .addOutput(port("unchanged", OnnxTensor.FLOAT32, 1));
        var graph = GraphProto.newBuilder().setName("lazy_if")
                .addInput(port("condition", OnnxTensor.BOOL)).addInput(port("data", OnnxTensor.FLOAT32, 3))
                .addInput(port("index", OnnxTensor.INT64, 1)).addInput(port("safe", OnnxTensor.FLOAT32, 1))
                .addNode(conditional("condition", thenBranch, elseBranch, "result"))
                .addOutput(port("result", OnnxTensor.FLOAT32, 1));
        check(graph, List.of(
                new Sample(gatherInputs(false, 3), List.of(floats(21))),
                new Sample(gatherInputs(true, -1), List.of(floats(7)))), gatherInputs(true, 3));
    }

    @Test void returnsTheSelectedBranchShapeAcrossBothFormats() throws Exception {
        var thenBranch = GraphProto.newBuilder().setName("two")
                .addNode(node("Identity", "result_two", "x"))
                .addOutput(port("result_two", OnnxTensor.FLOAT32, 2));
        var elseBranch = GraphProto.newBuilder().setName("one")
                .addNode(node("Identity", "result_one", "y"))
                .addOutput(port("result_one", OnnxTensor.FLOAT32, 1));
        var output = port("result", OnnxTensor.FLOAT32, 1);
        output.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).clearDimValue();
        var graph = GraphProto.newBuilder().setName("incompatible_if")
                .addInput(port("condition", OnnxTensor.BOOL)).addInput(port("x", OnnxTensor.FLOAT32, 2))
                .addInput(port("y", OnnxTensor.FLOAT32, 1))
                .addNode(conditional("condition", thenBranch, elseBranch, "result")).addOutput(output);
        check(graph, List.of(
                new Sample(List.of(predicate(Shape.scalar(), true), floats(1, 2), floats(3)), List.of(floats(1, 2))),
                new Sample(List.of(predicate(Shape.scalar(), false), floats(1, 2), floats(3)), List.of(floats(3)))), List.of());
    }

    @Test void doesNotBindAnOuterSymbolFromABranchLocalAnnotation() throws Exception {
        var annotation = port("result_x", OnnxTensor.FLOAT32, 2);
        annotation.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("N");
        var thenBranch = GraphProto.newBuilder().setName("annotated")
                .addNode(node("Identity", "result_x", "x")).addOutput(annotation);
        var elseBranch = GraphProto.newBuilder().setName("unannotated")
                .addNode(node("Identity", "result_y", "x")).addOutput(port("result_y", OnnxTensor.FLOAT32, 2));
        var y = port("y", OnnxTensor.FLOAT32, 2);
        y.getTypeBuilder().getTensorTypeBuilder().getShapeBuilder().getDimBuilder(0).setDimParam("N");
        var graph = GraphProto.newBuilder().setName("branch_annotation")
                .addInput(port("condition", OnnxTensor.BOOL)).addInput(port("x", OnnxTensor.FLOAT32, 2))
                .addInput(y)
                .addNode(conditional("condition", thenBranch, elseBranch, "result"))
                .addOutput(port("result", OnnxTensor.FLOAT32, 2));
        var source = source(graph);
        var failure = assertThrows(IOException.class, () -> Onnx.read(source));
        assertTrue(failure.getMessage().contains("Port result_x axis 0"), failure::getMessage);
    }

    private record Sample(List<HostValue> inputs, List<HostValue> outputs) {}

    private void check(GraphProto.Builder graph, List<Sample> samples, List<HostValue> rejectedInputs) throws Exception {
        var models = roundTrip(graph);
        for (String provider : List.of("xla", "iree")) {
            try (var runtime = Runtimes.open(RuntimeConfiguration.cpu(provider))) {
                for (int modelIndex = 0; modelIndex < models.size(); modelIndex++) {
                    String context = provider + (modelIndex == 0 ? " saved artifact" : " reimported ONNX");
                    try (var session = Execution.on(runtime).load(models.get(modelIndex)).compileInference()) {
                        for (var sample : samples) {
                            var actual = session.run(sample.inputs());
                            assertEquals(sample.outputs().size(), actual.size(), context);
                            for (int slot = 0; slot < actual.size(); slot++) {
                                var expected = sample.outputs().get(slot);
                                assertEquals(expected.descriptor(), actual.get(slot).descriptor(), context);
                                assertArrayEquals(expected.toFloatArray(), actual.get(slot).toFloatArray(), 0f, context);
                            }
                        }
                        if (!rejectedInputs.isEmpty()) {
                            var failure = assertThrows(IllegalArgumentException.class, () -> session.run(rejectedInputs), context);
                            assertTrue(failure.getMessage().contains("Index is outside its data axis"), failure::getMessage);
                        }
                    }
                }
            }
        }
    }

    private List<ModelArtifact> roundTrip(GraphProto.Builder graph) throws Exception {
        var source = source(graph);
        var saved = directory.resolve("native.synmodel");
        Artifacts.save(saved, Onnx.read(source));
        var loaded = Artifacts.load(saved);
        if (graph.getName().equals("incompatible_if")) assertTrue(loaded.program().source().isEmpty());
        if (graph.getName().equals("nested_if")) {
            var revision = ModelRevision.open(loaded);
            var sourceModel = revision.authoredSource().orElseThrow();
            var use = sourceModel.structure().children().getFirst();
            assertEquals("RegionIf", use.layer().kind());
            assertEquals(6, use.layer().inputs().size());
            assertEquals(2, use.children().getFirst().stateUses().size());
            var branch = sourceModel.computation().graph().graph().nodes().stream()
                    .filter(n -> n.operation() instanceof GraphOperation.If).findFirst().orElseThrow();
            var thenBody = ((GraphOperation.If) branch.operation()).whenTrue();
            var local = new ModelStructure.Anchor(List.of(new ModelStructure.RegionStep(branch.id(), "whenTrue")),
                    thenBody.results().getFirst());
            assertThrows(IllegalArgumentException.class, () -> revision.withPublication(0, local));
        }
        var exported = directory.resolve("export.onnx");
        Onnx.write(exported, loaded);
        return List.of(loaded, Onnx.read(exported));
    }

    private Path source(GraphProto.Builder graph) throws IOException {
        var source = directory.resolve("source.onnx");
        Files.write(source, ModelProto.newBuilder().setIrVersion(8).setGraph(graph)
                .addOpsetImport(OperatorSetIdProto.newBuilder().setVersion(17)).build().toByteArray());
        return source;
    }

    private static List<HostValue> nestedInputs(boolean outer, boolean inner) {
        return List.of(predicate(Shape.of(1), outer), predicate(Shape.scalar(), inner),
                floats(10, 20), floats(40, 50), floats(3, 7), floats(5, 8));
    }

    private static List<HostValue> gatherInputs(boolean condition, long index) {
        return List.of(predicate(Shape.scalar(), condition), floats(2, 5, 7), HostValue.longs(Shape.of(1), index), floats(21));
    }

    private static HostValue predicate(Shape shape, boolean value) {
        return HostValue.copyOf(new TensorDescriptor(DataType.BOOL, shape), new byte[]{(byte) (value ? 1 : 0)});
    }

    private static HostValue floats(float... values) {
        return HostValue.floats(Shape.of(values.length), values);
    }

    private static ValueInfoProto.Builder port(String name, OnnxTensor dtype, long... dimensions) {
        var info = ValueInfoProto.newBuilder().setName(name);
        var shape = info.getTypeBuilder().getTensorTypeBuilder().setElemType(dtype.number).getShapeBuilder();
        for (long dimension : dimensions) shape.addDimBuilder().setDimValue(dimension);
        return info;
    }

    private static TensorProto.Builder initializer(String name, float... values) {
        var tensor = TensorProto.newBuilder().setName(name).setDataType(OnnxTensor.FLOAT32.number).addDims(values.length);
        for (float value : values) tensor.addFloatData(value);
        return tensor;
    }

    private static NodeProto.Builder node(String kind, String output, String... inputs) {
        return NodeProto.newBuilder().setOpType(kind).addOutput(output).addAllInput(List.of(inputs));
    }

    private static NodeProto.Builder conditional(String predicate, GraphProto.Builder thenBranch, GraphProto.Builder elseBranch,
                                                  String... outputs) {
        return NodeProto.newBuilder().setOpType("If").addInput(predicate).addAllOutput(List.of(outputs))
                .addAttribute(branch("then_branch", thenBranch)).addAttribute(branch("else_branch", elseBranch));
    }

    private static AttributeProto.Builder branch(String name, GraphProto.Builder graph) {
        return AttributeProto.newBuilder().setName(name).setType(AttributeProto.AttributeType.GRAPH).setG(graph);
    }
}
