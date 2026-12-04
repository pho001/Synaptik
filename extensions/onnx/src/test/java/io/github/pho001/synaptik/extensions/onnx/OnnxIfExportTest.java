package io.github.pho001.synaptik.extensions.onnx;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.GraphProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.NodeProto;
import io.github.pho001.synaptik.extensions.onnx.internal.OnnxProto.TensorProto;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.state.StateSnapshot;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.shape.DynamicDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.stream.IntStream;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import static org.junit.jupiter.api.Assertions.*;

class OnnxIfExportTest {
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());
    private static final TensorDescriptor INT32 = new TensorDescriptor(DataType.INT32, Shape.scalar());

    @Test void exportsLiveResidualsInOrderAndFillsInactiveSlotsFromCaptures(@TempDir Path directory) throws Exception {
        var vector = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("rows")));
        var formals = graph(List.of(vector, INT32), List.of(), 2, 0, 1);
        var thenRegion = new GraphRegion(formals, ids(0), ids(0, 1));
        var elseRegion = new GraphRegion(formals, ids(0), ids(1));
        var logical = graph(List.of(BOOL, vector, INT32, vector, vector, INT32, INT32),
                List.of(node(new GraphOperation.If(thenRegion, elseRegion), ids(0, 1, 2), ids(3, 4, 5, 6))),
                3, 3, 4, 6);
        var nativeModel = artifact(logical, List.of("if_then", "region_output", "count"), List.of("result", "saved", "taken_count"));
        var conditional = OnnxExport.prepare(nativeModel, Onnx.ExportOptions.DEFAULT).embedded().getGraph().getNode(0);
        assertEquals("If", conditional.getOpType());
        assertEquals(List.of("if_then"), conditional.getInputList());
        assertEquals(nativeModel.program().outputNames(), conditional.getOutputList());
        var thenBranch = branch(conditional, "then_branch");
        var elseBranch = branch(conditional, "else_branch");
        assertNotEquals("if_then", thenBranch.getName());
        for (var branch : List.of(thenBranch, elseBranch)) {
            assertEquals(0, branch.getInputCount());
            assertEquals(3, branch.getOutputCount());
            assertEquals("region_output", publication(branch, 0));
            assertNotEquals("region_output", branch.getOutput(0).getName());
            assertEquals("rows", branch.getOutput(1).getType().getTensorType().getShape().getDim(0).getDimParam());
        }
        assertEquals("region_output", publication(thenBranch, 1));
        assertZero(thenBranch, publication(thenBranch, 2), OnnxTensor.INT32);
        var expand = producer(elseBranch, publication(elseBranch, 1));
        assertEquals("Expand", expand.getOpType());
        assertZero(elseBranch, expand.getInput(0), OnnxTensor.FLOAT32);
        var shape = producer(elseBranch, expand.getInput(1));
        assertEquals("Shape", shape.getOpType());
        assertEquals("region_output", shape.getInput(0));
        assertEquals("count", publication(elseBranch, 2));

        var file = directory.resolve("native-if.onnx");
        Onnx.write(file, nativeModel);
        var restored = Onnx.read(file).program();
        assertEquals(nativeModel.program().portNames(), restored.portNames());
        var imported = assertInstanceOf(GraphOperation.If.class,
                restored.inference().graph().graph().nodes().getFirst().operation());
        assertEquals(3, imported.whenTrue().results().size());
        assertEquals(3, imported.whenFalse().results().size());
    }

    @Test void includesOpsetRequirementsFromNestedElseBranches() {
        var vector = new TensorDescriptor(DataType.BOOL, Shape.of(2));
        var forward = new GraphRegion(graph(List.of(BOOL, vector), List.of(), 2, 0), ids(0), List.of());
        var reduce = node(new GraphOperation.Primitive(new ReductionOperation.Any(List.of(0), false)), ids(1), ids(2));
        var alternate = new GraphRegion(graph(List.of(BOOL, vector, BOOL), List.of(reduce), 2, 2), ids(2), List.of());
        var inner = node(new GraphOperation.If(forward, alternate), ids(0, 0, 1), ids(2));
        var nested = new GraphRegion(graph(List.of(BOOL, vector, BOOL), List.of(inner), 2, 2), ids(2), List.of());
        var outer = graph(List.of(BOOL, BOOL, vector, BOOL),
                List.of(node(new GraphOperation.If(forward, nested), ids(0, 1, 2), ids(3))), 3, 3);
        var model = OnnxExport.prepare(artifact(outer, List.of("outer", "inner", "mask"), List.of("selected")),
                Onnx.ExportOptions.DEFAULT).embedded();
        assertEquals(20, model.getOpsetImport(0).getVersion());
        var outerElse = branch(model.getGraph().getNode(0), "else_branch");
        var innerIf = outerElse.getNode(0);
        assertEquals("If", innerIf.getOpType());
        assertEquals(List.of("inner"), innerIf.getInputList());
        var innerElse = branch(innerIf, "else_branch");
        assertNotEquals(outerElse.getName(), innerElse.getName());
        assertEquals(0, innerElse.getInputCount());
        var reduction = producer(innerElse, publication(innerElse, 0));
        assertEquals("ReduceMax", reduction.getOpType());
        assertEquals("mask", reduction.getInput(0));
    }

    @Test void rejectsLiveInactiveShapesNotDerivableFromCaptures() {
        var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));
        var requested = new TensorDescriptor(DataType.INT64, Shape.of(1));
        var unknown = new TensorDescriptor(DataType.FLOAT32, Shape.ofDimensions(new DynamicDimension("runtime")));
        var reshape = node(new GraphOperation.Primitive(new Operation.ReshapeFromShape(unknown.shape(), false)),
                ids(0, 1), ids(2));
        var thenRegion = new GraphRegion(graph(List.of(input, requested, unknown), List.of(reshape), 2, 0, 2), ids(0), ids(2));
        var elseRegion = new GraphRegion(graph(List.of(input, requested), List.of(), 2, 0), ids(0), List.of());
        var node = node(new GraphOperation.If(thenRegion, elseRegion), ids(0, 1, 2), ids(3, 4));
        var values = List.of(BOOL, input, requested, input, unknown);
        var inputs = List.of("condition", "input", "requested_shape");
        var unused = artifact(graph(values, List.of(node), 3, 3), inputs, List.of("value"));
        assertEquals(1, OnnxExport.prepare(unused, Onnx.ExportOptions.DEFAULT).embedded().getGraph().getNode(0).getOutputCount());
        var used = artifact(graph(values, List.of(node), 3, 3, 4), inputs, List.of("value", "saved"));
        var failure = assertThrows(IllegalArgumentException.class, () -> OnnxExport.prepare(used, Onnx.ExportOptions.DEFAULT));
        assertTrue(failure.getMessage().contains("Cannot represent inactive If residual at output 1 in the else branch"),
                failure::getMessage);
    }

    private static GraphProto branch(NodeProto conditional, String name) {
        return conditional.getAttributeList().stream().filter(attr -> attr.getName().equals(name)).findFirst().orElseThrow().getG();
    }

    private static NodeProto producer(GraphProto branch, String name) {
        return branch.getNodeList().stream().filter(node -> node.getOutputList().contains(name)).findFirst().orElseThrow();
    }

    private static String publication(GraphProto branch, int index) {
        var publish = producer(branch, branch.getOutput(index).getName());
        assertEquals("Identity", publish.getOpType());
        return publish.getInput(0);
    }

    private static void assertZero(GraphProto branch, String name, OnnxTensor type) {
        TensorProto initializer = branch.getInitializerList().stream().filter(tensor -> tensor.getName().equals(name))
                .findFirst().orElseThrow();
        assertEquals(type.number, initializer.getDataType());
        assertEquals(0, initializer.getDimsCount());
        assertArrayEquals(new byte[4], initializer.getRawData().toByteArray());
    }

    private static Graph graph(List<TensorDescriptor> descriptors, List<GraphNode> nodes, int inputs, int... outputs) {
        var values = IntStream.range(0, descriptors.size()).mapToObj(i -> new GraphValue(new ValueId(i), descriptors.get(i))).toList();
        return new Graph(values, nodes, IntStream.range(0, inputs).mapToObj(ValueId::new).toList(), ids(outputs));
    }

    private static GraphNode node(GraphOperation operation, List<ValueId> inputs, List<ValueId> outputs) {
        return new GraphNode(new NodeId(0), operation, inputs, outputs);
    }

    private static List<ValueId> ids(int... values) {
        return Arrays.stream(values).mapToObj(ValueId::new).toList();
    }

    private static ModelArtifact artifact(Graph graph, List<String> inputNames, List<String> outputNames) {
        var captured = new CapturedGraph(graph, graph.outputs(), List.of());
        var schema = new StateSchema(List.of());
        var stateful = new StatefulGraph(captured, schema, List.of(), outputNames.size());
        var program = new ModelProgram(stateful, Optional.empty(), Map.of()).withPortNames(inputNames, outputNames);
        return new ModelArtifact(program, StateSnapshot.of(schema, Map.of()));
    }
}
