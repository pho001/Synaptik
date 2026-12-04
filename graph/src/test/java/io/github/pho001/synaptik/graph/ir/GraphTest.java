package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class GraphTest {
    private static final TensorDescriptor FLOAT = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());

    @Test void rejectsHolesUndefinedValuesAndNonTopologicalDefinitions() {
        assertThrows(IllegalArgumentException.class, () -> new NodeId(-1));
        assertThrows(IllegalArgumentException.class, () -> new ValueId(-1));
        assertThrows(IllegalArgumentException.class, () -> new Graph(
                List.of(value(1)), List.of(), List.of(id(1)), List.of(id(1))));
        assertThrows(IllegalArgumentException.class, () -> new Graph(
                values(2), List.of(), List.of(id(0)), List.of(id(0))));
        assertThrows(IllegalArgumentException.class, () -> new Graph(values(3), List.of(
                node(0, List.of(id(1)), List.of(id(2))),
                node(1, List.of(id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(2))));
        assertThrows(IllegalArgumentException.class, () -> new Graph(values(2), List.of(
                node(1, List.of(id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(1))));
        assertThrows(IllegalArgumentException.class, () -> new Graph(values(2), List.of(
                node(0, List.of(id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(2))));
    }

    @Test void rejectsDuplicateDefinitionsAndPhysicalBoundaryAliases() {
        assertThrows(IllegalArgumentException.class, () -> new Graph(values(2), List.of(
                node(0, List.of(id(0)), List.of(id(1))),
                node(1, List.of(id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(1))));
        assertThrows(IllegalArgumentException.class, () -> new Graph(values(1), List.of(
                node(0, List.of(), List.of(id(0)))), List.of(id(0)), List.of(id(0))));
        assertThrows(IllegalArgumentException.class, () -> new Graph(values(1), List.of(),
                List.of(id(0), id(0)), List.of(id(0))));
        assertThrows(IllegalArgumentException.class, () -> new Graph(values(1), List.of(),
                List.of(id(0)), List.of(id(0), id(0))));
        assertThrows(IllegalArgumentException.class, () -> node(0, List.of(id(0)), List.of(id(1), id(1))));
        assertThrows(IllegalArgumentException.class, () -> node(0, List.of(id(0)), List.of()));
        assertThrows(IllegalArgumentException.class, () -> new Graph(values(1), List.of(), List.of(id(0)), List.of()));
    }

    @Test void snapshotsRepeatedReadsUnusedInputsAndUnpublishedCanonicalSiblings() {
        TensorDescriptor state = new TensorDescriptor(DataType.INT64, Shape.of(2));
        TensorDescriptor mask = new TensorDescriptor(DataType.BOOL, Shape.scalar());
        var descriptors = new ArrayList<>(List.of(FLOAT, state, FLOAT, FLOAT, mask, state, FLOAT));
        var graphValues = new ArrayList<GraphValue>();
        for (int i = 0; i < descriptors.size(); i++) graphValues.add(new GraphValue(id(i), descriptors.get(i)));
        var reads = new ArrayList<>(List.of(id(3), id(3)));
        var writes = new ArrayList<>(List.of(id(6)));
        GraphNode repeatedRead = new GraphNode(new NodeId(1), new GraphOperation.Primitive(new Operation.Add()), reads, writes);
        var graphNodes = new ArrayList<>(List.of(
                new GraphNode(new NodeId(0), new GraphOperation.Primitive(new StructuredOperation.Dropout(.25)),
                        List.of(id(0), id(1)), List.of(id(3), id(4), id(5))), repeatedRead));
        var inputs = new ArrayList<>(List.of(id(0), id(1), id(2)));
        var outputs = new ArrayList<>(List.of(id(6)));
        Graph graph = new Graph(graphValues, graphNodes, inputs, outputs);
        reads.clear(); writes.clear(); graphValues.clear(); graphNodes.clear(); inputs.clear(); outputs.clear();
        assertEquals(3, graph.inputs().size());
        assertEquals(List.of(id(3), id(3)), graph.node(new NodeId(1)).inputs());
        assertEquals(mask, graph.value(graph.node(new NodeId(0)).outputs().get(1)).descriptor());
        assertEquals(state, graph.value(graph.node(new NodeId(0)).outputs().get(2)).descriptor());
        assertThrows(UnsupportedOperationException.class, () -> graph.values().clear());
        assertThrows(UnsupportedOperationException.class, () -> graph.nodes().clear());
        assertThrows(UnsupportedOperationException.class, () -> graph.inputs().clear());
        assertThrows(UnsupportedOperationException.class, () -> graph.outputs().clear());
        assertThrows(UnsupportedOperationException.class, () -> repeatedRead.inputs().clear());
        assertThrows(UnsupportedOperationException.class, () -> repeatedRead.outputs().clear());
    }

    @Test void keepsExactTypedConstantsAndDoesNotReplayPrimitiveInference() {
        List<ScalarValue> constants = List.of(
                ScalarValue.float64(Double.longBitsToDouble(0x7ff8000000000123L)),
                ScalarValue.float64(-0.0), ScalarValue.float32(Float.intBitsToFloat(0x7fc00123)),
                ScalarValue.bfloat16Bits((short) 0xff81), ScalarValue.float16Bits((short) 0xfc01),
                ScalarValue.float8E4m3Bits((byte) 0xff), ScalarValue.float8E5m2Bits((byte) 0xfd),
                ScalarValue.int64(Long.MIN_VALUE + 1), ScalarValue.int32(Integer.MIN_VALUE), ScalarValue.bool(true));
        for (ScalarValue constant : constants) {
            Operation.Full operation = new Operation.Full(Shape.scalar(), constant);
            GraphValue output = new GraphValue(id(0), new TensorDescriptor(constant.dataType(), Shape.scalar()));
            Graph graph = new Graph(List.of(output), List.of(new GraphNode(new NodeId(0),
                    new GraphOperation.Primitive(operation), List.of(), List.of(id(0)))), List.of(), List.of(id(0)));
            Operation.Full captured = (Operation.Full) ((GraphOperation.Primitive) graph.node(new NodeId(0)).operation()).operation();
            assertSame(operation, captured);
            assertSame(constant, captured.value());
        }
        // Axis 17 is intentionally not a valid scalar reduction. IR validates closure, not algebra.
        Operation.Sum opaque = new Operation.Sum(List.of(17), false);
        Graph graph = new Graph(values(2), List.of(new GraphNode(new NodeId(0),
                new GraphOperation.Primitive(opaque), List.of(id(0)), List.of(id(1)))), List.of(id(0)), List.of(id(1)));
        assertSame(opaque, ((GraphOperation.Primitive) graph.node(new NodeId(0)).operation()).operation());
    }

    private static ValueId id(int value) { return new ValueId(value); }
    private static GraphValue value(int id) { return new GraphValue(id(id), FLOAT); }
    private static List<GraphValue> values(int count) {
        var values = new ArrayList<GraphValue>();
        for (int i = 0; i < count; i++) values.add(value(i));
        return values;
    }
    private static GraphNode node(int id, List<ValueId> inputs, List<ValueId> outputs) {
        return new GraphNode(new NodeId(id), new GraphOperation.Primitive(new Operation.Neg()), inputs, outputs);
    }
}
