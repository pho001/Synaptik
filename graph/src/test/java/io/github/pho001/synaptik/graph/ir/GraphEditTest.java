package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class GraphEditTest {
    private static final TensorDescriptor DATA = f(2, 4, 8);
    private static final TensorDescriptor OTHER = f(5, 6, 8);
    private static final TensorDescriptor BEFORE = f(2, 3, 8);
    private static final TensorDescriptor IDS = new TensorDescriptor(DataType.INT64, Shape.of(3));
    private static final TensorDescriptor BOOL = new TensorDescriptor(DataType.BOOL, Shape.scalar());

    @Test void axisAndLaterOperandRetypeBothIfBranchesWithoutChangingThePublishedRoles() {
        var graph = graph();
        var movedAxis = GraphEdit.replace(graph, n(0), gather(0), List.of(v(0), v(1)));
        assertEquals(f(3, 4, 8), movedAxis.graph().value(v(5)).descriptor());
        var connected = GraphEdit.replace(movedAxis.graph(), movedAxis.node(n(0)), gather(0), List.of(v(6), v(1)));
        var rewritten = connected.graph();
        var lookup = rewritten.node(connected.node(n(0)));
        var conditional = assertInstanceOf(GraphOperation.If.class, rewritten.node(connected.node(n(1))).operation());
        assertTrue(connected.node(n(2)).value() < lookup.id().value(), "producer must precede its new consumer");
        assertEquals(List.of(v(6), v(1)), lookup.inputs());
        assertEquals(graph.inputs(), rewritten.inputs());
        assertEquals(graph.outputs(), rewritten.outputs());
        assertEquals(f(3, 6, 8), rewritten.value(connected.value(v(5))).descriptor());
        for (var region : List.of(conditional.whenTrue(), conditional.whenFalse())) {
            assertEquals(f(3, 6, 8), region.graph().value(region.graph().inputs().getFirst()).descriptor());
            assertEquals(f(3, 6, 8), region.graph().value(region.results().getFirst()).descriptor());
        }
        assertEquals(BEFORE, graph.value(v(5)).descriptor());
    }

    @Test void refusesACycleAnAbsentOperandAndNonIntegralIndices() {
        var graph = graph();
        var cycle = assertThrows(IllegalArgumentException.class,
                () -> GraphEdit.replace(graph, n(0), gather(1), List.of(v(5), v(1))));
        assertTrue(cycle.getMessage().contains("cycle"), cycle::getMessage);
        assertThrows(IllegalArgumentException.class,
                () -> GraphEdit.replace(graph, n(0), gather(1), List.of(v(17), v(1))));
        var indices = assertThrows(IllegalArgumentException.class,
                () -> GraphEdit.replace(graph, n(0), gather(1), List.of(v(0), v(2))));
        assertTrue(indices.getMessage().contains("indices"), indices::getMessage);
        assertEquals(List.of(v(0), v(1)), graph.node(n(0)).inputs());
    }

    private static Graph graph() {
        var branch = new Graph(List.of(new GraphValue(v(0), BEFORE), new GraphValue(v(1), BEFORE)),
                List.of(new GraphNode(n(0), new GraphOperation.Alias(), List.of(v(0)), List.of(v(1)))), List.of(v(0)), List.of(v(1)));
        var region = new GraphRegion(branch, List.of(v(1)), List.of());
        return new Graph(List.of(new GraphValue(v(0), DATA), new GraphValue(v(1), IDS), new GraphValue(v(2), OTHER),
                new GraphValue(v(3), BOOL), new GraphValue(v(4), BEFORE), new GraphValue(v(5), BEFORE), new GraphValue(v(6), OTHER)),
                List.of(new GraphNode(n(0), gather(1), List.of(v(0), v(1)), List.of(v(4))),
                        new GraphNode(n(1), new GraphOperation.If(region, region), List.of(v(3), v(4)), List.of(v(5))),
                        new GraphNode(n(2), new GraphOperation.Alias(), List.of(v(2)), List.of(v(6)))),
                List.of(v(0), v(1), v(2), v(3)), List.of(v(5), v(6)));
    }

    private static GraphOperation gather(int axis) { return new GraphOperation.Primitive(new IndexOperation.Gather(axis)); }
    private static TensorDescriptor f(long... shape) { return new TensorDescriptor(DataType.FLOAT32, Shape.of(shape)); }
    private static ValueId v(int i) { return new ValueId(i); }
    private static NodeId n(int i) { return new NodeId(i); }
}
