package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.*;

class GraphScanRowsTest {
    private static final StaticDimension BATCH = new StaticDimension(2);
    private static final TensorDescriptor FLOAT = new TensorDescriptor(DataType.FLOAT32, Shape.scalar());
    private static final TensorDescriptor ROWS = new TensorDescriptor(DataType.FLOAT32, Shape.of(2));

    @Test void projectionRetainsSemanticRowsAndContributorsButNotUnselectedSavedValues() {
        var contribution = node(0, new Operation.Neg(), 3, 1);
        var reduction = node(1, new Operation.Sum(List.of(0), false), 4, 3);
        var update = node(2, new Operation.Add(), 5, 0, 4);
        var unused = node(3, new Operation.Neg(), 6, 2);
        var graph = new Graph(values(FLOAT, ROWS, FLOAT, ROWS, FLOAT, FLOAT, FLOAT),
                List.of(contribution, reduction, update, unused), ids(0, 1, 2), ids(5, 1, 6, 3, 4));
        var body = new GraphRegion(graph, ids(5, 1), ids(6, 3, 4, 1));
        var scan = scan(body, 1, 1, 1, 0, Optional.empty());
        var proof = GraphScanRows.independent(scan, BATCH, i -> false);

        assertEquals(List.of(new GraphScanRows.RowOutput(1, new ValueId(1))), proof.outputs());
        assertEquals(List.of(new GraphScanRows.RowAccumulator(0, update, reduction)), proof.accumulators());
        assertTrue(proof.dependencies().uses(new ValueId(1)));
        assertTrue(proof.dependencies().uses(new ValueId(3)));
        assertFalse(proof.dependencies().uses(new ValueId(0)));
        assertFalse(proof.dependencies().uses(new ValueId(2)));
        assertTrue(proof.dependencies().includes(contribution.id()));
        assertFalse(proof.dependencies().includes(reduction.id()));
        assertFalse(proof.dependencies().includes(update.id()));
        assertFalse(proof.dependencies().includes(unused.id()));
        assertNull(proof.value(new ValueId(6)));
        assertEquals(OptionalInt.of(0), proof.value(new ValueId(3)).rowAxis());

        var selected = GraphScanRows.independent(scan, BATCH, i -> i == 1 || i == 3);
        assertEquals(List.of(new GraphScanRows.RowOutput(1, new ValueId(1)),
                new GraphScanRows.RowOutput(3, new ValueId(3)), new GraphScanRows.RowOutput(5, new ValueId(1))), selected.outputs());
        assertThrows(IllegalArgumentException.class, () -> GraphScanRows.independent(scan, BATCH, i -> i == 0));
        assertThrows(IllegalArgumentException.class, () -> GraphScanRows.independent(scan, BATCH, i -> i == 2));
    }

    @Test void unusedCheckedProducerCannotBeSilentlyOmitted() {
        var indices = new TensorDescriptor(DataType.INT64, Shape.of(2));
        var table = new TensorDescriptor(DataType.FLOAT32, Shape.of(3));
        var gather = node(0, new IndexOperation.Gather(0), 2, 1, 0);
        var graph = new Graph(values(indices, table, ROWS), List.of(gather), ids(0, 1), ids(0, 2));
        var scan = scan(new GraphRegion(graph, ids(0), ids(2)), 0, 1, 1, 0, Optional.empty());

        assertThrows(IllegalArgumentException.class, () -> GraphScanRows.independent(scan, BATCH, i -> false));
        var proof = GraphScanRows.independent(scan, BATCH, i -> true);
        assertTrue(proof.dependencies().includes(gather.id()));
        assertTrue(proof.dependencies().uses(new ValueId(1)));
    }

    @Test void sharedExpressionCannotEscapeItsPresenceScope() {
        var neg = node(0, new Operation.Neg(), 3, 2);
        var add = node(1, new Operation.Add(), 4, 1, 3);
        var graph = new Graph(values(ROWS, ROWS, FLOAT, FLOAT, ROWS), List.of(neg, add), ids(0, 1, 2), ids(4));
        var body = new GraphRegion(graph, ids(4), List.of());
        var guarded = new GraphScanActivity(1, List.of(true), List.of(List.of(0)), false,
                Map.of(neg.id(), List.of(0), add.id(), List.of(0)), Map.of(), Map.of());
        var escaped = new GraphScanActivity(1, List.of(true), List.of(List.of(0)), false,
                Map.of(neg.id(), List.of(0)), Map.of(), Map.of());

        var proof = GraphScanRows.independent(scan(body, 1, 1, 0, 1, Optional.of(guarded)), BATCH, i -> false);
        assertTrue(proof.dependencies().uses(new ValueId(2)));
        assertThrows(IllegalArgumentException.class,
                () -> GraphScanRows.independent(scan(body, 1, 1, 0, 1, Optional.of(escaped)), BATCH, i -> false));
    }

    @Test void nativeAdditiveCarryDoesNotRequireAProjectionCompatibleSum() {
        var update = node(0, new Operation.Add(), 3, 0, 2);
        var graph = new Graph(values(FLOAT, ROWS, FLOAT, FLOAT), List.of(update), ids(0, 1, 2), ids(3, 1));
        var scan = scan(new GraphRegion(graph, ids(3, 1), List.of()), 1, 1, 1, 0, Optional.empty());
        assertEquals(List.of(update), GraphScanRows.sharedCarryUpdates(scan));
        assertThrows(IllegalArgumentException.class, () -> GraphScanRows.independent(scan, BATCH, i -> false));
    }

    private static GraphOperation.Scan scan(GraphRegion body, int carries, int invariants, int emissions, int rowCarries,
                                            Optional<GraphScanActivity> activity) {
        return new GraphOperation.Scan(body, carries, 1, invariants, emissions, false, true, rowCarries,
                List.of(OptionalInt.of(0)), activity);
    }

    private static GraphNode node(int index, Operation operation, int output, int... inputs) {
        return new GraphNode(new NodeId(index), new GraphOperation.Primitive(operation), ids(inputs), ids(output));
    }

    private static List<ValueId> ids(int... positions) {
        var result = new ArrayList<ValueId>(positions.length);
        for (int i : positions) result.add(new ValueId(i));
        return result;
    }

    private static List<GraphValue> values(TensorDescriptor... descriptors) {
        var result = new ArrayList<GraphValue>(descriptors.length);
        for (int i = 0; i < descriptors.length; i++) result.add(new GraphValue(new ValueId(i), descriptors[i]));
        return result;
    }
}
