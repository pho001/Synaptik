package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import org.junit.jupiter.api.Test;
import static org.junit.jupiter.api.Assertions.*;

class GraphScanActivityTest {
    @Test void snapshotsEveryPresenceRouteAndOrdersKeysByLocalNode() {
        var initial = new ArrayList<>(List.of(false, true));
        var firstNext = new ArrayList<>(List.of(1));
        var next = new ArrayList<List<Integer>>(List.of(firstNext, new ArrayList<>(List.of(0, 2))));
        var operationScope = new ArrayList<>(List.of(1));
        var operations = new LinkedHashMap<NodeId, List<Integer>>();
        operations.put(new NodeId(1), List.of(2));
        operations.put(new NodeId(0), operationScope);
        var mergeLeft = new ArrayList<>(List.of(0));
        var mergeRight = new ArrayList<>(List.of(2));
        var merges = new LinkedHashMap<NodeId, GraphScanActivity.Merge>();
        merges.put(new NodeId(1), new GraphScanActivity.Merge(mergeLeft, mergeRight));
        merges.put(new NodeId(0), new GraphScanActivity.Merge(List.of(), List.of(1)));
        var accumulatorScope = new ArrayList<>(List.of(0, 1));
        var accumulators = new LinkedHashMap<NodeId, List<Integer>>();
        accumulators.put(new NodeId(1), List.of(2));
        accumulators.put(new NodeId(0), accumulatorScope);
        GraphScanActivity activity = new GraphScanActivity(2, initial, next, true, operations, merges, accumulators);
        initial.clear(); firstNext.clear(); next.clear(); operationScope.clear(); operations.clear();
        mergeLeft.clear(); mergeRight.clear(); merges.clear(); accumulatorScope.clear(); accumulators.clear();
        List<NodeId> expectedOrder = List.of(new NodeId(0), new NodeId(1));
        assertEquals(expectedOrder, List.copyOf(activity.operations().keySet()));
        assertEquals(expectedOrder, List.copyOf(activity.merges().keySet()));
        assertEquals(expectedOrder, List.copyOf(activity.accumulators().keySet()));
        assertArrayEquals(new boolean[]{true, true}, activity.nextPresence(new boolean[]{false, true}));
        assertArrayEquals(new boolean[]{false, true}, activity.nextPresence(new boolean[]{false, false}));
        assertFalse(activity.active(activity.operations().get(new NodeId(0)), new boolean[]{false, false}));
        assertTrue(activity.active(activity.operations().get(new NodeId(1)), new boolean[]{false, false}));
        GraphScanActivity.Merge merge = activity.merges().get(new NodeId(1));
        assertFalse(activity.active(merge.left(), new boolean[]{false, false}));
        assertTrue(activity.active(merge.right(), new boolean[]{false, false}));
        assertTrue(activity.active(activity.accumulators().get(new NodeId(0)), new boolean[]{false, true}));
        assertFalse(activity.initialPresence().getFirst());
        assertThrows(UnsupportedOperationException.class, () -> activity.initialPresence().clear());
        assertThrows(UnsupportedOperationException.class, () -> activity.nextCarryScopes().clear());
        assertThrows(UnsupportedOperationException.class, () -> activity.nextCarryScopes().getFirst().clear());
        assertThrows(UnsupportedOperationException.class, () -> activity.operations().clear());
        assertThrows(UnsupportedOperationException.class, () -> activity.operations().get(new NodeId(0)).clear());
        assertThrows(UnsupportedOperationException.class, () -> activity.merges().clear());
        assertThrows(UnsupportedOperationException.class, () -> merge.left().clear());
        assertThrows(UnsupportedOperationException.class, () -> merge.right().clear());
        assertThrows(UnsupportedOperationException.class, () -> activity.accumulators().clear());
        assertThrows(UnsupportedOperationException.class, () -> activity.accumulators().get(new NodeId(0)).clear());
        assertThrows(IllegalArgumentException.class, () -> activity.nextPresence(new boolean[1]));
    }

    @Test void absentCarryChannelsRemainAbsentWithoutAnEmissionSeed() {
        GraphScanActivity activity = new GraphScanActivity(2, List.of(false, false),
                List.of(List.of(1), List.of(0)), false, Map.of(), Map.of(), Map.of());
        assertArrayEquals(new boolean[]{false, false}, activity.nextPresence(new boolean[]{false, false}));
        assertArrayEquals(new boolean[]{false, true}, activity.nextPresence(new boolean[]{true, false}));
        assertFalse(activity.active(List.of(), new boolean[]{true, true}));
    }

    @Test void rejectsInvalidChannelCardinalityAndEveryKindOfInvalidScope() {
        assertThrows(IllegalArgumentException.class, () -> new GraphScanActivity(-1, List.of(), List.of(),
                false, Map.of(), Map.of(), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> new GraphScanActivity(1, List.of(), List.of(List.of()),
                false, Map.of(), Map.of(), Map.of()));
        assertThrows(IllegalArgumentException.class, () -> new GraphScanActivity(1, List.of(false), List.of(),
                false, Map.of(), Map.of(), Map.of()));
        for (List<Integer> invalid : List.of(List.of(-1), List.of(0, 0), List.of(1, 0), List.of(2))) {
            assertThrows(IllegalArgumentException.class, () -> new GraphScanActivity(1, List.of(false),
                    List.of(invalid), true, Map.of(), Map.of(), Map.of()));
            assertThrows(IllegalArgumentException.class, () -> new GraphScanActivity(1, List.of(false),
                    List.of(List.of()), true, Map.of(new NodeId(0), invalid), Map.of(), Map.of()));
            assertThrows(IllegalArgumentException.class, () -> new GraphScanActivity(1, List.of(false),
                    List.of(List.of()), true, Map.of(),
                    Map.of(new NodeId(0), new GraphScanActivity.Merge(invalid, List.of())), Map.of()));
            assertThrows(IllegalArgumentException.class, () -> new GraphScanActivity(1, List.of(false),
                    List.of(List.of()), true, Map.of(),
                    Map.of(new NodeId(0), new GraphScanActivity.Merge(List.of(), invalid)), Map.of()));
            assertThrows(IllegalArgumentException.class, () -> new GraphScanActivity(1, List.of(false),
                    List.of(List.of()), true, Map.of(), Map.of(), Map.of(new NodeId(0), invalid)));
        }
        // The extra root exists only when the scan has an emission seed.
        assertThrows(IllegalArgumentException.class, () -> new GraphScanActivity(1, List.of(false),
                List.of(List.of(1)), false, Map.of(), Map.of(), Map.of()));
    }

    @Test void owningScanRejectsOutOfScopeKeysInAllThreeMapsAndExcessChannels() {
        GraphRegion body = bodyWithOneNode();
        GraphScanActivity valid = activity(Map.of(new NodeId(0), List.of(0)),
                Map.of(new NodeId(0), new GraphScanActivity.Merge(List.of(), List.of(0))),
                Map.of(new NodeId(0), List.of(0)));
        GraphOperation.Scan scan = scan(body, valid);
        assertTrue(scan.activity().orElseThrow().active(valid.operations().get(new NodeId(0)), new boolean[]{true}));
        List<GraphScanActivity> invalid = List.of(
                activity(Map.of(new NodeId(1), List.of(0)), Map.of(), Map.of()),
                activity(Map.of(), Map.of(new NodeId(1), new GraphScanActivity.Merge(List.of(), List.of(0))), Map.of()),
                activity(Map.of(), Map.of(), Map.of(new NodeId(1), List.of(0))),
                new GraphScanActivity(2, List.of(false, false), List.of(List.of(), List.of()),
                        false, Map.of(), Map.of(), Map.of()));
        for (GraphScanActivity control : invalid)
            assertThrows(IllegalArgumentException.class, () -> scan(body, control));
    }

    private static GraphScanActivity activity(Map<NodeId, List<Integer>> operations,
                                               Map<NodeId, GraphScanActivity.Merge> merges,
                                               Map<NodeId, List<Integer>> accumulators) {
        return new GraphScanActivity(1, List.of(false), List.of(List.of(0)), false, operations, merges, accumulators);
    }

    private static GraphOperation.Scan scan(GraphRegion body, GraphScanActivity activity) {
        return new GraphOperation.Scan(body, 1, 1, 0, 0, false, false, 0, List.of(), Optional.of(activity));
    }

    private static GraphRegion bodyWithOneNode() {
        TensorDescriptor descriptor = new TensorDescriptor(DataType.FLOAT64, Shape.scalar());
        List<GraphValue> values = List.of(new GraphValue(new ValueId(0), descriptor),
                new GraphValue(new ValueId(1), descriptor), new GraphValue(new ValueId(2), descriptor));
        GraphNode constant = new GraphNode(new NodeId(0), new GraphOperation.Primitive(
                new Operation.Full(Shape.scalar(), ScalarValue.float64(0))), List.of(), List.of(new ValueId(2)));
        Graph graph = new Graph(values, List.of(constant), List.of(new ValueId(0), new ValueId(1)), List.of(new ValueId(2)));
        return new GraphRegion(graph, List.of(new ValueId(2)), List.of(new ValueId(2)));
    }
}
