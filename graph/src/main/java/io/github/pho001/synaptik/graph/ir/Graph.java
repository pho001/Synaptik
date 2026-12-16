package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.List;
import java.util.Objects;

/**
 * A structurally closed immutable graph with dense graph-local IDs and topologically
 * ordered nodes. Values contain descriptors, never tensor storage. Nested regions
 * have independent IDs; numerical execution and primitive inference are not performed here.
 * An input-only identity graph can be built with one GraphValue, no nodes, and the
 * same ValueId in its input and output lists.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
 *
 * @param values definitions whose IDs equal their list positions
 * @param nodes computations whose IDs equal their list positions, in dependency order
 * @param inputs distinct ordered external value definitions
 * @param outputs nonempty distinct ordered physical publications
 */
public record Graph(List<GraphValue> values, List<GraphNode> nodes,
                    List<ValueId> inputs, List<ValueId> outputs) {
    /**
     * Copies lists and validates definitions, topology and structured-operation boundaries.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param values dense complete local value table
     * @param nodes dense topologically ordered computation table
     * @param inputs distinct external definitions
     * @param outputs nonempty distinct publication boundary
     * @throws IllegalArgumentException if IDs, closure, topology or control boundaries are invalid
     * @throws NullPointerException if a required list or element is null
     */
    public Graph {
        values = List.copyOf(values);
        nodes = List.copyOf(nodes);
        inputs = List.copyOf(inputs);
        outputs = List.copyOf(outputs);
        if (outputs.isEmpty()) throw new IllegalArgumentException("graph requires outputs");
        for (int i = 0; i < values.size(); i++)
            if (values.get(i).id().value() != i)
                throw new IllegalArgumentException("value IDs must match dense list positions");
        for (int i = 0; i < nodes.size(); i++)
            if (nodes.get(i).id().value() != i)
                throw new IllegalArgumentException("node IDs must match dense list positions");
        boolean[] available = new boolean[values.size()];
        for (ValueId id : inputs) {
            requireValue(id, values.size());
            if (available[id.value()]) throw new IllegalArgumentException("duplicate graph input");
            available[id.value()] = true;
        }
        for (GraphNode node : nodes) {
            for (ValueId id : node.inputs()) {
                requireValue(id, values.size());
                if (!available[id.value()])
                    throw new IllegalArgumentException("node input is not topologically available");
            }
            for (ValueId id : node.outputs()) {
                requireValue(id, values.size());
                if (available[id.value()])
                    throw new IllegalArgumentException("value has multiple definitions or is also a graph input");
                available[id.value()] = true;
            }
            validateInterface(values, node);
        }
        for (boolean defined : available)
            if (!defined) throw new IllegalArgumentException("value is neither a graph input nor a node output");
        // Reuse the closure bitmap to enforce uniqueness at the physical output boundary.
        for (ValueId id : outputs) {
            requireValue(id, values.size());
            if (!available[id.value()]) throw new IllegalArgumentException("duplicate graph output");
            available[id.value()] = false;
        }
    }

    /**
     * Looks up a value by local list position in constant time.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param id value index belonging to this graph
     * @return descriptor-bearing logical value at that position
     * @throws IndexOutOfBoundsException if the index exceeds this graph's value table
     * @throws NullPointerException if id is null
     */
    public GraphValue value(ValueId id) {
        return values.get(Objects.requireNonNull(id, "id").value());
    }

    /**
     * Looks up a computation by local list position in constant time.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param id node index belonging to this graph
     * @return computation at that position
     * @throws IndexOutOfBoundsException if the index exceeds this graph's node table
     * @throws NullPointerException if id is null
     */
    public GraphNode node(NodeId id) {
        return nodes.get(Objects.requireNonNull(id, "id").value());
    }

    private static void requireValue(ValueId id, int size) {
        if (id.value() >= size) throw new IllegalArgumentException("value reference is outside this graph");
    }

    private static void validateInterface(List<GraphValue> values, GraphNode node) {
        switch (node.operation()) {
            case GraphOperation.Primitive ignored -> { }
            case GraphOperation.Alias ignored -> {
                if (!descriptor(values, node.inputs().getFirst()).equals(descriptor(values, node.outputs().getFirst())))
                    throw new IllegalArgumentException("Alias input and output descriptors must match");
            }
            case GraphOperation.If operation -> {
                requireScalar(descriptor(values, node.inputs().getFirst()), DataType.BOOL, "if predicate");
                match(values, node.inputs(), 1, operation.whenTrue(), operation.whenTrue().graph().inputs(), 0,
                        operation.whenTrue().graph().inputs().size());
                int resultCount = operation.whenTrue().results().size();
                match(values, node.outputs(), 0, operation.whenTrue(), operation.whenTrue().results(), 0, resultCount);
                match(values, node.outputs(), resultCount, operation.whenTrue(), operation.whenTrue().residuals(), 0,
                        operation.whenTrue().residuals().size());
                match(values, node.outputs(), resultCount + operation.whenTrue().residuals().size(),
                        operation.whenFalse(), operation.whenFalse().residuals(), 0,
                        operation.whenFalse().residuals().size());
            }
            case GraphOperation.While operation -> {
                match(values, node.inputs(), 0, operation.body(), operation.body().graph().inputs(), 0,
                        node.inputs().size());
                match(values, node.outputs(), 0, operation.body(), operation.body().results(), 0,
                        operation.carryCount());
            }
            case GraphOperation.RuntimeIf conditional -> validateRuntimeIf(values, node, conditional);
            case GraphOperation.RuntimeLoop loop -> validateRuntimeLoop(values, node, loop);
            case GraphOperation.Scan operation -> {
                match(values, node.inputs(), 0, operation.body(), operation.body().graph().inputs(), 0,
                        operation.carryCount());
                match(values, node.inputs(), operation.carryCount() + operation.sequenceCount(),
                        operation.body(), operation.body().graph().inputs(),
                        operation.carryCount() + operation.sequenceCount(), operation.invariantCount());
                match(values, node.outputs(), 0, operation.body(), operation.body().results(), 0,
                        operation.carryCount());
                // Sequence inputs and emission/residual outputs add a time dimension. Their
                // descriptors are frontend inference's responsibility, not a second shape system.
            }
        }
    }

    private static void validateRuntimeIf(List<GraphValue> values, GraphNode node, GraphOperation.RuntimeIf operation) {
        requireScalar(descriptor(values, node.inputs().getFirst()), DataType.BOOL, "runtime if predicate");
        GraphRegion whenTrue = operation.whenTrue(), whenFalse = operation.whenFalse();
        match(values, node.inputs(), 1, whenTrue, whenTrue.graph().inputs(), 0, node.inputs().size() - 1);
        for (int i = 0; i < node.outputs().size(); i++) {
            TensorDescriptor left = whenTrue.graph().value(whenTrue.results().get(i)).descriptor();
            Shape right = whenFalse.graph().value(whenFalse.results().get(i)).descriptor().shape();
            TensorDescriptor output = descriptor(values, node.outputs().get(i));
            if (!left.shape().isRanked() || !right.isRanked() || left.shape().rank() != right.rank()) {
                requireUnranked(output, left, "runtime if output");
                continue;
            }
            requireTypeRank(output, left, 0, "runtime if output");
            for (int axis = 0; axis < left.shape().rank(); axis++) {
                Dimension extent = left.shape().dimension(axis);
                requireExtent(output.shape().dimension(axis), extent.equals(right.dimension(axis)) ? extent : null,
                        "runtime if output");
            }
        }
    }

    private static void validateRuntimeLoop(List<GraphValue> values, GraphNode node, GraphOperation.RuntimeLoop operation) {
        GraphRegion body = operation.body();
        Graph graph = body.graph();
        int capturesStart = 2 + operation.carryCount();
        requireScalar(descriptor(values, node.inputs().getFirst()), DataType.INT64, "runtime loop limit");
        requireScalar(descriptor(values, node.inputs().get(1)), DataType.BOOL, "runtime loop initial condition");
        match(values, node.inputs(), capturesStart, body, graph.inputs(), capturesStart, node.inputs().size() - capturesStart);
        for (int i = 0; i < operation.carryCount(); i++) {
            TensorDescriptor initial = descriptor(values, node.inputs().get(i + 2));
            TensorDescriptor formal = graph.value(graph.inputs().get(i + 2)).descriptor();
            TensorDescriptor next = graph.value(body.results().get(i + 1)).descriptor();
            TensorDescriptor output = descriptor(values, node.outputs().get(i));
            if (!formal.shape().isRanked()) {
                requireType(initial, formal, "runtime loop initial carry");
                requireUnranked(output, formal, "runtime loop final carry");
                continue;
            }
            requireTypeRank(initial, formal, 0, "runtime loop initial carry");
            requireTypeRank(output, formal, 0, "runtime loop final carry");
            for (int axis = 0; axis < formal.shape().rank(); axis++) {
                Dimension extent = formal.shape().dimension(axis);
                boolean stable = extent.equals(initial.shape().dimension(axis)) && extent.equals(next.shape().dimension(axis));
                requireExtent(output.shape().dimension(axis), stable ? extent : null, "runtime loop final carry");
            }
        }
        int ordinary = body.results().size() - 1;
        for (int i = operation.carryCount(); i < ordinary; i++) {
            TensorDescriptor emission = graph.value(body.results().get(i + 1)).descriptor();
            TensorDescriptor history = descriptor(values, node.outputs().get(i));
            if (!emission.shape().isRanked()) {
                requireUnranked(history, emission, "runtime loop history");
                continue;
            }
            requireTypeRank(history, emission, 1, "runtime loop history");
            requireExtent(history.shape().dimension(0), null, "runtime loop time");
            for (int axis = 0; axis < emission.shape().rank(); axis++) {
                Dimension extent = emission.shape().dimension(axis);
                requireExtent(history.shape().dimension(axis + 1), extent.isDynamic() ? null : extent, "runtime loop history");
            }
        }
        int i = ordinary;
        for (var id : body.residuals()) {
            var saved = graph.value(id).descriptor();
            if (saved.hasLogicalFormat()) throw new IllegalArgumentException("Packed runtime tape requires ordinary tensor storage");
            for (int field = 0; field < RuntimeRandomResiduals.PACKED_WIDTH; field++) {
                var d = descriptor(values, node.outputs().get(i++));
                if (d.dataType() != (field == 0 ? saved.dataType() : DataType.INT64) || d.hasLogicalFormat()
                        || !d.shape().isRanked() || d.shape().rank() != 1)
                    throw new IllegalArgumentException("Packed runtime tape field must be an ordinary vector of the expected dtype");
                requireExtent(d.shape().dimension(0), null, "runtime loop packed tape");
            }
        }
    }

    private static void requireScalar(TensorDescriptor descriptor, DataType type, String role) {
        if (descriptor.dataType() != type || descriptor.hasLogicalFormat() || !descriptor.shape().equals(Shape.scalar()))
            throw new IllegalArgumentException(role + " must be scalar " + type);
    }

    private static void requireTypeRank(TensorDescriptor actual, TensorDescriptor expected, int extraAxes, String role) {
        requireType(actual, expected, role);
        if (!actual.shape().isRanked() || !expected.shape().isRanked()
                || actual.shape().rank() != expected.shape().rank() + extraAxes)
            throw new IllegalArgumentException(role + " rank mismatch");
    }

    private static void requireUnranked(TensorDescriptor actual, TensorDescriptor expected, String role) {
        requireType(actual, expected, role);
        if (actual.shape().isRanked()) throw new IllegalArgumentException(role + " must be unranked");
    }

    private static void requireType(TensorDescriptor actual, TensorDescriptor expected, String role) {
        if (!actual.hasSameElementType(expected))
            throw new IllegalArgumentException(role + " dtype mismatch");
    }

    private static void requireExtent(Dimension actual, Dimension stable, String role) {
        if (stable != null ? !actual.equals(stable)
                : !(actual instanceof ExpressionDimension dimension && dimension.expression() instanceof DimensionExpression.Unknown))
            throw new IllegalArgumentException(role + " extent does not match its control-flow boundary");
    }

    private static void match(List<GraphValue> outerValues, List<ValueId> actuals, int actualOffset,
                              GraphRegion region, List<ValueId> formals, int formalOffset, int count) {
        for (int i = 0; i < count; i++)
            if (!descriptor(outerValues, actuals.get(actualOffset + i))
                    .equals(region.graph().value(formals.get(formalOffset + i)).descriptor()))
                throw new IllegalArgumentException("control boundary descriptors must match exactly");
    }

    private static TensorDescriptor descriptor(List<GraphValue> values, ValueId id) {
        return values.get(id.value()).descriptor();
    }
}
