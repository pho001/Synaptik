package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.operation.StructuredInference;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collections;
import java.util.List;
import java.util.Objects;

/** Edits a closed graph without deleting disconnected definitions or evaluating tensors. */
public final class GraphEdit {
    private GraphEdit() {}

    /**
     * Replaces one operation and its ordered operands, retaining its original result IDs.
     * Only affected descriptors are inferred again. If a new dependency changes node order,
     * the returned mapping resolves old node IDs. Value IDs and input/publication positions never change.
     * Shape changes can flow through primitives, aliases, and compatible {@link GraphOperation.If},
     * {@link GraphOperation.While} and plain {@link GraphOperation.Scan} boundaries.
     * @param graph original closed graph
     * @param node edited node in the original graph
     * @param operation replacement with the same result arity
     * @param inputs ordered operand IDs in the original graph
     * @return edited graph and index mapping
     * @throws IllegalArgumentException if the edit is cyclic, ill-typed or needs unsupported shape inference
     */
    public static Result replace(Graph graph, NodeId node, GraphOperation operation, List<ValueId> inputs) {
        var old = graph.node(node);
        var edited = new GraphNode(node, operation, inputs, old.outputs());
        int[] order = edited.inputs().equals(old.inputs()) ? null : dependencyOrder(graph, edited);
        var ids = new NodeId[graph.nodes().size()];
        var next = rebuild(graph, edited, order, null, ids);
        return new Result(next, List.of(ids));
    }

    /**
     * Retypes the external inputs and affected computations without changing value or node IDs.
     * @param graph original closed graph
     * @param inputs updated descriptors in graph input order
     * @return graph with re-inferred dependent descriptors
     * @throws IllegalArgumentException if the number of inputs or resulting computation is invalid
     */
    public static Graph retypeInputs(Graph graph, List<TensorDescriptor> inputs) {
        if (inputs.size() != graph.inputs().size()) throw new IllegalArgumentException("Graph input arity changed");
        return inputs.equals(descriptors(graph.values(), graph.inputs())) ? graph : rebuild(graph, null, null, inputs, null);
    }

    /**
     * Rebuilt graph with all original values still at their original IDs.
     * @param graph graph following the edit
     * @param nodeIds new node IDs indexed by their old dense positions
     */
    public record Result(Graph graph, List<NodeId> nodeIds) {
        /** Snapshots the mapping. */
        public Result {
            Objects.requireNonNull(graph, "graph");
            nodeIds = List.copyOf(nodeIds);
        }

        /**
         * @param old original node ID
         * @return mapped node ID in the rebuilt graph
         */
        public NodeId node(NodeId old) { return nodeIds.get(old.value()); }

        /**
         * @param old original value ID
         * @return retained value ID in the rebuilt graph
         */
        public ValueId value(ValueId old) { return graph.value(old).id(); }
    }

    private static int[] dependencyOrder(Graph graph, GraphNode edited) {
        var producers = new int[graph.values().size()];
        Arrays.fill(producers, -1);
        for (var node : graph.nodes())
            for (var id : node.outputs()) producers[id.value()] = node.id().value();
        boolean reorder = false;
        for (var id : edited.inputs()) {
            if (id.value() >= producers.length) throw new IllegalArgumentException("Operand does not exist: " + id);
            reorder |= producers[id.value()] >= edited.id().value();
        }
        if (!reorder) return null;

        int size = graph.nodes().size();
        var consumers = new ArrayList<List<Integer>>(Collections.nCopies(size, null));
        var indegree = new int[size];
        var ready = new ArrayDeque<Integer>();
        for (var original : graph.nodes()) {
            int index = original.id().value();
            var node = index == edited.id().value() ? edited : original;
            for (var operand : node.inputs()) {
                int producer = producers[operand.value()];
                if (producer < 0) continue;
                indegree[index]++;
                var outgoing = consumers.get(producer);
                if (outgoing == null) {
                    outgoing = new ArrayList<>();
                    consumers.set(producer, outgoing);
                }
                outgoing.add(index);
            }
            if (indegree[index] == 0) ready.addLast(index);
        }
        var order = new int[size];
        int used = 0;
        while (!ready.isEmpty()) {
            int index = ready.removeFirst();
            order[used++] = index;
            var outgoing = consumers.get(index);
            if (outgoing != null)
                for (int consumer : outgoing) if (--indegree[consumer] == 0) ready.addLast(consumer);
        }
        if (used != size) throw new IllegalArgumentException("Connection would create a cycle at " + edited.id());
        return order;
    }

    private static Graph rebuild(Graph graph, GraphNode edited, int[] order, List<TensorDescriptor> formals, NodeId[] ids) {
        var values = new ArrayList<>(graph.values());
        var changed = new BitSet(values.size());
        if (formals != null)
            for (int i = 0; i < formals.size(); i++) assign(values, changed, graph.inputs().get(i), formals.get(i));
        var nodes = new ArrayList<GraphNode>(graph.nodes().size());
        for (int i = 0; i < graph.nodes().size(); i++) {
            int oldIndex = order == null ? i : order[i];
            var original = graph.nodes().get(oldIndex);
            var node = edited != null && edited.id().equals(original.id()) ? edited : original;
            if (!node.equals(original) || changedOperand(node, changed)) node = infer(node, values, changed);
            var id = i == oldIndex ? original.id() : new NodeId(i);
            if (ids != null) ids[oldIndex] = id;
            nodes.add(id.equals(node.id()) ? node : new GraphNode(id, node.operation(), node.inputs(), node.outputs()));
        }
        return new Graph(values, nodes, graph.inputs(), graph.outputs());
    }

    private static boolean changedOperand(GraphNode node, BitSet changed) {
        for (var id : node.inputs()) if (changed.get(id.value())) return true;
        return false;
    }

    private static GraphNode infer(GraphNode node, List<GraphValue> values, BitSet changed) {
        try {
            var inputs = descriptors(values, node.inputs());
            var operation = node.operation();
            List<TensorDescriptor> results;
            switch (operation) {
                case GraphOperation.Primitive primitive -> results = OperationInference.infer(primitive.operation(), inputs);
                case GraphOperation.Alias ignored -> results = inputs;
                case GraphOperation.If branch -> {
                    var data = inputs.subList(1, inputs.size());
                    var yes = retype(branch.whenTrue(), data);
                    var no = retype(branch.whenFalse(), data);
                    if (yes != branch.whenTrue() || no != branch.whenFalse()) operation = new GraphOperation.If(yes, no);
                    results = new ArrayList<>(descriptors(yes.graph().values(), yes.results()));
                    results.addAll(descriptors(yes.graph().values(), yes.residuals()));
                    results.addAll(descriptors(no.graph().values(), no.residuals()));
                }
                case GraphOperation.While loop -> {
                    var condition = retype(loop.condition(), inputs);
                    var body = retype(loop.body(), inputs);
                    if (condition != loop.condition() || body != loop.body())
                        operation = new GraphOperation.While(condition, body, loop.carryCount());
                    results = inputs.subList(0, loop.carryCount());
                }
                case GraphOperation.Scan scan -> {
                    if (scan.lengthAware() || scan.activity().isPresent())
                        throw new IllegalArgumentException("Cannot infer a length-aware or active Scan");
                    int carries = scan.carryCount();
                    var sequence = inputs.get(carries).shape();
                    if (!sequence.isRanked() || sequence.rank() == 0)
                        throw new IllegalArgumentException("Scan sequence requires a known time axis");
                    var time = sequence.dimension(0);
                    var body = retypeScan(scan, inputs, time);
                    if (body != scan.body()) operation = scan.withRegion("body", body);
                    var outputs = new ArrayList<TensorDescriptor>(node.outputs().size());
                    outputs.addAll(inputs.subList(0, carries));
                    for (int i = carries; i < body.results().size(); i++)
                        outputs.add(history(body.graph().value(body.results().get(i)).descriptor(), time));
                    for (var residual : body.residuals())
                        outputs.add(history(body.graph().value(residual).descriptor(), time));
                    results = outputs;
                }
                default -> throw new IllegalArgumentException("Edit cannot infer " + operation.getClass().getSimpleName());
            }
            if (results.size() != node.outputs().size()) throw new IllegalArgumentException("Result arity changed");
            for (int i = 0; i < results.size(); i++) assign(values, changed, node.outputs().get(i), results.get(i));
            return operation == node.operation() ? node : new GraphNode(node.id(), operation, node.inputs(), node.outputs());
        } catch (IllegalArgumentException | IndexOutOfBoundsException | ArithmeticException error) {
            throw new IllegalArgumentException(node.id() + ": " + error.getMessage(), error);
        }
    }

    private static GraphRegion retypeScan(GraphOperation.Scan scan, List<TensorDescriptor> inputs, Dimension time) {
        var formals = new ArrayList<>(inputs);
        int sequenceEnd = scan.carryCount() + scan.sequenceCount();
        for (int i = scan.carryCount(); i < sequenceEnd; i++) {
            var sequence = inputs.get(i);
            var shape = sequence.shape();
            if (!shape.isRanked() || shape.rank() == 0 || !shape.dimension(0).equals(time))
                throw new IllegalArgumentException("Scan sequence time dimensions differ");
            formals.set(i, sequence.withShape(StructuredInference.sliceShape(shape)));
        }
        return retype(scan.body(), formals);
    }

    private static TensorDescriptor history(TensorDescriptor step, Dimension time) {
        var shape = step.shape();
        if (!shape.isRanked()) throw new IllegalArgumentException("Scan history requires ranked elements");
        var dimensions = new Dimension[shape.rank() + 1];
        dimensions[0] = time;
        for (int i = 0; i < shape.rank(); i++) dimensions[i + 1] = shape.dimension(i);
        var stacked = Shape.ofDimensions(dimensions);
        stacked.knownElementCount();
        return step.withShape(stacked);
    }

    private static GraphRegion retype(GraphRegion region, List<TensorDescriptor> inputs) {
        var graph = region.graph();
        if (inputs.equals(descriptors(graph.values(), graph.inputs()))) return region;
        return new GraphRegion(rebuild(graph, null, null, inputs, null), region.results(), region.residuals());
    }

    private static void assign(List<GraphValue> values, BitSet changed, ValueId id, TensorDescriptor descriptor) {
        if (!values.get(id.value()).descriptor().equals(descriptor)) {
            values.set(id.value(), new GraphValue(id, descriptor));
            changed.set(id.value());
        }
    }

    private static List<TensorDescriptor> descriptors(List<GraphValue> values, List<ValueId> ids) {
        return ids.stream().map(id -> values.get(id.value()).descriptor()).toList();
    }
}
