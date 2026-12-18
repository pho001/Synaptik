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
import java.util.Map;
import java.util.Objects;
import java.util.function.Function;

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
        return replace(graph, node, operation, inputs, Map.of(), List.of());
    }

    /**
     * A value synthesized from the descriptor of a reference. The reference is not an operand
     * of the resulting computation.
     * @param reference a value in the same graph as the node being derived
     * @param recipe builds a flat primitive/alias graph with no inputs and exactly one output
     */
    public record DescriptorRecipe(ValueId reference, Function<TensorDescriptor, Graph> recipe) {}

    /**
     * A region occurrence relative to its immediate containing graph.
     * @param node owning node in that graph before editing
     * @param name named region of the owning operation
     */
    public record Region(NodeId node, String name) {}

    /**
     * Replaces a node and re-derives descriptor-sensitive results in dependency order.
     * Reference edges exist only during the edit; they do not occur in the returned graph.
     * @param graph original closed graph
     * @param node edited node in the original graph
     * @param operation replacement with unchanged result arity
     * @param inputs updated ordered data operands
     * @param recipes recipes indexed by lexical path and original result producer
     * @param scope path of the supplied graph in the recipe index
     * @return edited graph with its original value IDs retained
     * @throws IllegalArgumentException if the edit is cyclic or has incompatible descriptors
     */
    public static Result replace(Graph graph, NodeId node, GraphOperation operation, List<ValueId> inputs,
                                 Map<List<Region>, Map<NodeId, DescriptorRecipe>> recipes, List<Region> scope) {
        var old = graph.node(node);
        var edited = new GraphNode(node, operation, inputs, old.outputs());
        var ids = new NodeId[graph.nodes().size()];
        var next = rebuild(graph, edited, null, ids, new Retype(recipes, null), scope);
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
        return retypeInputs(graph, inputs, Map.of(), List.of());
    }

    /**
     * Re-infers a graph with descriptor recipes registered for its lexical scope.
     * @param graph original closed graph
     * @param inputs updated input descriptors
     * @param recipes recipes indexed by lexical path and result producer
     * @param scope path of the supplied graph in the recipe index
     * @return rebuilt graph retaining original value IDs
     */
    public static Graph retypeInputs(Graph graph, List<TensorDescriptor> inputs,
                                    Map<List<Region>, Map<NodeId, DescriptorRecipe>> recipes, List<Region> scope) {
        if (inputs.size() != graph.inputs().size()) throw new IllegalArgumentException("Graph input arity changed");
        return inputs.equals(descriptors(graph.values(), graph.inputs())) ? graph
                : rebuild(graph, null, inputs, null, new Retype(recipes, null), scope);
    }

    /** Preview-only descriptor substitution at an affected primitive. */
    @FunctionalInterface
    public interface PrimitiveInputPlanner {
        /**
         * @param scope original lexical path of the primitive
         * @param node original node ID within that scope
         * @param inputs inferred operand descriptors in node input order
         * @return operands to use for previewing this primitive's results
         */
        List<TensorDescriptor> inputs(List<Region> scope, NodeId node, List<TensorDescriptor> inputs);
    }

    /**
     * Previews a graph input retype so a caller can plan additional input changes while inference
     * propagates, including through region formals. Substitutions affect only primitive inference
     * in this traversal. No graph is returned; the caller must retype with the actual final inputs.
     * @param graph original closed graph
     * @param inputs initial descriptors in graph input order
     * @param recipes recipes indexed by original lexical path and result producer
     * @param planner descriptor substitutions for affected primitives during the preview
     */
    public static void planInputRetype(Graph graph, List<TensorDescriptor> inputs,
                                       Map<List<Region>, Map<NodeId, DescriptorRecipe>> recipes, PrimitiveInputPlanner planner) {
        Objects.requireNonNull(planner, "planner");
        if (inputs.size() != graph.inputs().size()) throw new IllegalArgumentException("Graph input arity changed");
        if (!inputs.equals(descriptors(graph.values(), graph.inputs())))
            rebuild(graph, null, inputs, null, new Retype(recipes, planner), List.of());
    }

    private record Retype(Map<List<Region>, Map<NodeId, DescriptorRecipe>> recipes, PrimitiveInputPlanner planner) {}

    /**
     * Visits original nodes in data and descriptor-dependency order.
     * @param graph original closed graph
     * @param recipes recipes for this lexical graph
     * @return original nodes in dependency order
     */
    public static Iterable<GraphNode> inDependencyOrder(Graph graph, Map<NodeId, DescriptorRecipe> recipes) {
        int[] order = dependencyOrder(graph, null, recipes);
        return order == null ? graph.nodes() : Arrays.stream(order).mapToObj(graph.nodes()::get).toList();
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

    private static int[] dependencyOrder(Graph graph, GraphNode edited, Map<NodeId, DescriptorRecipe> recipes) {
        if (recipes.isEmpty() && (edited == null || edited.inputs().equals(graph.node(edited.id()).inputs()))) return null;
        var producers = new int[graph.values().size()];
        Arrays.fill(producers, -1);
        for (var node : graph.nodes())
            for (var id : node.outputs()) producers[id.value()] = node.id().value();
        boolean reorder = false;
        if (edited != null) for (var id : edited.inputs()) {
            if (id.value() >= producers.length) throw new IllegalArgumentException("Operand does not exist: " + id);
            reorder |= producers[id.value()] >= edited.id().value();
        }
        for (var entry : recipes.entrySet()) {
            var id = entry.getValue().reference();
            if (id.value() >= producers.length) throw new IllegalArgumentException("Descriptor reference does not exist: " + id);
            reorder |= producers[id.value()] >= entry.getKey().value();
        }
        if (!reorder) return null;

        int size = graph.nodes().size();
        var consumers = new ArrayList<List<Integer>>(Collections.nCopies(size, null));
        var indegree = new int[size];
        var ready = new ArrayDeque<Integer>();
        for (var original : graph.nodes()) {
            int index = original.id().value();
            var node = edited != null && index == edited.id().value() ? edited : original;
            var recipe = recipes.get(node.id());
            for (int i = 0, count = node.inputs().size() + (recipe == null ? 0 : 1); i < count; i++) {
                var operand = i < node.inputs().size() ? node.inputs().get(i) : recipe.reference();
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
        if (used != size) throw new IllegalArgumentException("Connection would create a cycle" + (edited == null ? "" : " at " + edited.id()));
        return order;
    }

    private static Graph rebuild(Graph graph, GraphNode edited, List<TensorDescriptor> formals, NodeId[] ids,
                                 Retype retype, List<Region> scope) {
        var local = retype.recipes().getOrDefault(scope, Map.of());
        int[] order = dependencyOrder(graph, edited, local);
        var values = new ArrayList<>(graph.values());
        var changed = new BitSet(values.size());
        if (formals != null)
            for (int i = 0; i < formals.size(); i++) assign(values, changed, graph.inputs().get(i), formals.get(i));
        var nodes = new ArrayList<GraphNode>(graph.nodes().size());
        for (int i = 0; i < graph.nodes().size(); i++) {
            int oldIndex = order == null ? i : order[i];
            var original = graph.nodes().get(oldIndex);
            var node = edited != null && edited.id().equals(original.id()) ? edited : original;
            var recipe = local.get(original.id());
            if (recipe != null && changed.get(recipe.reference().value())) {
                var id = derive(node, recipe.recipe().apply(values.get(recipe.reference().value()).descriptor()), values, nodes, changed);
                if (ids != null) ids[oldIndex] = id;
            } else {
                if (!node.equals(original) || changedOperand(node, changed)) node = infer(node, values, changed, retype, scope);
                var id = nodes.size() == oldIndex ? original.id() : new NodeId(nodes.size());
                if (ids != null) ids[oldIndex] = id;
                nodes.add(id.equals(node.id()) ? node : new GraphNode(id, node.operation(), node.inputs(), node.outputs()));
            }
        }
        return new Graph(values, nodes, graph.inputs(), graph.outputs());
    }

    private static NodeId derive(GraphNode target, Graph recipe, List<GraphValue> values,
                                 List<GraphNode> nodes, BitSet changed) {
        if (!recipe.inputs().isEmpty() || recipe.outputs().size() != 1 || target.outputs().size() != 1)
            throw new IllegalArgumentException("Expected a single closed result for descriptor derivation");
        var result = recipe.outputs().getFirst();
        var output = target.outputs().getFirst();
        var ids = new ValueId[recipe.values().size()];
        NodeId producer = null;
        for (var node : recipe.nodes()) {
            switch (node.operation()) {
                case GraphOperation.Primitive primitive -> {
                    if (!OperationInference.matchesResults(primitive.operation(), descriptors(recipe.values(), node.inputs()),
                            descriptors(recipe.values(), node.outputs())))
                        throw new IllegalArgumentException("Invalid stored primitive result in a descriptor recipe");
                }
                case GraphOperation.Alias ignored -> { }
                default -> throw new IllegalArgumentException("Descriptor recipes cannot contain structured operations");
            }
            var inputs = node.inputs().stream().map(v -> ids[v.value()]).toList();
            var outputs = new ArrayList<ValueId>(node.outputs().size());
            var id = new NodeId(nodes.size());
            for (var value : node.outputs()) {
                var descriptor = recipe.value(value).descriptor();
                if (value.equals(result)) {
                    ids[value.value()] = output;
                    assign(values, changed, output, descriptor);
                    producer = id;
                } else {
                    var next = new ValueId(values.size());
                    values.add(new GraphValue(next, descriptor));
                    ids[value.value()] = next;
                }
                outputs.add(ids[value.value()]);
            }
            nodes.add(new GraphNode(id, node.operation(), inputs, outputs));
        }
        return Objects.requireNonNull(producer);
    }

    private static boolean changedOperand(GraphNode node, BitSet changed) {
        for (var id : node.inputs()) if (changed.get(id.value())) return true;
        return false;
    }

    private static GraphNode infer(GraphNode node, List<GraphValue> values, BitSet changed, Retype retype, List<Region> scope) {
        try {
            var inputs = descriptors(values, node.inputs());
            var operation = node.operation();
            List<TensorDescriptor> results;
            switch (operation) {
                case GraphOperation.Primitive primitive -> results = OperationInference.infer(primitive.operation(),
                        retype.planner() == null ? inputs : retype.planner().inputs(scope, node.id(), inputs));
                case GraphOperation.Alias ignored -> results = inputs;
                case GraphOperation.If branch -> {
                    var data = inputs.subList(1, inputs.size());
                    var yes = retype(branch.whenTrue(), data, retype, childScope(scope, node.id(), "whenTrue", retype));
                    var no = retype(branch.whenFalse(), data, retype, childScope(scope, node.id(), "whenFalse", retype));
                    if (yes != branch.whenTrue() || no != branch.whenFalse()) operation = new GraphOperation.If(yes, no);
                    results = new ArrayList<>(descriptors(yes.graph().values(), yes.results()));
                    results.addAll(descriptors(yes.graph().values(), yes.residuals()));
                    results.addAll(descriptors(no.graph().values(), no.residuals()));
                }
                case GraphOperation.While loop -> {
                    var condition = retype(loop.condition(), inputs, retype, childScope(scope, node.id(), "condition", retype));
                    var body = retype(loop.body(), inputs, retype, childScope(scope, node.id(), "body", retype));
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
                    var body = retypeScan(scan, inputs, time, retype, childScope(scope, node.id(), "body", retype));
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

    private static GraphRegion retypeScan(GraphOperation.Scan scan, List<TensorDescriptor> inputs, Dimension time,
                                          Retype retype, List<Region> scope) {
        var formals = new ArrayList<>(inputs);
        int sequenceEnd = scan.carryCount() + scan.sequenceCount();
        for (int i = scan.carryCount(); i < sequenceEnd; i++) {
            var sequence = inputs.get(i);
            var shape = sequence.shape();
            if (!shape.isRanked() || shape.rank() == 0 || !shape.dimension(0).equals(time))
                throw new IllegalArgumentException("Scan sequence time dimensions differ");
            formals.set(i, sequence.withShape(StructuredInference.sliceShape(shape)));
        }
        return retype(scan.body(), formals, retype, scope);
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

    private static List<Region> childScope(List<Region> scope, NodeId node, String name, Retype retype) {
        if (retype.recipes().isEmpty() && retype.planner() == null) return scope;
        var child = new ArrayList<>(scope);
        child.add(new Region(node, name));
        return retype.planner() == null ? child : List.copyOf(child);
    }

    private static GraphRegion retype(GraphRegion region, List<TensorDescriptor> inputs, Retype retype, List<Region> scope) {
        var graph = region.graph();
        if (inputs.equals(descriptors(graph.values(), graph.inputs()))) return region;
        return new GraphRegion(rebuild(graph, null, inputs, null, retype, scope), region.results(), region.residuals());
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
