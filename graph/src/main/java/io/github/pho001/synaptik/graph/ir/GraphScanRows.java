package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.Scan.ValueSemantics;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.ScanSemantics;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;
import java.util.function.IntPredicate;
import java.util.stream.IntStream;

/** Row-coordinate and isolation proofs for lexical Scan graphs. */
public final class GraphScanRows {
    private static final StaticDimension ONE = new StaticDimension(1);

    private GraphScanRows() {}

    /**
     * Validates the positional ROW/SHARED declaration of a length-aware scan formal.
     *
     * @param scan the scan owning the formal
     * @param slot the carry, sequence slice or invariant input index in the body
     * @param batch the batch dimension from valid lengths
     * @return the declared semantics of the formal
     */
    public static ValueSemantics formal(GraphOperation.Scan scan, int slot, Dimension batch) {
        require(scan.lengthAware(), "Row declarations require a length-aware Scan");
        var graph = scan.body().graph();
        var descriptor = graph.value(graph.inputs().get(slot)).descriptor();
        int carry = scan.carryCount();
        var axis = slot < scan.rowCarryCount() ? OptionalInt.of(0)
                : slot >= carry && slot - carry < scan.sequenceCount()
                    ? scan.sequenceRowAxes().get(slot - carry) : OptionalInt.empty();
        return ScanSemantics.declared(descriptor, axis, batch);
    }

    /**
     * Finds the positional additive updates of the shared carries, in carry order.
     * This checks the update form only; a caller must still prove operand isolation and contribution semantics.
     *
     * @param scan a length-aware scan with row and shared carry declarations
     * @return the Add node of each shared carry, after all row carry slots
     * @throws IllegalArgumentException if a shared update is not previous carry plus contribution
     */
    public static List<GraphNode> sharedCarryUpdates(GraphOperation.Scan scan) {
        if (scan.rowCarryCount() == scan.carryCount()) return List.of();
        return sharedCarryUpdates(scan, producers(scan.body().graph()));
    }

    /**
     * A positional Scan result or selected saved value produced by the row step.
     * @param slot result followed by residual index in the enclosing Scan output list
     * @param value body-local value producing the output
     */
    public record RowOutput(int slot, ValueId value) {}

    /**
     * A shared carry produced after the row step by reducing row contributions and updating the carry.
     * @param slot shared carry slot in the enclosing Scan
     * @param update body-local Add combining carry and reduction
     * @param reduction body-local terminal sum whose operand is needed by the row step
     */
    public record RowAccumulator(int slot, GraphNode update, GraphNode reduction) {}

    /** A proved independent row step; all IDs belong to the original lexical body. */
    public static final class Projection {
        private final GraphDependencies dependencies;
        private final Rows rows;
        private final List<RowOutput> outputs;
        private final List<RowAccumulator> accumulators;

        private Projection(GraphDependencies dependencies, Rows rows,
                           List<RowOutput> outputs, List<RowAccumulator> accumulators) {
            this.dependencies = dependencies;
            this.rows = rows;
            this.outputs = List.copyOf(outputs);
            this.accumulators = List.copyOf(accumulators);
        }

        /**
         * @param id body-local value ID
         * @return lexical facts of a formal or an output of a retained node, otherwise null
         */
        public ValueSemantics value(ValueId id) { return rows.value(id); }

        /** {@return required row data dependencies, including formal uses and internal contributions} */
        public GraphDependencies dependencies() { return dependencies; }

        /**
         * Specializes a retained operation for execution on an extent-one row. Lexical If and While
         * keep both regions and their ordered inputs, results and residuals with specialized descriptors.
         * @param id body-local node retained by the projection
         * @return the row-local operation in the original operand and result order
         * @throws IllegalArgumentException if the node is not retained or lacks a proved singleton form
         */
        public GraphOperation singletonOperation(NodeId id) {
            require(dependencies.includes(id), "Masked Scan operation is not part of the row projection");
            return rows.singletonOperation(rows.graph().node(id));
        }

        /** {@return ordered row carries, emissions and selected saved values, with positional aliases intact} */
        public List<RowOutput> outputs() { return outputs; }

        /** {@return ordered shared carry updates outside the row step} */
        public List<RowAccumulator> accumulators() { return accumulators; }
    }

    /**
     * Proves an independent-row projection of deterministic primitives and lexical control flow.
     * Semantic results are mandatory; selected saved values and shared carry contributors are also roots.
     * A shared carry can be split off only if its isolated update is a direct terminal sum followed by an Add.
     * This is narrower than native Scan execution, which admits other terminal contributors.
     *
     * @param scan a length-aware scan with lexical row declarations
     * @param batch the batch dimension from valid lengths
     * @param saved whether a saved value is required, indexed into the region's residual roles
     * @return the required row slice and separate shared carry updates
     * @throws IllegalArgumentException if independence, activity scopes or safe omission cannot be proved
     */
    public static Projection independent(GraphOperation.Scan scan, Dimension batch, IntPredicate saved) {
        var body = scan.body();
        var graph = body.graph();
        var rules = scan.activity().orElse(null);
        require(scan.lengthAware(), "Independent row projection requires a length-aware Scan");
        require(rules == null || rules.channelCount() <= scan.rowCarryCount(), "Masked Scan presence channels must be row-indexed");
        var accumulators = new ArrayList<RowAccumulator>();
        var outside = new BitSet(graph.nodes().size());
        if (scan.rowCarryCount() < scan.carryCount()) {
            var definitions = producers(graph);
            var updates = sharedCarryUpdates(scan, definitions);
            for (int i = 0; i < updates.size(); i++) {
                var update = updates.get(i);
                var reduction = definitions[update.inputs().get(1).value()];
                require(reduction != null && reduction.inputs().size() == 1
                                && reduction.operation() instanceof GraphOperation.Primitive primitive && sum(primitive.operation()),
                        "Masked Scan shared carry requires a direct terminal sum");
                if (rules != null) {
                    var sum = reduction.id();
                    var add = update.id();
                    require(!rules.merges().containsKey(sum) && !rules.accumulators().containsKey(sum)
                                    && !rules.merges().containsKey(add)
                                    && (rules.accumulators().containsKey(add) || !rules.operations().containsKey(add)),
                            "Masked Scan requires separate shared sum and accumulator activity rules");
                }
                accumulators.add(new RowAccumulator(i + scan.rowCarryCount(), update, reduction));
                outside.set(update.id().value());
                outside.set(reduction.id().value());
            }
        }
        var outputs = new ArrayList<RowOutput>();
        var roots = new ArrayList<ValueId>();
        for (int i = 0; i < body.results().size(); i++) {
            if (i >= scan.rowCarryCount() && i < scan.carryCount()) continue;
            var value = body.results().get(i);
            outputs.add(new RowOutput(i, value));
            roots.add(value);
        }
        for (int i = 0; i < body.residuals().size(); i++) {
            if (!saved.test(i)) continue;
            var value = body.residuals().get(i);
            outputs.add(new RowOutput(body.results().size() + i, value));
            roots.add(value);
        }
        for (var accumulator : accumulators) roots.add(accumulator.reduction().inputs().getFirst());
        var dependencies = GraphDependencies.from(graph, roots);
        var facts = new ValueSemantics[graph.values().size()];
        var rows = new Rows(graph, facts, new HashMap<>());
        for (int i = 0; i < graph.inputs().size(); i++) {
            var id = graph.inputs().get(i);
            if (i >= scan.rowCarryCount() && i < scan.carryCount())
                require(!dependencies.uses(id), "Masked Scan shared carry may only feed its terminal update");
            facts[id.value()] = formal(scan, i, batch);
        }
        var shared = rules == null ? null : new SharedScopes(rules, facts.length);
        for (var node : graph.nodes()) {
            if (!dependencies.includes(node.id())) {
                if (!outside.get(node.id().value())) requireOmittable(node, graph, rules);
                continue;
            }
            rows.prove(node, batch);
            if (shared != null) shared.check(node, node.outputs().stream().map(rows::value).toList());
        }
        for (var output : outputs) {
            var axis = facts[output.value().value()].rowAxis();
            boolean savedValue = output.slot() >= body.results().size();
            if (savedValue && axis.isEmpty() && rules == null && rows.isPredicate(output.value())) continue;
            require(axis.isPresent() && (savedValue || axis.getAsInt() == 0),
                    "Masked Scan output " + output.slot() + " requires a row-indexed value or a saved shared If predicate");
        }
        for (var accumulator : accumulators) {
            var reduction = accumulator.reduction();
            var input = reduction.inputs().getFirst();
            var fact = facts[input.value()];
            require(fact.rowAxis().isPresent(), "Masked Scan shared carry requires a sum across the proved row axis");
            var operation = ((GraphOperation.Primitive) reduction.operation()).operation();
            var result = ScanSemantics.ordinary(operation, descriptors(graph, reduction.inputs()), List.of(fact),
                    descriptors(graph, reduction.outputs()), batch).getFirst();
            require(result.terminal(), "Masked Scan shared carry requires a terminal row sum");
        }
        return new Projection(dependencies, rows, outputs, accumulators);
    }

    private record Regions(Rows first, Rows second) {}

    private record Rows(Graph graph, ValueSemantics[] facts, Map<NodeId, Regions> regions) {
        ValueSemantics value(ValueId id) { return facts[id.value()]; }

        boolean isPredicate(ValueId value) {
            return regions.keySet().stream().map(graph::node)
                    .anyMatch(node -> node.operation() instanceof GraphOperation.If && node.inputs().getFirst().equals(value));
        }

        void prove(GraphNode node, Dimension batch) {
            var operands = node.inputs().stream().map(this::value).toList();
            var results = switch (node.operation()) {
                case GraphOperation.Primitive primitive when !(primitive.operation() instanceof StructuredOperation) ->
                    ScanSemantics.ordinary(primitive.operation(), descriptors(graph, node.inputs()), operands,
                            descriptors(graph, node.outputs()), batch);
                case GraphOperation.If conditional -> conditional(node, conditional, operands, batch);
                case GraphOperation.While loop -> loop(node, loop, operands, batch);
                default -> throw new IllegalArgumentException(
                        "Masked Scan independent rows require deterministic primitive operations or lexical If/While");
            };
            for (int i = 0; i < results.size(); i++) {
                var fact = results.get(i);
                require(!fact.terminal(), "Masked Scan cannot isolate a terminal row operation");
                var id = node.outputs().get(i);
                ScanSemantics.declared(graph.value(id).descriptor(), fact.rowAxis(), batch);
                facts[id.value()] = fact;
            }
        }

        private List<ValueSemantics> conditional(GraphNode node, GraphOperation.If operation,
                                                  List<ValueSemantics> operands, Dimension batch) {
            var predicate = operands.getFirst();
            require(predicate.rowAxis().isEmpty() && !predicate.terminal(),
                    "Masked Scan If requires a shared predicate independent of row values");
            var captures = operands.subList(1, operands.size());
            var yes = region(operation.whenTrue(), captures, batch);
            var no = region(operation.whenFalse(), captures, batch);
            regions.put(node.id(), new Regions(yes, no));
            // Conservatively retain the predicate and all captures as input contributors.
            var routes = IntStream.range(0, operands.size()).boxed().toList();
            var results = new ArrayList<ValueSemantics>(node.outputs().size());
            for (int i = 0; i < operation.whenTrue().results().size(); i++) {
                var left = yes.value(operation.whenTrue().results().get(i));
                var right = no.value(operation.whenFalse().results().get(i));
                require(left.rowAxis().equals(right.rowAxis()), "Masked Scan If branches disagree on the row axis");
                results.add(new ValueSemantics(left.rowAxis(), false, routes));
            }
            for (var id : operation.whenTrue().residuals())
                results.add(new ValueSemantics(yes.value(id).rowAxis(), false, routes));
            for (var id : operation.whenFalse().residuals())
                results.add(new ValueSemantics(no.value(id).rowAxis(), false, routes));
            return results;
        }

        private List<ValueSemantics> loop(GraphNode node, GraphOperation.While operation,
                                           List<ValueSemantics> operands, Dimension batch) {
            var condition = region(operation.condition(), operands, batch);
            var predicate = condition.value(operation.condition().results().getFirst());
            require(predicate.rowAxis().isEmpty() && !predicate.terminal(),
                    "Masked Scan While requires a shared predicate independent of row values");
            var body = region(operation.body(), operands, batch);
            // The initial carry describes the zero-trip result. Proving the update with the
            // same positional axes establishes those axes (and sharedness) for every iteration.
            var routes = IntStream.range(0, operands.size()).boxed().toList();
            var results = new ArrayList<ValueSemantics>(operation.carryCount());
            for (int i = 0; i < operation.carryCount(); i++) {
                var initial = operands.get(i);
                var next = body.value(operation.body().results().get(i));
                require(!initial.terminal() && !next.terminal() && initial.rowAxis().equals(next.rowAxis()),
                        "Masked Scan While requires each carry to preserve its row axis");
                results.add(new ValueSemantics(initial.rowAxis(), false, routes));
            }
            regions.put(node.id(), new Regions(condition, body));
            return results;
        }

        private static Rows region(GraphRegion region, List<ValueSemantics> operands, Dimension batch) {
            var graph = region.graph();
            var rows = new Rows(graph, new ValueSemantics[graph.values().size()], new HashMap<>());
            for (int i = 0; i < operands.size(); i++) {
                var id = graph.inputs().get(i);
                rows.facts()[id.value()] = operands.get(i);
            }
            // A region can contain checked operations not used by a result; do not prune them.
            for (var node : graph.nodes()) rows.prove(node, batch);
            return rows;
        }

        GraphOperation singletonOperation(GraphNode node) {
            if (node.operation() instanceof GraphOperation.If conditional) {
                var branches = regions.get(node.id());
                return new GraphOperation.If(branches.first().singletonRegion(conditional.whenTrue()),
                        branches.second().singletonRegion(conditional.whenFalse()));
            }
            if (node.operation() instanceof GraphOperation.While loop) {
                var parts = regions.get(node.id());
                return new GraphOperation.While(parts.first().singletonRegion(loop.condition()),
                        parts.second().singletonRegion(loop.body()), loop.carryCount());
            }
            var primitive = (GraphOperation.Primitive) node.operation();
            var inputs = node.inputs().stream().map(this::value).toList();
            if (inputs.stream().noneMatch(fact -> fact.rowAxis().isPresent())) return primitive;
            var outputs = node.outputs().stream().map(this::singletonDescriptor).toList();
            var operation = singleton(primitive.operation(), outputs.getFirst().shape());
            var local = ScanSemantics.ordinary(operation,
                    node.inputs().stream().map(this::singletonDescriptor).toList(), inputs, outputs, ONE);
            for (int i = 0; i < local.size(); i++)
                require(local.get(i).rowAxis().equals(value(node.outputs().get(i)).rowAxis()) && !local.get(i).terminal(),
                        "Masked Scan row proof changes on a singleton row");
            return new GraphOperation.Primitive(operation);
        }

        private GraphRegion singletonRegion(GraphRegion region) {
            var values = graph.values().stream().map(value -> new GraphValue(value.id(), singletonDescriptor(value.id()))).toList();
            var nodes = graph.nodes().stream().map(node ->
                    new GraphNode(node.id(), singletonOperation(node), node.inputs(), node.outputs())).toList();
            return new GraphRegion(new Graph(values, nodes, graph.inputs(), graph.outputs()), region.results(), region.residuals());
        }

        private TensorDescriptor singletonDescriptor(ValueId id) {
            var type = graph.value(id).descriptor();
            var axis = value(id).rowAxis();
            if (axis.isEmpty()) return type;
            var dims = type.shape().dimensions().toArray(Dimension[]::new);
            dims[axis.getAsInt()] = ONE;
            return type.withShape(Shape.ofDimensions(dims));
        }
    }

    private static Operation singleton(Operation operation, Shape shape) {
        return switch (operation) {
            case Operation.Reshape ignored -> new Operation.Reshape(shape);
            case Operation.Expand ignored -> new Operation.Expand(shape);
            case Operation.SumToShape ignored -> new Operation.SumToShape(shape);
            // These operations keep their meaning with an extent-one ROW axis and unchanged rank.
            case Operation.Add _, Operation.Sub _, Operation.Mul _, Operation.Div _, Operation.Neg _,
                 Operation.Reciprocal _, Operation.Exp _, Operation.Log _, Operation.Sqrt _, Operation.Cast _,
                 Operation.ExpandDims _, Operation.Squeeze _, Operation.Sum _,
                 ElementwiseOperation _, ReductionOperation _,
                 IndexOperation.Permute _, IndexOperation.Contiguous _, IndexOperation.Select _, IndexOperation.Gather _,
                 IndexOperation.GatherElements _, IndexOperation.GatherNd _, IndexOperation.Concat _, IndexOperation.Stack _,
                 LinearOperation.Matmul _, LinearOperation.Contract _, LinearOperation.Determinant _, LinearOperation.Diagonal _,
                 NeuralOperation.Softmax _, NeuralOperation.LogSoftmax _, NeuralOperation.LayerNorm _,
                 NeuralOperation.AffineLayerNorm _, NeuralOperation.RmsNorm _, NeuralOperation.AffineRmsNorm _ -> operation;
            default -> throw new IllegalArgumentException("Masked Scan cannot specialize a singleton-row " + operation);
        };
    }

    private static boolean sum(Operation operation) {
        return operation instanceof Operation.Sum || operation instanceof Operation.SumToShape
                || operation instanceof ReductionOperation.Reduce reduce && reduce.kind() == Operation.ReduceKind.SUM;
    }

    private static GraphNode[] producers(Graph graph) {
        var producers = new GraphNode[graph.values().size()];
        for (var node : graph.nodes())
            for (var value : node.outputs()) producers[value.value()] = node;
        return producers;
    }

    private static List<GraphNode> sharedCarryUpdates(GraphOperation.Scan scan, GraphNode[] producers) {
        var graph = scan.body().graph();
        var updates = new ArrayList<GraphNode>(scan.carryCount() - scan.rowCarryCount());
        for (int i = scan.rowCarryCount(); i < scan.carryCount(); i++) {
            var update = producers[scan.body().results().get(i).value()];
            var carry = graph.inputs().get(i);
            require(update != null && update.operation() instanceof GraphOperation.Primitive primitive
                            && primitive.operation() instanceof Operation.Add && update.inputs().size() == 2
                            && update.outputs().size() == 1 && update.inputs().getFirst().equals(carry)
                            && graph.value(update.inputs().get(1)).descriptor().equals(graph.value(carry).descriptor()),
                    "Masked Scan requires an isolated additive shared carry update");
            updates.add(update);
        }
        return List.copyOf(updates);
    }

    private static List<TensorDescriptor> descriptors(Graph graph, List<ValueId> ids) {
        return ids.stream().map(id -> graph.value(id).descriptor()).toList();
    }

    private static void requireOmittable(GraphNode node, Graph graph, GraphScanActivity rules) {
        // Having no data consumer does not prove that an operation cannot fail or observe state.
        // Omit only canonical, total primitives; checked inputs, regions and RNG are not discarded.
        var operation = node.operation() instanceof GraphOperation.Primitive primitive ? primitive.operation() : null;
        boolean total = switch (operation) {
            case Operation.Full _, Operation.Add _, Operation.Sub _, Operation.Mul _, Operation.Div _, Operation.Neg _,
                    Operation.Reciprocal _, Operation.Exp _, Operation.Log _, Operation.Sqrt _, Operation.Cast _,
                    Operation.Sum _, Operation.SumToShape _, ReductionOperation.Reduce _ -> true;
            case null, default -> false;
        };
        if (!total || !OperationInference.infer(operation, descriptors(graph, node.inputs())).equals(descriptors(graph, node.outputs()))
                || rules != null && !(operation instanceof Operation.Add)
                    && (rules.merges().containsKey(node.id()) || rules.accumulators().containsKey(node.id()))) {
            throw new IllegalArgumentException("Masked Scan cannot omit an unproved unused operation: " + node.id());
        }
    }

    /** A shared expression evaluated with any(row scope) may be duplicated only within that scope. */
    private static final class SharedScopes {
        private final GraphScanActivity rules;
        private final BitSet[] guarded;

        SharedScopes(GraphScanActivity rules, int values) {
            this.rules = rules;
            guarded = new BitSet[values];
        }

        void check(GraphNode node, List<ValueSemantics> outputs) {
            var merge = rules.merges().get(node.id());
            var accumulator = rules.accumulators().get(node.id());
            var operation = rules.operations().get(node.id());
            var left = roots(merge != null ? merge.left() : accumulator != null ? null : operation);
            var right = merge != null ? roots(merge.right()) : accumulator != null ? roots(accumulator) : left;
            for (int i = 0; i < node.inputs().size(); i++) {
                var producer = guarded[node.inputs().get(i).value()];
                if (producer == null) continue;
                var consumer = i == 0 ? left : right;
                require(consumer != null && subset(consumer, producer),
                        "Masked Scan cannot isolate a shared value observed outside its row activity scope");
            }
            for (int i = 0; i < outputs.size(); i++) {
                if (outputs.get(i).rowAxis().isPresent()) continue;
                require(accumulator == null, "Masked Scan cannot isolate a shared accumulator inside a row");
                if (merge == null) guarded[node.outputs().get(i).value()] = left;
                else if (left != null && right != null) {
                    var combined = (BitSet) left.clone();
                    combined.or(right);
                    guarded[node.outputs().get(i).value()] = combined;
                }
            }
        }

        private static boolean subset(BitSet subset, BitSet superset) {
            for (int bit = subset.nextSetBit(0); bit >= 0; bit = subset.nextSetBit(bit + 1))
                if (!superset.get(bit)) return false;
            return true;
        }

        private BitSet roots(List<Integer> scope) {
            if (scope == null || rules.emissionSeed() && scope.contains(rules.channelCount())) return null;
            var bits = new BitSet();
            for (int root : scope) if (root < rules.channelCount()) bits.set(root);
            return bits;
        }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
