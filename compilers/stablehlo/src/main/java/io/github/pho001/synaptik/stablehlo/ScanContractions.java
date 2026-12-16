package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphScanActivity;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.List;

import static io.github.pho001.synaptik.stablehlo.MlirContext.Value;

/** Fuse two adjoint weight contractions without materializing the full shared cotangent history. */
final class ScanContractions {
    private static final int BLOCK = 16;
    private static final List<Integer> TIME_BATCH = List.of(0, 1);

    private final Plan[] scans;
    private final Plan[] contracts;

    private ScanContractions(int nodes) {
        scans = new Plan[nodes];
        contracts = new Plan[nodes];
    }

    static ScanContractions find(Graph graph, List<ValueId> publications, List<ValueId> residuals) {
        Uses uses = null;
        ScanContractions plans = null;
        for (GraphNode node : graph.nodes()) {
            if (!(node.operation() instanceof GraphOperation.Scan scan) || !scan.reverse() || scan.lengthAware()
                    || scan.emissionCount() == 0 || scan.activity().isEmpty()) continue;
            var rules = scan.activity().orElseThrow();
            if (!rules.emissionSeed() || rules.accumulators().isEmpty()) continue;
            if (MlirContext.dim(shape(graph, node.inputs().get(scan.carryCount())), 0) < BLOCK * 2L) continue;
            if (uses == null) uses = new Uses(graph, publications, residuals);
            Plan plan = match(graph, uses, node, scan, rules);
            if (plan == null) continue;
            if (plans == null) plans = new ScanContractions(graph.nodes().size());
            plans.contracts[plan.contract().id().value()] = plan;
            plans.scans[node.id().value()] = plan;
        }
        return plans;
    }
    Plan contract(GraphNode node) { return contracts[node.id().value()]; }
    Plan scan(GraphNode node) { return scans[node.id().value()]; }

    record Plan(int carry, int hiddenSequence, ValueId cotangent, GraphNode contract, ValueId inputSequence,
                boolean historyFirst, GraphNode add, GraphNode dot, GraphNode transpose) {
        boolean omitted(GraphNode node) { return node == add || node == dot || node == transpose; }
    }

    private static Plan match(Graph graph, Uses outer, GraphNode node, GraphOperation.Scan scan,
                              GraphScanActivity rules) {
        var region = scan.body();
        var body = region.graph();
        if (!StableHloLowering.statusFree(body)) return null;
        int carries = scan.carryCount();
        int firstResidual = region.results().size();
        Uses inner = new Uses(body, region.results(), List.of());
        // Capture lists potential higher-order residuals even when nothing reads them.
        // Only a live residual can observe an accumulator or its intermediate values.
        for (int i = 0; i < region.residuals().size(); i++) {
            if (outer.count(node.outputs().get(firstResidual + i)) != 0) inner.publish(region.residuals().get(i));
        }
        for (int i = carries; i < region.results().size(); i++) {
            ValueId history = node.outputs().get(i);
            if (!matrixSeries(graph, history)) continue;
            GraphNode contract = outer.soleUser(history);
            if (!isTimeBatchContract(contract)) continue;
            boolean historyFirst = contract.inputs().getFirst().equals(history);
            ValueId x = contract.inputs().get(historyFirst ? 1 : 0);
            GraphNode xDefinition = outer.definition(x);
            if (!matrixSeries(graph, x) || !samePrefix(shape(graph, history), shape(graph, x))
                    || xDefinition != null && xDefinition.id().value() >= node.id().value()) continue;
            ValueId dg = region.results().get(i);
            if (otherHistoryUses(node, scan, outer, i, dg)) continue;
            for (var entry : rules.accumulators().entrySet()) {
                GraphNode add = body.node(entry.getKey());
                if (!(primitive(add) instanceof Operation.Add) || rules.merges().containsKey(add.id())
                        || !entry.getValue().contains(rules.channelCount())) continue;
                ValueId sum = add.outputs().getFirst();
                int carry = region.results().subList(0, carries).indexOf(sum);
                if (carry < rules.channelCount() || inner.count(sum) != 1) continue;
                ValueId old = body.inputs().get(carry);
                if (!add.inputs().getFirst().equals(old) || inner.soleUser(old) != add) continue;
                ValueId product = add.inputs().getLast();
                GraphNode dot = inner.definition(product);
                if (!body.value(old).descriptor().equals(body.value(product).descriptor())) continue;
                if (!(primitive(dot) instanceof LinearOperation.Matmul) || !always(rules, dot)
                        || !dot.inputs().getLast().equals(dg) || inner.soleUser(product) != add) continue;
                ValueId transposed = dot.inputs().getFirst();
                GraphNode transpose = inner.definition(transposed);
                if (!(primitive(transpose) instanceof IndexOperation.Permute(var axes)) || !axes.equals(List.of(1, 0))
                        || !always(rules, transpose) || inner.soleUser(transposed) != dot) continue;
                int hidden = body.inputs().indexOf(transpose.inputs().getFirst());
                if (hidden < carries || hidden >= carries + scan.sequenceCount()) continue;
                ValueId h = node.inputs().get(hidden);
                if (!matrixSeries(graph, h) || !samePrefix(shape(graph, history), shape(graph, h))) continue;
                return new Plan(carry, hidden, dg, contract, x, historyFirst, add, dot, transpose);
            }
        }
        return null;
    }

    private static boolean otherHistoryUses(GraphNode node, GraphOperation.Scan scan, Uses outer, int chosen, ValueId dg) {
        var region = scan.body();
        int results = region.results().size();
        for (int i = scan.carryCount(); i < node.outputs().size(); i++) {
            if (i == chosen || outer.count(node.outputs().get(i)) == 0) continue;
            ValueId step = i < results ? region.results().get(i) : region.residuals().get(i - results);
            if (step.equals(dg)) return true;
        }
        return false;
    }

    private static boolean always(GraphScanActivity rules, GraphNode node) {
        var scope = rules.operations().get(node.id());
        return scope == null || scope.contains(rules.channelCount());
    }

    private static Operation primitive(GraphNode node) {
        return node != null && node.operation() instanceof GraphOperation.Primitive p ? p.operation() : null;
    }

    private static boolean isTimeBatchContract(GraphNode node) {
        return primitive(node) instanceof LinearOperation.Contract(var left, var right)
                && left.equals(TIME_BATCH) && right.equals(TIME_BATCH);
    }

    private static boolean matrixSeries(Graph graph, ValueId id) {
        var descriptor = graph.value(id).descriptor();
        Shape shape = descriptor.shape();
        return descriptor.dataType() == DataType.FLOAT32 && shape.rank() == 3
                && MlirContext.dim(shape, 1) > 0 && MlirContext.dim(shape, 2) > 0;
    }

    private static Shape shape(Graph graph, ValueId id) { return graph.value(id).descriptor().shape(); }

    private static boolean samePrefix(Shape a, Shape b) {
        return a.dimension(0).equals(b.dimension(0)) && a.dimension(1).equals(b.dimension(1));
    }

    @FunctionalInterface
    interface Step {
        List<Value> apply(Value time, List<Value> state, Value lane);
    }

    static List<Value> lower(MlirContext c, long time, List<Value> initial, Step step,
                             Plan plan, Value hidden, Value input, Shape cotangent, Shape inputWeight) {
        var state = new ArrayList<>(initial);
        state.add(c.zero(DataType.FLOAT32, inputWeight));
        List<Value> full = c.fixedLoop(time / BLOCK, state, (group, current) -> {
            Value end = c.binary("subtract", c.integer(time), c.binary("multiply", group, c.integer(BLOCK)));
            return block(c, BLOCK, end, current, step, plan, hidden, input, cotangent);
        });
        int tail = (int) (time % BLOCK);
        return tail == 0 ? full : block(c, tail, c.integer(tail), full, step, plan, hidden, input, cotangent);
    }

    private static List<Value> block(MlirContext c, int size, Value end, List<Value> outer, Step step,
                                     Plan plan, Value hidden, Value input, Shape cotangent) {
        int carry = plan.carry();
        Value inputWeight = outer.getLast();
        var initial = new ArrayList<>(outer.subList(0, outer.size() - 1));
        initial.remove(carry);
        initial.add(c.zero(DataType.FLOAT32, Shape.of(size, MlirContext.dim(cotangent, 0), MlirContext.dim(cotangent, 1))));
        Value start = c.binary("subtract", end, c.integer(size));
        List<Value> inner = c.fixedLoop(size, initial, (iteration, current) -> {
            Value lane = c.binary("subtract", c.integer(size - 1), iteration);
            return step.apply(c.binary("add", start, lane), current, lane);
        });
        Value dg = inner.getLast();
        Value h = tile(c, hidden, start, size);
        Value x = tile(c, input, start, size);
        Value dwHidden = c.binary("add", outer.get(carry), contract(c, h, dg));
        Value dwInput = c.binary("add", inputWeight, plan.historyFirst() ? contract(c, dg, x) : contract(c, x, dg));
        var result = new ArrayList<>(inner.subList(0, inner.size() - 1));
        result.add(carry, dwHidden);
        result.add(dwInput);
        return result;
    }

    private static Value tile(MlirContext c, Value sequence, Value start, int size) {
        Value zero = c.integer(0);
        return c.dynamicSlice(sequence, List.of(start, zero, zero),
                new long[]{size, MlirContext.dim(sequence.shape(), 1), MlirContext.dim(sequence.shape(), 2)});
    }

    private static Value contract(MlirContext c, Value left, Value right) {
        return c.dotGeneral(left, right, List.of(), List.of(), TIME_BATCH, TIME_BATCH);
    }

    private static final class Uses {
        private final GraphNode[] definitions;
        private final GraphNode[] users;
        private final int[] counts;

        Uses(Graph graph, List<ValueId> publications, List<ValueId> residuals) {
            definitions = new GraphNode[graph.values().size()];
            users = new GraphNode[definitions.length];
            counts = new int[definitions.length];
            for (GraphNode node : graph.nodes()) {
                for (ValueId id : node.outputs()) definitions[id.value()] = node;
                for (ValueId id : node.inputs()) {
                    users[id.value()] = node;
                    counts[id.value()]++;
                }
            }
            for (ValueId id : publications) publish(id);
            for (ValueId id : residuals) publish(id);
        }

        void publish(ValueId id) { counts[id.value()]++; }

        GraphNode definition(ValueId id) { return definitions[id.value()]; }
        GraphNode soleUser(ValueId id) { return count(id) == 1 ? users[id.value()] : null; }
        int count(ValueId id) { return counts[id.value()]; }
    }
}
