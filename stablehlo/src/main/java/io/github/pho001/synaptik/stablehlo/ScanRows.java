package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphScanRows;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScanSemantics;
import io.github.pho001.synaptik.tensor.shape.Dimension;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.OptionalInt;

/** Adapts the frontend's pure contributor rules to Tensor-free lexical graph regions. */
final class ScanRows {
    private ScanRows() {}

    record Children(Proof first, Proof second) {}
    record Proof(Scan.ValueSemantics[] values, Map<Integer, Children> children) {
        Scan.ValueSemantics value(ValueId id) { return values[id.value()]; }
        Children children(GraphNode node) { return children.get(node.id().value()); }
    }

    static Proof prove(GraphOperation.Scan scan, Dimension batch) {
        Graph graph = scan.body().graph();
        var formals = new ArrayList<Scan.ValueSemantics>(graph.inputs().size());
        for (int i = 0; i < graph.inputs().size(); i++) formals.add(GraphScanRows.formal(scan, i, batch));
        Proof proof = prove(graph, formals, batch);
        var sharedUpdates = GraphScanRows.sharedCarryUpdates(scan);
        // The only use of a shared carry is its own terminal Add(previous, contribution).
        for (GraphNode node : graph.nodes()) {
            for (int input = 0; input < node.inputs().size(); input++) {
                Scan.ValueSemantics fact = proof.value(node.inputs().get(input));
                for (int root : fact.directInputs()) {
                    if (root < scan.rowCarryCount() || root >= scan.carryCount()) continue;
                    if (input != 0 || !isAdd(node) || node.outputs().size() != 1
                            || !node.inputs().getFirst().equals(graph.inputs().get(root))
                            || !node.outputs().getFirst().equals(scan.body().results().get(root))) {
                        throw failure();
                    }
                }
            }
        }
        for (int i = 0; i < scan.carryCount(); i++) {
            ValueId result = scan.body().results().get(i);
            Scan.ValueSemantics fact = proof.value(result);
            if (i < scan.rowCarryCount()) {
                if (!fact.rowAxis().equals(OptionalInt.of(0)) || fact.terminal()) throw failure();
            } else {
                GraphNode add = sharedUpdates.get(i - scan.rowCarryCount());
                Scan.ValueSemantics contribution = proof.value(add.inputs().get(1));
                if (fact.rowAxis().isPresent() || contribution.rowAxis().isPresent()) throw failure();
                for (int root : contribution.directInputs()) {
                    if (root >= scan.rowCarryCount() && root < scan.carryCount()) throw failure();
                }
            }
        }
        for (int i = scan.carryCount(); i < scan.body().results().size(); i++) {
            Scan.ValueSemantics fact = proof.value(scan.body().results().get(i));
            if (!fact.rowAxis().equals(OptionalInt.of(0)) || fact.terminal()) throw failure();
        }
        return proof;
    }

    private static Proof prove(Graph graph, List<Scan.ValueSemantics> inputs, Dimension batch) {
        var values = new Scan.ValueSemantics[graph.values().size()];
        var children = new HashMap<Integer, Children>();
        for (int i = 0; i < inputs.size(); i++) {
            Scan.ValueSemantics input = inputs.get(i);
            values[graph.inputs().get(i).value()] = new Scan.ValueSemantics(input.rowAxis(), input.terminal(), List.of(i));
        }
        for (GraphNode node : graph.nodes()) {
            var inputFacts = new ArrayList<Scan.ValueSemantics>(node.inputs().size());
            for (ValueId id : node.inputs()) inputFacts.add(values[id.value()]);
            List<Scan.ValueSemantics> local = switch (node.operation()) {
                case GraphOperation.Alias ignored -> throw failure();
                case GraphOperation.Primitive primitive -> ScanSemantics.ordinary(primitive.operation(),
                        descriptors(graph, node.inputs()), inputFacts, descriptors(graph, node.outputs()), batch);
                case GraphOperation.If conditional -> {
                    if (inputFacts.getFirst().rowAxis().isPresent()) throw failure();
                    List<Scan.ValueSemantics> operands = inputFacts.subList(1, inputFacts.size());
                    Proof whenTrue = prove(conditional.whenTrue().graph(), operands, batch);
                    Proof whenFalse = prove(conditional.whenFalse().graph(), operands, batch);
                    children.put(node.id().value(), new Children(whenTrue, whenFalse));
                    var selected = new ArrayList<Scan.ValueSemantics>(node.outputs().size());
                    for (int i = 0; i < conditional.whenTrue().results().size(); i++) {
                        var a = whenTrue.value(conditional.whenTrue().results().get(i));
                        var b = whenFalse.value(conditional.whenFalse().results().get(i));
                        if (!a.rowAxis().equals(b.rowAxis())) throw failure();
                        BitSet routes = contributors(a);
                        routes.or(contributors(b));
                        selected.add(selected(a, a.terminal() || b.terminal(), routes, inputFacts.getFirst()));
                    }
                    for (ValueId id : conditional.whenTrue().residuals()) {
                        var fact = whenTrue.value(id);
                        selected.add(selected(fact, fact.terminal(), contributors(fact), inputFacts.getFirst()));
                    }
                    for (ValueId id : conditional.whenFalse().residuals()) {
                        var fact = whenFalse.value(id);
                        selected.add(selected(fact, fact.terminal(), contributors(fact), inputFacts.getFirst()));
                    }
                    yield selected;
                }
                case GraphOperation.While loop -> {
                    Proof condition = prove(loop.condition().graph(), inputFacts, batch);
                    Proof body = prove(loop.body().graph(), inputFacts, batch);
                    children.put(node.id().value(), new Children(condition, body));
                    var test = condition.value(loop.condition().results().getFirst());
                    if (test.rowAxis().isPresent() || test.terminal()) throw failure();
                    var updates = new ArrayList<Scan.ValueSemantics>(loop.carryCount());
                    var closure = new ArrayList<BitSet>(loop.carryCount());
                    for (int i = 0; i < loop.carryCount(); i++) {
                        var next = body.value(loop.body().results().get(i));
                        if (!inputFacts.get(i).rowAxis().equals(next.rowAxis())
                                || inputFacts.get(i).terminal() || next.terminal()) throw failure();
                        updates.add(next);
                        var roots = new BitSet(); roots.set(i); closure.add(roots);
                    }
                    boolean changed;
                    do {
                        changed = false;
                        for (int i = 0; i < closure.size(); i++) {
                            var expanded = (BitSet) closure.get(i).clone();
                            expand(expanded, updates.get(i).directInputs(), closure);
                            expand(expanded, test.directInputs(), closure);
                            if (!expanded.equals(closure.get(i))) { closure.set(i, expanded); changed = true; }
                        }
                    } while (changed);
                    var result = new ArrayList<Scan.ValueSemantics>(loop.carryCount());
                    for (int i = 0; i < loop.carryCount(); i++) result.add(new Scan.ValueSemantics(
                            inputFacts.get(i).rowAxis(), false, indices(closure.get(i))));
                    yield result;
                }
                case GraphOperation.RuntimeIf _, GraphOperation.RuntimeLoop _ ->
                        throw new IllegalArgumentException("Host-directed runtime control flow cannot be lowered to StableHLO");
                case GraphOperation.Scan ignored -> throw new IllegalArgumentException("Nested scans are excluded from scan bodies");
            };
            for (int i = 0; i < local.size(); i++) {
                Scan.ValueSemantics output = local.get(i);
                var routes = new BitSet();
                for (int route : output.directInputs()) routes.or(contributors(inputFacts.get(route)));
                values[node.outputs().get(i).value()] = new Scan.ValueSemantics(
                        output.rowAxis(), output.terminal(), indices(routes));
            }
        }
        return new Proof(values, children);
    }

    private static Scan.ValueSemantics selected(Scan.ValueSemantics value, boolean terminal,
                                                 BitSet operands, Scan.ValueSemantics predicate) {
        terminal |= predicate.terminal();
        if (value.rowAxis().isPresent() && terminal) throw failure();
        var routes = new ArrayList<Integer>(); routes.add(0);
        for (int index = operands.nextSetBit(0); index >= 0; index = operands.nextSetBit(index + 1)) routes.add(index + 1);
        return new Scan.ValueSemantics(value.rowAxis(), terminal, routes);
    }

    private static List<TensorDescriptor> descriptors(Graph graph, List<ValueId> ids) {
        var result = new ArrayList<TensorDescriptor>(ids.size());
        for (ValueId id : ids) result.add(graph.value(id).descriptor());
        return result;
    }

    private static BitSet contributors(Scan.ValueSemantics fact) {
        var result = new BitSet();
        for (int input : fact.directInputs()) result.set(input);
        return result;
    }

    private static List<Integer> indices(BitSet routes) {
        var result = new ArrayList<Integer>(routes.cardinality());
        for (int index = routes.nextSetBit(0); index >= 0; index = routes.nextSetBit(index + 1)) result.add(index);
        return result;
    }

    private static void expand(BitSet result, List<Integer> routes, List<BitSet> carries) {
        for (int input : routes) {
            if (input < carries.size()) result.or(carries.get(input));
            else result.set(input);
        }
    }

    private static boolean isAdd(GraphNode node) {
        return node.operation() instanceof GraphOperation.Primitive p && p.operation() instanceof Operation.Add;
    }

    private static IllegalArgumentException failure() {
        return new IllegalArgumentException("Unproved scan row coordinate or shared-state isolation");
    }
}
