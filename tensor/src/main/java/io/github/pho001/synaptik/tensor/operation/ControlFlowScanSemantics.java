package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.shape.Dimension;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.IdentityHashMap;
import java.util.List;

/** Contributor-aware lexical proofs; numeric extents never establish row identity. */
final class ControlFlowScanSemantics {
    private ControlFlowScanSemantics() {}

    private static IllegalArgumentException failure() {
        return new IllegalArgumentException("unproved control-flow scan row coordinate or shared-state isolation");
    }

    static List<Scan.ValueSemantics> conditional(StructuredOperation.If operation,
            List<Scan.ValueSemantics> inputs, Dimension batch) {
        Scan.ValueSemantics predicate = inputs.getFirst();
        if (predicate.rowAxis().isPresent()) throw failure();
        var operands = inputs.subList(1, inputs.size());
        var whenTrue = prove(operation.whenTrue(), operands, batch);
        var whenFalse = prove(operation.whenFalse(), operands, batch);
        var result = new ArrayList<Scan.ValueSemantics>();
        for (int i = 0; i < operation.whenTrue().outputs().size(); i++) {
            Scan.ValueSemantics left = whenTrue.get(operation.whenTrue().outputs().get(i));
            Scan.ValueSemantics right = whenFalse.get(operation.whenFalse().outputs().get(i));
            if (!left.rowAxis().equals(right.rowAxis())) throw failure();
            BitSet routes = contributors(left);
            routes.or(contributors(right));
            result.add(selected(left, left.terminal() || right.terminal(), routes, predicate));
        }
        for (Tensor value : operation.whenTrue().retainedValues()) {
            Scan.ValueSemantics fact = whenTrue.get(value);
            result.add(selected(fact, fact.terminal(), contributors(fact), predicate));
        }
        for (Tensor value : operation.whenFalse().retainedValues()) {
            Scan.ValueSemantics fact = whenFalse.get(value);
            result.add(selected(fact, fact.terminal(), contributors(fact), predicate));
        }
        return List.copyOf(result);
    }

    private static Scan.ValueSemantics selected(Scan.ValueSemantics value, boolean terminal,
            BitSet operandRoutes, Scan.ValueSemantics predicate) {
        terminal |= predicate.terminal();
        if (value.rowAxis().isPresent() && terminal) throw failure();
        var routes = new ArrayList<Integer>();
        routes.add(0);
        operandRoutes.stream().forEach(index -> routes.add(index + 1));
        return new Scan.ValueSemantics(value.rowAxis(), terminal, routes);
    }

    static List<Scan.ValueSemantics> loop(StructuredOperation.While operation,
            List<Scan.ValueSemantics> inputs, Dimension batch) {
        var condition = prove(operation.condition(), inputs, batch)
                .get(operation.condition().outputs().getFirst());
        if (condition.rowAxis().isPresent() || condition.terminal()) throw failure();
        var body = prove(operation.body(), inputs, batch);
        var updates = new ArrayList<Scan.ValueSemantics>();
        var closure = new ArrayList<BitSet>();
        for (int i = 0; i < operation.carryCount(); i++) {
            Scan.ValueSemantics next = body.get(operation.body().outputs().get(i));
            if (!inputs.get(i).rowAxis().equals(next.rowAxis())
                    || inputs.get(i).terminal() || next.terminal()) throw failure();
            updates.add(next);
            var initial = new BitSet();
            initial.set(i);
            closure.add(initial);
        }
        // Finite contributor closure across recurrence, independent of iteration count.
        boolean changed;
        do {
            changed = false;
            for (int i = 0; i < closure.size(); i++) {
                BitSet expanded = (BitSet) closure.get(i).clone();
                expand(expanded, updates.get(i).directInputs(), closure);
                expand(expanded, condition.directInputs(), closure);
                if (!expanded.equals(closure.get(i))) {
                    closure.set(i, expanded);
                    changed = true;
                }
            }
        } while (changed);
        var result = new ArrayList<Scan.ValueSemantics>();
        for (int i = 0; i < closure.size(); i++)
            result.add(new Scan.ValueSemantics(inputs.get(i).rowAxis(), false, indices(closure.get(i))));
        return List.copyOf(result);
    }

    private static void expand(BitSet target, List<Integer> routes, List<BitSet> carry) {
        for (int input : routes) {
            if (input < carry.size()) target.or(carry.get(input));
            else target.set(input);
        }
    }

    private static IdentityHashMap<Tensor, Scan.ValueSemantics> prove(FunctionBody body,
            List<Scan.ValueSemantics> inputs, Dimension batch) {
        var facts = new IdentityHashMap<Tensor, Scan.ValueSemantics>();
        for (int i = 0; i < body.formals().size(); i++) {
            Scan.ValueSemantics input = inputs.get(i);
            facts.put(body.formals().get(i), new Scan.ValueSemantics(input.rowAxis(), input.terminal(), List.of(i)));
        }
        for (TensorProducer producer : body.producers()) {
            var local = ScanSemantics.ordinary(producer.operation(),
                    producer.inputs().stream().map(Tensor::descriptor).toList(),
                    producer.inputs().stream().map(facts::get).toList(), producer.outputDescriptors(), batch);
            for (int i = 0; i < local.size(); i++) {
                Scan.ValueSemantics output = local.get(i);
                var routes = new BitSet();
                for (int input : output.directInputs())
                    routes.or(contributors(facts.get(producer.inputs().get(input))));
                facts.put(producer.output(i), new Scan.ValueSemantics(output.rowAxis(), output.terminal(), indices(routes)));
            }
        }
        return facts;
    }

    private static BitSet contributors(Scan.ValueSemantics fact) {
        var result = new BitSet();
        for (int input : fact.directInputs()) result.set(input);
        return result;
    }

    private static List<Integer> indices(BitSet routes) {
        return routes.stream().boxed().toList();
    }
}
