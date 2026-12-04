package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import java.util.*;

/** Output-local lexical contributors, with separate differentiable and primal/control reachability. */
final class ClosedDependencies {
    private ClosedDependencies() {}

    static BitSet loop(StructuredOperation.While loop, int selected) { return loop(loop, selected, false); }
    static BitSet primalLoop(StructuredOperation.While loop, int selected) { return loop(loop, selected, true); }
    static BitSet primalFunction(FunctionBody body, Tensor root) { return body(body.formals(), root, true); }

    private static BitSet loop(StructuredOperation.While loop, int selected, boolean primal) {
        BitSet roots = new BitSet(); roots.set(selected);
        BitSet control = primal ? body(loop.condition().formals(), loop.condition().outputs().getFirst(), true) : new BitSet();
        roots.or(control.get(0, loop.carryCount()));
        BitSet result = recurrence(loop.body().formals(), loop.body().outputs(), roots, primal);
        result.or(control); return result;
    }

    private static BitSet recurrence(List<Tensor> formals, List<Tensor> next, BitSet roots, boolean primal) {
        BitSet result = (BitSet) roots.clone(), visited = new BitSet();
        var pending = new ArrayDeque<Integer>(); roots.stream().forEach(pending::addLast);
        while (!pending.isEmpty()) {
            int carry = pending.removeFirst();
            if (visited.get(carry)) continue;
            visited.set(carry);
            BitSet contributors = body(formals, next.get(carry), primal); result.or(contributors);
            for (int i = contributors.nextSetBit(0); i >= 0 && i < next.size(); i = contributors.nextSetBit(i + 1))
                if (!visited.get(i)) pending.addLast(i);
        }
        return result;
    }

    private static BitSet body(List<Tensor> formals, Tensor root, boolean primal) {
        BitSet result = new BitSet(); Set<Tensor> seen = ScanBody.identitySet();
        var pending = new ArrayDeque<Tensor>(); pending.add(root);
        while (!pending.isEmpty()) {
            Tensor value = pending.removeLast();
            if ((!primal && !value.descriptor().dataType().isFloating()) || !seen.add(value)) continue;
            int position = formals.indexOf(value);
            if (position >= 0) { result.set(position); continue; }
            value.provenance().ifPresent(provenance -> {
                TensorProducer producer = provenance.producer();
                BitSet routes = routes(producer, provenance.outputIndex(), primal);
                for (int i = routes.nextSetBit(0); i >= 0; i = routes.nextSetBit(i + 1)) pending.add(producer.inputs().get(i));
            });
        }
        return result;
    }

    private static BitSet routes(TensorProducer producer, int selected, boolean primal) {
        if (producer.operation() instanceof StructuredOperation.If conditional) {
            int publicCount = conditional.whenTrue().outputs().size();
            int falseOffset = publicCount + conditional.whenTrue().retainedValues().size();
            BitSet operands = new BitSet();
            if (selected < publicCount) {
                operands.or(body(conditional.whenTrue().formals(), conditional.whenTrue().outputs().get(selected), primal));
                operands.or(body(conditional.whenFalse().formals(), conditional.whenFalse().outputs().get(selected), primal));
            } else if (selected < falseOffset)
                operands.or(body(conditional.whenTrue().formals(), conditional.whenTrue().retainedValues().get(selected - publicCount), primal));
            else operands.or(body(conditional.whenFalse().formals(), conditional.whenFalse().retainedValues().get(selected - falseOffset), primal));
            BitSet result = new BitSet(); operands.stream().forEach(i -> result.set(i + 1));
            if (primal) result.set(0);
            return result;
        }
        if (producer.operation() instanceof StructuredOperation.While loop) return loop(loop, selected, primal);
        if (producer.operation() instanceof StructuredOperation.Scan scan) {
            ScanBody template = scan.body(); int c = template.carry().size();
            BitSet contributors;
            if (selected < c) { contributors = new BitSet(); contributors.set(selected); }
            else {
                int emission = selected - c;
                Tensor root = emission < template.emissions().size() ? template.emissions().get(emission)
                        : template.retainedValues().get(emission - template.emissions().size());
                contributors = body(template.formals(), root, primal);
            }
            BitSet carries = contributors.get(0, c);
            contributors.or(recurrence(template.formals(), template.nextCarry(), carries, primal));
            if (primal && scan.lengthAware()) contributors.set(producer.inputs().size() - 1);
            // Saved activity is control state determined by all initial presence channels.
            if (primal && template.activity().isPresent()) contributors.set(0, template.activity().orElseThrow().channelCount());
            return contributors;
        }
        BitSet result = new BitSet(); result.set(0, producer.inputs().size()); return result;
    }
}
