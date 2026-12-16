package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import java.util.ArrayDeque;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;

/** Finds the identities of closed expressions that can alias caller inputs. */
final class CallbackExpressions {
    private CallbackExpressions() {}

    private record Visit(Tensor value, boolean expanded) {}

    static void retainClosed(List<Tensor> operands, List<Tensor> results, Set<Tensor> closed) {
        var known = new IdentityHashMap<Tensor, Boolean>();
        operands.forEach(input -> known.put(input, false));
        var pending = new ArrayDeque<Visit>();
        for (Tensor result : results) pending.push(new Visit(result, false));
        while (!pending.isEmpty()) {
            var visit = pending.pop();
            Tensor value = visit.value();
            if (known.containsKey(value)) continue;
            var origin = value.provenance().orElse(null);
            if (origin == null) {
                known.put(value, false);
                continue;
            }
            var producer = origin.producer();
            if (!visit.expanded()) {
                pending.push(new Visit(value, true));
                for (Tensor input : producer.inputs())
                    if (!known.containsKey(input)) pending.push(new Visit(input, false));
                if (producer.operation() instanceof StructuredOperation.If branch) {
                    for (Tensor output : branch.whenTrue().outputs()) pending.push(new Visit(output, false));
                    for (Tensor output : branch.whenFalse().outputs()) pending.push(new Visit(output, false));
                }
            } else {
                boolean independent = producer.inputs().stream().allMatch(input -> known.get(input));
                known.put(value, independent);
                if (independent) closed.add(value);
            }
        }
    }

}
