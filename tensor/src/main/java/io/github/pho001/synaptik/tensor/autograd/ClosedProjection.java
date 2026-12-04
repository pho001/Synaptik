package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import java.util.*;
import static io.github.pho001.synaptik.tensor.autograd.WhileVjpRules.*;

/** Output-local lexical projection of generated AD regions, before native compilation. */
final class ClosedProjection {
    private ClosedProjection() {}

    static List<Tensor> values(List<Tensor> roots) {
        var projection = new Rebind(List.of(), List.of());
        return roots.stream().map(projection::value).toList();
    }

    static List<Tensor> bind(FunctionBody body, List<Tensor> inputs, List<Tensor> roots) {
        var projection = new Rebind(body.formals(), inputs);
        return roots.stream().map(projection::value).toList();
    }

    private static final class Rebind {
        final IdentityHashMap<Tensor, Tensor> values = new IdentityHashMap<>();
        Rebind(List<Tensor> formals, List<Tensor> inputs) {
            for (int i = 0; i < formals.size(); i++) values.put(formals.get(i), inputs.get(i));
        }
        Tensor value(Tensor original) {
            Tensor existing = values.get(original);
            if (existing != null) return existing;
            if (original.provenance().isEmpty()) return original;
            var provenance = original.provenance().orElseThrow();
            TensorProducer producer = provenance.producer();
            if (producer.operation() instanceof StructuredOperation.If conditional)
                return conditional(original, producer, conditional, provenance.outputIndex());
            if (producer.operation() instanceof StructuredOperation.While loop)
                return loop(original, producer, loop, provenance.outputIndex());
            var rewritten = new TensorProducer(producer.operation(), producer.inputs().stream().map(this::value).toList());
            for (int i = 0; i < producer.outputs().size(); i++) values.put(producer.output(i), rewritten.output(i));
            return values.get(original);
        }

        private Tensor conditional(Tensor original, TensorProducer producer, StructuredOperation.If operation, int selected) {
            int publicCount = operation.whenTrue().outputs().size();
            int falseOffset = publicCount + operation.whenTrue().retainedValues().size();
            Tensor left = selected < publicCount ? operation.whenTrue().outputs().get(selected)
                    : selected < falseOffset ? operation.whenTrue().retainedValues().get(selected - publicCount) : null;
            Tensor right = selected < publicCount ? operation.whenFalse().outputs().get(selected)
                    : selected >= falseOffset ? operation.whenFalse().retainedValues().get(selected - falseOffset) : null;
            BitSet required = left == null ? new BitSet() : ClosedDependencies.primalFunction(operation.whenTrue(), left);
            if (right != null) required.or(ClosedDependencies.primalFunction(operation.whenFalse(), right));
            List<Integer> positions = required.stream().boxed().toList();
            List<Tensor> actuals = positions.stream().map(i -> value(producer.inputs().get(i + 1))).toList();
            List<Tensor> yes = formals(actuals), no = formals(actuals);
            List<Tensor> aBindings = bindings(operation.whenTrue().formals(), positions, yes);
            List<Tensor> bBindings = bindings(operation.whenFalse().formals(), positions, no);
            Tensor a = left == null ? zero(original) : new Rebind(operation.whenTrue().formals(), aBindings).value(left);
            Tensor b = right == null ? zero(original) : new Rebind(operation.whenFalse().formals(), bBindings).value(right);
            Tensor result = If.apply(value(producer.inputs().getFirst()), actuals,
                    FunctionBody.recomputing(yes, List.of(a)), FunctionBody.recomputing(no, List.of(b))).getFirst();
            values.put(original, result); return result;
        }

        private Tensor loop(Tensor original, TensorProducer producer, StructuredOperation.While operation, int selected) {
            List<Integer> positions = ClosedDependencies.primalLoop(operation, selected).stream().boxed().toList();
            List<Tensor> actuals = positions.stream().map(i -> value(producer.inputs().get(i))).toList();
            List<Tensor> cf = formals(actuals), bf = formals(actuals);
            var condition = new Rebind(operation.condition().formals(), bindings(operation.condition().formals(), positions, cf));
            var body = new Rebind(operation.body().formals(), bindings(operation.body().formals(), positions, bf));
            var next = new ArrayList<Tensor>(); var carryPositions = new ArrayList<Integer>();
            for (int position : positions) if (position < operation.carryCount()) {
                next.add(body.value(operation.body().outputs().get(position))); carryPositions.add(position);
            }
            List<Tensor> rewritten = While.apply(actuals.subList(0, next.size()), actuals.subList(next.size(), actuals.size()),
                    new FunctionBody(cf, List.of(condition.value(operation.condition().outputs().getFirst()))), new FunctionBody(bf, next));
            for (int i = 0; i < carryPositions.size(); i++) values.put(producer.output(carryPositions.get(i)), rewritten.get(i));
            return values.get(original);
        }
    }

    private static List<Tensor> bindings(List<Tensor> originals, List<Integer> positions, List<Tensor> replacements) {
        var result = new ArrayList<Tensor>();
        for (Tensor original : originals) result.add(zero(original));
        for (int i = 0; i < positions.size(); i++) result.set(positions.get(i), replacements.get(i));
        return result;
    }
}
