package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.*;

/** Reverse dynamic loops by replay: O(T²) body work and iteration-independent tape storage. */
final class WhileVjpRules {
    private WhileVjpRules() {}

    static List<Tensor> apply(StructuredOperation.While loop, List<Tensor> inputs, List<Tensor> seeds) {
        BitSet required = new BitSet();
        for (int i = 0; i < seeds.size(); i++)
            if (seeds.get(i) != null) required.or(ClosedDependencies.primalLoop(loop, i));
        Projection projected = project(loop, inputs, required, -1);
        List<Tensor> projectedSeeds = projected.positions().subList(0, projected.loop().carryCount())
                .stream().map(seeds::get).toList();
        List<Tensor> contributions = reverse(projected.loop(), projected.inputs(), projectedSeeds);
        Tensor[] result = new Tensor[inputs.size()];
        for (int i = 0; i < projected.positions().size(); i++) result[projected.positions().get(i)] = contributions.get(i);
        return Arrays.asList(result);
    }

    private static List<Tensor> reverse(StructuredOperation.While loop, List<Tensor> inputs, List<Tensor> seeds) {
        Tensor[] result = new Tensor[inputs.size()];
        int c = loop.carryCount();
        BitSet reachable = new BitSet();
        for (int i = 0; i < seeds.size(); i++)
            if (seeds.get(i) != null) reachable.or(ClosedDependencies.loop(loop, i));
        var floating = new ArrayList<Integer>();
        var invariants = new ArrayList<Integer>();
        for (int i = 0; i < inputs.size(); i++) if (reachable.get(i) && inputs.get(i).descriptor().dataType().isFloating()) {
            if (i < c) floating.add(i); else invariants.add(i);
        }

        // Count the actual pre-tested trajectory. The count is discrete, never a differentiable bound.
        var countedInitial = new ArrayList<>(inputs.subList(0, c)); countedInitial.add(integer(0));
        var countedActuals = new ArrayList<>(countedInitial); countedActuals.addAll(inputs.subList(c, inputs.size()));
        List<Tensor> cf = formals(countedActuals), bf = formals(countedActuals);
        List<Tensor> conditionInputs = originalInputs(cf, c);
        Tensor predicate = ClosedVjp.bind(loop.condition(), conditionInputs).get(loop.condition().outputs().getFirst());
        var bound = ClosedVjp.bind(loop.body(), originalInputs(bf, c));
        var countedNext = new ArrayList<Tensor>();
        for (Tensor output : loop.body().outputs()) countedNext.add(bound.get(output));
        countedNext.add(bf.get(c).add(integer(1)));
        var counted = new StructuredOperation.While(new FunctionBody(cf, List.of(predicate)), new FunctionBody(bf, countedNext), c + 1);
        Projection countedProjection = project(counted, countedActuals, c);
        Tensor count = execute(countedProjection).get(countedProjection.selected());

        // Reverse carry: remaining count, floating cotangents, their presence, invariant sums.
        var initial = new ArrayList<Tensor>(); initial.add(count);
        for (int position : floating) initial.add(seeds.get(position) != null ? seeds.get(position) : zeroCotangent(inputs.get(position)));
        for (int position : floating) initial.add(bool(seeds.get(position) != null));
        for (int position : invariants) initial.add(zeroCotangent(inputs.get(position)));
        int channels = floating.size(), stateCount = initial.size();
        var all = new ArrayList<>(initial); all.addAll(inputs);
        List<Tensor> condition = formals(all), body = formals(all);
        Tensor remaining = body.getFirst(), target = remaining.sub(integer(1));
        List<Tensor> originals = body.subList(stateCount, body.size());

        // Recreate the simultaneous primal carries immediately before this reverse step.
        var replayInitial = new ArrayList<>(originals.subList(0, c)); replayInitial.add(integer(0));
        var replayInvariants = new ArrayList<>(originals.subList(c, originals.size())); replayInvariants.add(target);
        var replayAll = new ArrayList<>(replayInitial); replayAll.addAll(replayInvariants);
        List<Tensor> rc = formals(replayAll), rb = formals(replayAll);
        var replayValues = ClosedVjp.bind(loop.body(), originalInputs(rb.subList(0, rb.size() - 1), c));
        var replayNext = new ArrayList<Tensor>();
        for (Tensor output : loop.body().outputs()) replayNext.add(replayValues.get(output));
        replayNext.add(rb.get(c).add(integer(1)));
        List<Tensor> replay = While.apply(replayInitial, replayInvariants,
                new FunctionBody(rc, List.of(rc.get(c).lessThan(rc.getLast()))),
                new FunctionBody(rb, replayNext));
        var localInputs = new ArrayList<>(replay.subList(0, c)); localInputs.addAll(originals.subList(c, originals.size()));
        Tensor[] sums = new Tensor[inputs.size()];
        Tensor[] presence = new Tensor[c];
        for (int i = 0; i < channels; i++) {
            var actuals = new ArrayList<>(localInputs); actuals.add(body.get(1 + i));
            List<Tensor> yes = formals(actuals), no = formals(actuals);
            List<Tensor> contributions = ClosedVjp.reverse(loop.body(), loop.body().outputs().get(floating.get(i)),
                    yes.subList(0, inputs.size()), yes.getLast());
            var positions = new ArrayList<Integer>(); var values = new ArrayList<Tensor>(); var zeros = new ArrayList<Tensor>();
            for (int j = 0; j < contributions.size(); j++) if (contributions.get(j) != null) {
                positions.add(j); values.add(contributions.get(j)); zeros.add(zeroCotangent(no.get(j)));
            }
            if (positions.isEmpty()) continue;
            Tensor active = body.get(1 + channels + i);
            List<Tensor> guarded = ClosedVjp.conditional(active, actuals, FunctionBody.recomputing(yes, values), FunctionBody.recomputing(no, zeros));
            for (int j = 0; j < positions.size(); j++) {
                int position = positions.get(j); Tensor contribution = guarded.get(j);
                sums[position] = sums[position] == null ? contribution : sums[position].add(contribution);
                if (position < c) presence[position] = presence[position] == null ? active : presence[position].logicalOr(active);
            }
        }
        var next = new ArrayList<Tensor>(); next.add(target);
        for (int position : floating) next.add(sums[position] == null ? zeroCotangent(originals.get(position)) : sums[position]);
        for (int position : floating) next.add(presence[position] == null ? bool(false) : presence[position]);
        for (int i = 0; i < invariants.size(); i++) {
            int position = invariants.get(i); Tensor previous = body.get(1 + 2 * channels + i);
            next.add(sums[position] == null ? previous : previous.add(sums[position]));
        }
        List<Tensor> reverse = While.apply(initial, inputs,
                new FunctionBody(condition, List.of(condition.getFirst().greaterThan(integer(0)))),
                new FunctionBody(body, next));
        for (int i = 0; i < channels; i++) result[floating.get(i)] = ClosedProjection.values(List.of(reverse.get(1 + i))).getFirst();
        for (int i = 0; i < invariants.size(); i++) result[invariants.get(i)] = ClosedProjection.values(List.of(reverse.get(1 + 2 * channels + i))).getFirst();
        return Arrays.asList(result);
    }


    private record Projection(StructuredOperation.While loop, List<Tensor> inputs, List<Integer> positions, int selected) {}

    /** Project unused tuple slots before replay/AD, including the discrete condition closure. */
    private static Projection project(StructuredOperation.While loop, List<Tensor> inputs, int selected) {
        return project(loop, inputs, ClosedDependencies.primalLoop(loop, selected), selected);
    }

    private static Projection project(StructuredOperation.While loop, List<Tensor> inputs, BitSet required, int selected) {
        List<Integer> positions = required.stream().boxed().toList();
        if (positions.size() == inputs.size()) return new Projection(loop, inputs, positions, selected);
        List<Tensor> actuals = positions.stream().map(inputs::get).toList();
        List<Tensor> condition = formals(actuals), body = formals(actuals);
        var conditionBindings = new ArrayList<Tensor>(); var bodyBindings = new ArrayList<Tensor>();
        for (Tensor input : inputs) { conditionBindings.add(zero(input)); bodyBindings.add(zero(input)); }
        for (int i = 0; i < positions.size(); i++) {
            conditionBindings.set(positions.get(i), condition.get(i)); bodyBindings.set(positions.get(i), body.get(i));
        }
        Tensor predicate = ClosedProjection.bind(loop.condition(), conditionBindings, loop.condition().outputs()).getFirst();
        var roots = new ArrayList<Tensor>();
        for (int position : positions) if (position < loop.carryCount()) roots.add(loop.body().outputs().get(position));
        List<Tensor> outputs = ClosedProjection.bind(loop.body(), bodyBindings, roots);
        var operation = new StructuredOperation.While(new FunctionBody(condition, List.of(predicate)),
                new FunctionBody(body, outputs), outputs.size());
        return new Projection(operation, actuals, positions, positions.indexOf(selected));
    }

    private static List<Tensor> execute(Projection projection) {
        int c = projection.loop().carryCount();
        return While.apply(projection.inputs().subList(0, c), projection.inputs().subList(c, projection.inputs().size()),
                projection.loop().condition(), projection.loop().body());
    }

    private static List<Tensor> originalInputs(List<Tensor> counted, int c) {
        var result = new ArrayList<>(counted.subList(0, c)); result.addAll(counted.subList(c + 1, counted.size())); return result;
    }
    static List<Tensor> formals(List<Tensor> actuals) { return actuals.stream().map(t -> Tensor.input(t.descriptor())).toList(); }
    /** A zero with the operand's geometry (including any Scan row coordinate), not its numerical value. */
    static Tensor zeroCotangent(Tensor value) {
        return value.descriptor().shape().rank() == 0 ? zero(value)
                : Tensor.where(bool(false), value, zero(value.descriptor().withShape(Shape.scalar())));
    }

    static Tensor zero(Tensor value) { return zero(value.descriptor()); }
    static Tensor zero(TensorDescriptor descriptor) {
        var constant = Tensor.full(descriptor.shape(), ScalarValue.zero(descriptor.dataType()));
        var encoded = descriptor.encodedDataType().orElse(null);
        if (encoded != null) return new TensorProducer(new IndexOperation.EncodedCast(null, encoded, null,
                true, IndexOperation.CastRounding.NEAREST), List.of(constant)).output(0);
        var narrow = descriptor.narrowInteger().orElse(null);
        return narrow == null ? constant : new TensorProducer(new IndexOperation.NarrowIntegerCast(narrow), List.of(constant)).output(0);
    }
    static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    static Tensor bool(boolean value) { return Tensor.scalar(ScalarValue.bool(value)); }
    static Tensor choose(Tensor predicate, Tensor whenTrue, Tensor whenFalse) {
        var type = whenTrue.descriptor().dataType();
        if (type.isFloating() || whenTrue.descriptor().hasLogicalFormat()) return Tensor.where(predicate, whenTrue, whenFalse);
        if (type == io.github.pho001.synaptik.tensor.dtype.DataType.BOOL)
            return predicate.logicalAnd(whenTrue).logicalOr(predicate.logicalNot().logicalAnd(whenFalse));
        return predicate.cast(type).mul(whenTrue).add(predicate.logicalNot().cast(type).mul(whenFalse));
    }
}
