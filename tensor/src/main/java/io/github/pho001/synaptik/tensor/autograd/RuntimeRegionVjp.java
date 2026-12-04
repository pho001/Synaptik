package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals;
import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals.LoopSlot;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.Collection;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.function.IntPredicate;
import java.util.function.ToIntFunction;

import static io.github.pho001.synaptik.tensor.autograd.RuntimeAdjointGraph.elements;
import static io.github.pho001.synaptik.tensor.autograd.RuntimeAdjointGraph.floating;
import static io.github.pho001.synaptik.tensor.autograd.RuntimeAdjointGraph.identitySet;
import static io.github.pho001.synaptik.tensor.autograd.RuntimeAdjointGraph.integer;
import static io.github.pho001.synaptik.tensor.autograd.RuntimeLaneRules.full;
import static io.github.pho001.synaptik.tensor.autograd.RuntimeLaneRules.iota;

/** Closed reverse replay of runtime-shaped regions. No rectangular tape is needed for varying carries. */
final class RuntimeRegionVjp {
    private static final int FIRST_CARRY = 2;
    private RuntimeRegionVjp() {}

    static List<Tensor> loop(TensorProducer invocation, TensorProducer source,
                             Map<Tensor, Tensor> primal, Set<Tensor> active, Tensor[] incoming,
                             Tensor seeds, boolean scalar, IntFunction<Shape> runtimeShape) {
        var loop = (StructuredOperation.RuntimeLoop) invocation.operation();
        var body = loop.body();
        int carried = loop.carryCount(), firstCapture = FIRST_CARRY + carried;
        var used = new BitSet();
        var live = liveOutputs(body, carried, incoming, used);
        var slots = new ArrayList<Integer>();
        var requested = identitySet();
        for (int i = FIRST_CARRY; i < body.formals().size(); i++) {
            boolean enabled = i < firstCapture ? live.get(i - FIRST_CARRY) : used.get(i) && active.contains(source.inputs().get(i));
            if (enabled && floating(body.formals().get(i))) {
                requested.add(body.formals().get(i));
                slots.add(i);
            }
        }
        var result = new Tensor[source.inputs().size()];
        if (slots.isEmpty()) return Arrays.asList(result);
        var loopTape = loopTape(loop, slot -> incoming[slot] != null);
        var saved = loopTape.stream().map(LoopSlot::value).toList();
        var tape = new ArrayList<Tensor>();
        for (var slot : loopTape) for (int i = 0; i < slot.width(); i++) {
            var history = primal.get(source.output(slot.firstOutput() + i));
            if (history == null) throw new UnsupportedOperationException("Runtime loop tape slot was not retained: " + slot.firstOutput());
            tape.add(history);
        }

        var actuals = source.inputs().stream().map(primal::get).toList();
        var count = tape.isEmpty() ? executed(loop, source, primal, actuals, incoming)
                : loopTape.getFirst().packed() ? RuntimeShapeOps.extent(tape.get(1), 0).sub(integer(1))
                : RuntimeShapeOps.extent(tape.getFirst(), 0);
        var initialState = new ArrayList<Tensor>(slots.size() * 2);
        var state = new ArrayList<Tensor>(slots.size() * 2);
        var channel = new int[carried];
        Arrays.fill(channel, -1);
        for (int slot : slots) {
            int carry = slot - FIRST_CARRY;
            boolean recurrent = slot < firstCapture;
            Tensor seed = recurrent ? incoming[carry] : null;
            Tensor at = recurrent ? primal.get(source.output(carry)) : actuals.get(slot);
            if (recurrent) channel[carry] = state.size();
            var value = seed == null ? zero(at, seeds, runtimeShape) : seed;
            initialState.add(value);
            initialState.add(bool(seed != null));
            state.add(Tensor.input(value.descriptor().withShape(runtimeShape.apply(2))));
            state.add(Tensor.input(DataType.BOOL, Shape.scalar()));
        }
        var invariants = new ArrayList<>(actuals.subList(1, actuals.size()));
        int countSlot = invariants.size();
        invariants.add(count);
        int seedSlot = invariants.size();
        invariants.add(seeds);
        int firstHistory = invariants.size();
        invariants.addAll(tape);
        var histories = new ArrayList<History>();
        for (int i = carried; i < incoming.length; i++) if (incoming[i] != null) {
            int slot = invariants.size();
            invariants.add(incoming[i]);
            var history = primal.get(source.output(i));
            var shape = history.descriptor().shape();
            var width = RuntimeShapeOps.shape(history, 1, shape.isRanked() ? shape.rank() : Integer.MAX_VALUE).prod();
            invariants.add(width);
            histories.add(new History(i, slot));
        }
        var bound = formals(invariants);
        var iteration = Tensor.input(DataType.INT64, Shape.scalar());
        var keepGoing = Tensor.input(DataType.BOOL, Shape.scalar());
        var index = bound.get(countSlot).sub(integer(1)).sub(iteration);
        var seedCount = bound.get(seedSlot);
        var savedHistory = bound.subList(firstHistory, firstHistory + tape.size());
        var prior = replay(loop, index, bound.getFirst(), bound.subList(1, 1 + carried),
                bound.subList(1 + carried, countSlot), false, loopTape, savedHistory);
        var arguments = new ArrayList<Tensor>();
        arguments.add(index);
        arguments.add(prior.getLast());
        arguments.addAll(prior.subList(0, carried));
        arguments.addAll(bound.subList(1 + carried, countSlot));
        arguments.addAll(tapeRows(loopTape, savedHistory, index));

        var contributions = new IdentityHashMap<Tensor, Delta>();
        for (int i = 0; i < channel.length; i++) if (channel[i] >= 0) {
            int start = channel[i];
            accumulate(contributions, route(body, body.outputs().get(i + 1), arguments, saved, requested,
                    new Delta(state.get(start), state.get(start + 1)), seedCount, scalar, runtimeShape));
        }
        for (var history : histories) {
            var width = bound.get(history.invariant() + 1);
            var columns = iota(width.expandDims(0), runtimeShape.apply(1)).add(index.mul(width));
            var cotangent = bound.get(history.invariant()).gather(columns, 1);
            accumulate(contributions, route(body, body.outputs().get(history.output() + 1), arguments, saved, requested,
                    new Delta(cotangent, null), seedCount, scalar, runtimeShape));
        }

        var next = new ArrayList<Tensor>(state.size() + 1);
        next.add(keepGoing);
        for (int i = 0; i < slots.size(); i++) {
            int slot = slots.get(i);
            var delta = contributions.get(body.formals().get(slot));
            if (slot >= firstCapture)
                delta = combine(delta, new Delta(state.get(2 * i), state.get(2 * i + 1)));
            next.add(delta == null ? zero(arguments.get(slot), seedCount, runtimeShape) : delta.value());
            next.add(delta == null ? bool(false) : delta.present() == null ? bool(true) : delta.present());
        }
        var formals = new ArrayList<>(List.of(iteration, keepGoing));
        formals.addAll(state);
        formals.addAll(bound);
        var reverse = RuntimeControlOps.loop(count, bool(true), initialState, invariants,
                FunctionBody.recomputing(formals, next), true, false);
        for (int i = 0; i < slots.size(); i++) result[slots.get(i)] = reverse.get(2 * i);
        return Arrays.asList(result);
    }

    private static List<LoopSlot> loopTape(StructuredOperation.RuntimeLoop loop, IntPredicate seeded) {
        var outputs = loop.body().outputs();
        int carried = loop.carryCount(), firstEmission = 1 + carried;
        var emissions = new ArrayList<LoopSlot>();
        for (int i = firstEmission; i < outputs.size(); i++) emissions.add(new LoopSlot(outputs.get(i), i - 1, false));
        emissions.addAll(RuntimeRandomResiduals.loop(loop));
        var slots = new IdentityHashMap<Tensor, Integer>(emissions.size());
        for (int i = 0; i < emissions.size(); i++) slots.putIfAbsent(emissions.get(i).value(), i);
        // Prefix replay needs the condition and all next carries; only seeded emissions need a local pullback.
        var roots = new ArrayList<>(outputs.subList(0, firstEmission));
        for (int i = carried; i < outputs.size() - 1; i++) if (seeded.test(i)) roots.add(outputs.get(i + 1));
        var selected = savedEffects(roots, value -> slots.getOrDefault(value, -1),
                "Stochastic runtime loop must retain the forward values and dropout masks used by its adjoint");
        return selected.stream().mapToObj(emissions::get).toList();
    }

    private static List<Tensor> tapeRows(List<LoopSlot> selected, List<Tensor> fields, Tensor iteration) {
        if (selected.isEmpty()) return List.of();
        var rows = new ArrayList<Tensor>(selected.size());
        int first = 0;
        for (var slot : selected) {
            var data = fields.get(first);
            if (!slot.packed()) rows.add(data.gather(iteration, 0));
            else {
                var next = iteration.add(integer(1));
                var lanes = tapeSlice(data, fields.get(first + 1), iteration, next);
                var dimensions = tapeSlice(fields.get(first + 2), fields.get(first + 3), iteration, next);
                rows.add(RuntimeLaneRules.reshape(lanes, dimensions, slot.value().descriptor().shape()));
            }
            first += slot.width();
        }
        return rows;
    }

    private static Tensor tapeSlice(Tensor values, Tensor offsets, Tensor start, Tensor end) {
        return RuntimeShapeOps.slice(values, offsets.gather(start, 0).expandDims(0),
                offsets.gather(end, 0).expandDims(0), null, null);
    }

    /** Closure through time: a used previous carry makes its producer at the preceding step live. */
    private static BitSet liveOutputs(FunctionBody body, int carried, Tensor[] incoming, BitSet used) {
        var result = new BitSet(carried);
        var references = new IdentityHashMap<Tensor, Integer>();
        for (int i = FIRST_CARRY; i < body.formals().size(); i++) references.put(body.formals().get(i), i);
        var pending = new ArrayDeque<Tensor>();
        for (int i = 0; i < incoming.length; i++) if (incoming[i] != null) {
            if (i < carried) result.set(i);
            pending.push(body.outputs().get(i + 1));
        }
        var visited = identitySet();
        while (!pending.isEmpty()) {
            var value = pending.pop();
            if (!floating(value) || !visited.add(value)) continue;
            var index = references.get(value);
            if (index == null) value.provenance().ifPresent(p -> p.producer().inputs().forEach(pending::push));
            else {
                used.set(index);
                int carry = index - FIRST_CARRY;
                if (carry < carried && !result.get(carry)) {
                    result.set(carry);
                    pending.push(body.outputs().get(carry + 1));
                }
            }
        }
        return result;
    }

    private static Tensor executed(StructuredOperation.RuntimeLoop loop, TensorProducer source, Map<Tensor, Tensor> primal,
                                   List<Tensor> actuals, Tensor[] incoming) {
        if (loop.hasLimit() && !loop.usesCondition()) return actuals.getFirst().maximum(integer(0));
        for (int i = loop.carryCount(); i < incoming.length; i++) if (incoming[i] != null)
            return RuntimeLaneRules.dimensions(primal.get(source.output(i))).gather(integer(0), 0);
        return replay(loop, actuals.getFirst(), actuals.get(1), actuals.subList(FIRST_CARRY, FIRST_CARRY + loop.carryCount()),
                actuals.subList(FIRST_CARRY + loop.carryCount(), actuals.size()), true, List.of(), List.of()).getLast();
    }

    /** Strip emissions while replaying; retain just the executed count or previous body predicate. */
    private static List<Tensor> replay(StructuredOperation.RuntimeLoop loop, Tensor limit, Tensor condition,
                                       List<Tensor> initial, List<Tensor> captures, boolean count,
                                       List<LoopSlot> saved, List<Tensor> tape) {
        var body = loop.body();
        var extra = count ? integer(0) : condition;
        var kept = new ArrayList<>(body.outputs().subList(0, 1 + initial.size()));
        kept.add(count ? body.formals().getFirst().add(integer(1)) : body.outputs().getFirst());
        var formals = new ArrayList<>(formals(body.formals()));
        var histories = formals(tape);
        formals.addAll(histories);
        var bindings = bind(body.formals(), formals);
        var outputsAt = residuals(saved.stream().map(LoopSlot::value).toList(),
                tapeRows(saved, histories, formals.getFirst()), 0);
        var values = RuntimeAdjointGraph.evaluateRegion(RuntimeAdjointGraph.order(kept, bindings.keySet()), bindings, outputsAt);
        var outputs = kept.stream().map(values::get).toList();
        formals.add(FIRST_CARRY + initial.size(), Tensor.input(extra.descriptor()));
        var carries = new ArrayList<>(initial);
        carries.add(extra);
        List<Tensor> in = captures;
        if (!tape.isEmpty()) {
            in = new ArrayList<>(captures);
            in.addAll(tape);
        }
        return RuntimeControlOps.loop(limit, condition, carries, in, FunctionBody.recomputing(formals, outputs),
                !count || loop.hasLimit(), count && loop.usesCondition());
    }

    static List<Tensor> conditional(FunctionBody whenTrue, FunctionBody whenFalse, boolean automaticTape, TensorProducer source,
                                    Map<Tensor, Tensor> primal, Set<Tensor> active, int slot, Tensor incoming,
                                    Tensor seeds, boolean scalar, IntFunction<Shape> runtimeShape) {
        var selected = new ArrayList<Integer>();
        for (int i = 1; i < source.inputs().size(); i++) if (active.contains(source.inputs().get(i))) selected.add(i - 1);
        var result = new Tensor[source.inputs().size()];
        if (selected.isEmpty()) return Arrays.asList(result);
        var used = conditionalTape(whenTrue, whenFalse, automaticTape, slot);
        var residualSlots = used.selected();
        var args = new ArrayList<>(source.inputs().subList(1, source.inputs().size()).stream().map(primal::get).toList());
        for (int i = residualSlots.nextSetBit(0); i >= 0; i = residualSlots.nextSetBit(i + 1)) {
            var residual = primal.get(source.output(i));
            if (residual == null) throw new UnsupportedOperationException("Runtime conditional tape slot was not retained: " + i);
            args.add(residual);
        }
        args.add(incoming);
        args.add(seeds);
        var yes = branch(used.yes(), slot, args, selected, residualSlots, used.trueResiduals(), scalar, runtimeShape);
        var no = branch(used.no(), slot, args, selected, residualSlots, used.falseResiduals(), scalar, runtimeShape);
        var pulled = reverseConditional(primal.get(source.inputs().getFirst()), args, yes, no,
                source.inputs().size() - 1);
        for (int i = 0; i < selected.size(); i++) result[1 + selected.get(i)] = pulled.get(i);
        return Arrays.asList(result);
    }

    private static List<Tensor> reverseConditional(Tensor predicate, List<Tensor> args, FunctionBody yes, FunctionBody no,
                                                    int originalOperands) {
        var live = identitySet();
        live.addAll(yes.outputs());
        live.addAll(no.outputs());
        for (var producer : yes.producers()) live.addAll(producer.inputs());
        for (var producer : no.producers()) live.addAll(producer.inputs());
        var unused = new BitSet(originalOperands);
        for (int i = 0; i < originalOperands; i++) {
            // Non-fixed formals can still bind shape symbols used by local constructors.
            if (args.get(i).descriptor().shape().isFullyStatic()
                    && !live.contains(yes.formals().get(i)) && !live.contains(no.formals().get(i))) unused.set(i);
        }
        if (unused.isEmpty()) return RuntimeControlOps.conditional(predicate, args, yes, no);
        var operands = new ArrayList<Tensor>(args.size() - unused.cardinality());
        var trueFormals = new ArrayList<Tensor>(args.size() - unused.cardinality());
        var falseFormals = new ArrayList<Tensor>(args.size() - unused.cardinality());
        for (int i = 0; i < args.size(); i++) {
            if (unused.get(i)) continue;
            operands.add(args.get(i));
            trueFormals.add(yes.formals().get(i));
            falseFormals.add(no.formals().get(i));
        }
        return RuntimeControlOps.conditional(predicate, operands, FunctionBody.recomputing(trueFormals, yes.outputs()),
                FunctionBody.recomputing(falseFormals, no.outputs()));
    }

    private static ConditionalTape conditionalTape(FunctionBody whenTrue, FunctionBody whenFalse, boolean automaticTape, int slot) {
        var yesValues = automaticTape ? RuntimeRandomResiduals.conditional(whenTrue) : whenTrue.retainedValues();
        var noValues = automaticTape ? RuntimeRandomResiduals.conditional(whenFalse) : whenFalse.retainedValues();
        int first = whenTrue.outputs().size();
        var yes = new BranchTape(whenTrue, yesValues, first);
        var no = new BranchTape(whenFalse, noValues, first + yesValues.size());
        var missing = "Stochastic runtime conditional must retain the forward values and dropout masks used by its adjoint";
        return new ConditionalTape(yes, no, savedEffects(List.of(whenTrue.outputs().get(slot)), yes::slot, missing),
                savedEffects(List.of(whenFalse.outputs().get(slot)), no::slot, missing));
    }

    private record ConditionalTape(BranchTape yes, BranchTape no, BitSet trueResiduals, BitSet falseResiduals) {
        BitSet selected() {
            var slots = (BitSet) trueResiduals.clone();
            slots.or(falseResiduals);
            return slots;
        }
    }

    private static FunctionBody branch(BranchTape tape, int slot, List<Tensor> args, List<Integer> selected,
                                       BitSet residualSlots, BitSet used, boolean scalar, IntFunction<Shape> runtimeShape) {
        var body = tape.body();
        var formals = formals(args);
        var requested = identitySet();
        for (int index : selected) requested.add(body.formals().get(index));
        var outputsAt = new IdentityHashMap<Tensor, Tensor>(used.cardinality());
        int position = body.formals().size();
        for (int i = residualSlots.nextSetBit(0); i >= 0; i = residualSlots.nextSetBit(i + 1), position++) {
            if (!used.get(i)) continue;
            var value = tape.value(i);
            var captured = formals.get(position);
            // An automatic slot joins a real value with a scalar placeholder. Restore the
            // selected branch's own shape descriptor without evaluating the original producer.
            if (i >= body.outputs().size() && !captured.descriptor().equals(value.descriptor()))
                captured = RuntimeLaneRules.reshape(captured, RuntimeLaneRules.dimensions(captured), value.descriptor().shape());
            outputsAt.put(value, captured);
        }
        var values = RuntimeAdjointGraph.regionVjp(body.outputs().get(slot), bind(body.formals(), formals), outputsAt,
                requested, formals.get(formals.size() - 2), formals.getLast(), scalar, runtimeShape);
        var results = new ArrayList<Tensor>(selected.size());
        for (int index : selected) {
            var delta = values.get(body.formals().get(index));
            results.add(delta == null ? zero(formals.get(index), formals.getLast(), runtimeShape) : delta);
        }
        return FunctionBody.recomputing(formals, results);
    }

    private record BranchTape(FunctionBody body, List<Tensor> automatic, int firstAutomatic) {
        int slot(Tensor value) {
            int explicit = body.outputs().indexOf(value);
            if (explicit >= 0) return explicit;
            int hidden = automatic.indexOf(value);
            return hidden < 0 ? -1 : firstAutomatic + hidden;
        }

        Tensor value(int slot) {
            return slot < body.outputs().size() ? body.outputs().get(slot) : automatic.get(slot - firstAutomatic);
        }
    }

    /** When the recurrent seed is absent, do not evaluate its local pullback (even if it is singular). */
    private static Map<Tensor, Delta> route(FunctionBody body, Tensor root, List<Tensor> arguments, List<Tensor> saved,
                                            Set<Tensor> requested, Delta incoming, Tensor seeds, boolean scalar,
                                            IntFunction<Shape> runtimeShape) {
        var symbols = body.formals();
        var result = new IdentityHashMap<Tensor, Delta>();
        if (incoming.present() == null) {
            var outputsAt = residuals(saved, arguments, symbols.size());
            var vjp = RuntimeAdjointGraph.regionVjp(root, bind(symbols, arguments), outputsAt,
                    requested, incoming.value(), seeds, scalar, runtimeShape);
            for (var symbol : symbols) if (vjp.containsKey(symbol)) result.put(symbol, new Delta(vjp.get(symbol), null));
            return result;
        }
        var actuals = new ArrayList<>(arguments);
        actuals.add(incoming.value());
        actuals.add(seeds);
        var yes = formals(actuals);
        var outputsAt = residuals(saved, yes, symbols.size());
        var vjp = RuntimeAdjointGraph.regionVjp(root, bind(symbols, yes), outputsAt, requested, yes.get(yes.size() - 2),
                yes.getLast(), scalar, runtimeShape);
        if (vjp.isEmpty()) return result;
        var no = formals(actuals);
        var enabled = new ArrayList<Tensor>();
        var absent = new ArrayList<Tensor>();
        var activeSymbols = new ArrayList<Tensor>();
        for (int i = 0; i < symbols.size(); i++) {
            var symbol = symbols.get(i);
            var value = vjp.get(symbol);
            if (value == null) continue;
            activeSymbols.add(symbol);
            enabled.add(value);
            absent.add(zero(no.get(i), no.getLast(), runtimeShape));
        }
        var values = RuntimeControlOps.conditional(incoming.present(), actuals,
                FunctionBody.recomputing(yes, enabled), FunctionBody.recomputing(no, absent));
        for (int i = 0; i < activeSymbols.size(); i++) result.put(activeSymbols.get(i), new Delta(values.get(i), incoming.present()));
        return result;
    }

    private record History(int output, int invariant) {}
    // Null presence denotes statically present, not a numerical test on the seed itself.
    private record Delta(Tensor value, Tensor present) {}

    private static void accumulate(Map<Tensor, Delta> target, Map<Tensor, Delta> route) {
        route.forEach((key, delta) -> target.merge(key, delta, RuntimeRegionVjp::combine));
    }

    private static Delta combine(Delta a, Delta b) {
        if (a == null) return b;
        if (b == null) return a;
        var sum = a.value().add(b.value());
        if (a.present() == null)
            return new Delta(b.present() == null ? sum : Tensor.where(b.present(), sum, a.value()), null);
        if (b.present() == null) return new Delta(Tensor.where(a.present(), sum, b.value()), null);
        var active = Tensor.where(b.present(), sum, a.value());
        return new Delta(Tensor.where(a.present(), active, b.value()), a.present().logicalOr(b.present()));
    }

    /** Uses only retained results of this primal, never random rematerialization. */
    private static BitSet savedEffects(List<Tensor> roots, ToIntFunction<Tensor> slots, String missing) {
        var result = new BitSet();
        var seen = identitySet();
        var pending = new ArrayDeque<>(roots);
        var nested = new ArrayDeque<Tensor>();
        while (!pending.isEmpty()) {
            var value = pending.pop();
            var source = value.provenance().orElse(null);
            if (source == null || !seen.add(value)) continue;
            var producer = source.producer();
            pending.addAll(producer.inputs());
            if (RuntimeRandomResiduals.isSource(producer)) {
                save(result, slots, value, missing);
                if (source.outputIndex() == 0 && RuntimeRandomResiduals.hasMask(producer))
                    save(result, slots, producer.output(1), missing);
            } else if (producer.operation() instanceof StructuredOperation.RuntimeIf branch
                    && RuntimeRandomResiduals.isNestedRegion(producer)) {
                saveConditionalEffects(result, slots, missing, value, source.outputIndex(), producer,
                        branch.whenTrue(), branch.whenFalse(), true);
            } else if (producer.operation() instanceof StructuredOperation.If branch
                    && RuntimeRandomResiduals.isNestedRegion(producer)) {
                saveConditionalEffects(result, slots, missing, value, source.outputIndex(), producer,
                        branch.whenTrue(), branch.whenFalse(), false);
            } else if (producer.operation() instanceof StructuredOperation.RuntimeLoop loop
                    && RuntimeRandomResiduals.isNestedRegion(producer)) {
                save(result, slots, value, missing);
                // Unseeded carries may supply final extents for a present/absent cotangent.
                for (int i = 0; i < loop.carryCount(); i++) save(result, slots, producer.output(i), missing);
                for (var slot : loopTape(loop, i -> i == source.outputIndex()))
                    for (int i = 0; i < slot.width(); i++)
                        save(result, slots, producer.output(slot.firstOutput() + i), missing);
            } else {
                nestedOutputs(producer, nested);
                if (!nested.isEmpty()) {
                    requirePureReplay(nested);
                    nested.clear();
                }
            }
        }
        return result;
    }

    private static void saveConditionalEffects(BitSet result, ToIntFunction<Tensor> slots, String missing,
                                               Tensor value, int output, TensorProducer producer, FunctionBody yes,
                                               FunctionBody no, boolean automatic) {
        save(result, slots, producer.inputs().getFirst(), missing);
        save(result, slots, value, missing);
        if (output < yes.outputs().size()) {
            var selected = conditionalTape(yes, no, automatic, output).selected();
            for (int i = selected.nextSetBit(0); i >= 0; i = selected.nextSetBit(i + 1))
                save(result, slots, producer.output(i), missing);
        }
    }

    private static void save(BitSet result, ToIntFunction<Tensor> slots, Tensor value, String missing) {
        int index = slots.applyAsInt(value);
        if (index < 0) throw new UnsupportedOperationException(missing);
        result.set(index);
    }

    private static Map<Tensor, Tensor> residuals(List<Tensor> saved, List<Tensor> values, int position) {
        if (saved.isEmpty()) return Map.of();
        var result = new IdentityHashMap<Tensor, Tensor>(saved.size());
        for (var value : saved) result.put(value, values.get(position++));
        return result;
    }

    private static void requirePureReplay(Collection<Tensor> roots) {
        var seen = new IdentityHashMap<TensorProducer, Boolean>();
        var pending = new ArrayDeque<>(roots);
        while (!pending.isEmpty()) {
            var source = pending.pop().provenance().orElse(null);
            if (source == null || seen.put(source.producer(), true) != null) continue;
            var producer = source.producer();
            pending.addAll(producer.inputs());
            if (RuntimeRandomResiduals.isSource(producer))
                throw new UnsupportedOperationException("Cannot replay an effectful runtime autograd region");
            nestedOutputs(producer, pending);
        }
    }

    private static void nestedOutputs(TensorProducer producer, ArrayDeque<Tensor> pending) {
        switch (producer.operation()) {
            case StructuredOperation.RuntimeIf branch -> {
                pending.addAll(branch.whenTrue().outputs());
                pending.addAll(branch.whenFalse().outputs());
            }
            case StructuredOperation.If branch -> {
                pending.addAll(branch.whenTrue().outputs());
                pending.addAll(branch.whenFalse().outputs());
            }
            case StructuredOperation.RuntimeLoop loop -> pending.addAll(loop.body().outputs());
            case StructuredOperation.While loop -> {
                pending.addAll(loop.condition().outputs());
                pending.addAll(loop.body().outputs());
            }
            case StructuredOperation.Scan scan -> {
                pending.addAll(scan.body().nextCarry());
                pending.addAll(scan.body().emissions());
            }
            default -> { }
        }
    }

    private static Map<Tensor, Tensor> bind(List<Tensor> symbols, List<Tensor> values) {
        var result = new IdentityHashMap<Tensor, Tensor>(symbols.size());
        for (int i = 0; i < symbols.size(); i++) result.put(symbols.get(i), values.get(i));
        return result;
    }

    private static List<Tensor> formals(List<Tensor> actuals) {
        return actuals.stream().map(value -> Tensor.input(value.descriptor())).toList();
    }

    private static Tensor zero(Tensor value, Tensor seeds, IntFunction<Shape> runtimeShape) {
        return full(Tensor.stack(0, seeds, elements(value)), runtimeShape.apply(2), ScalarValue.zero(value.descriptor().dataType()));
    }

    private static Tensor bool(boolean value) { return Tensor.scalar(ScalarValue.bool(value)); }
}
