package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.*;
import java.util.stream.IntStream;
import static io.github.pho001.synaptik.tensor.autograd.WhileVjpRules.*;

/** Native expansion of saved scan activity and history ports into closed control flow. */
public final class ScanReplayVjp {
    private ScanReplayVjp() {}

    static List<Tensor> apply(StructuredOperation.Scan scan, List<Tensor> inputs,
                               List<Tensor> outputs, List<Tensor> seeds) {
        List<Tensor> formals = formals(inputs);
        int c = scan.body().carry().size();
        List<Tensor> expanded = expand(scan, formals, outputs.stream().map(Tensor::descriptor).toList(),
                IntStream.range(c, outputs.size()).toArray(), false);
        return transpose(inputs, formals, expanded, seeds);
    }

    /**
     * A shared parameter's cotangent can sum across rows inside a lexical While. Materialize
     * the mask before transposition so that sum is over already-masked operands, not a
     * shared-state dependency in the row-isolated Scan. Keep ordinary Scan for the time tape.
     */
    static List<Tensor> withExplicitMask(StructuredOperation.Scan scan, List<Tensor> inputs,
                                         List<Tensor> seeds, Map<Tensor, Scan.ValueSemantics> facts) {
        var template = scan.body();
        int c = template.carry().size(), s = template.step().size();
        var formals = formals(inputs);
        var time = formals.get(c);
        var lengths = formals.getLast();
        var extent = RuntimeShapeOps.extent(time, 0);
        var clock = Tensor.iota(Shape.ofDimensions(time.descriptor().shape().dimension(0)), 0, DataType.INT64)
                .add(RuntimeControlOps.scanLengthWitness(lengths, extent));
        var coordinates = Tensor.input(DataType.INT64, Shape.scalar());
        var prefixes = Tensor.input(lengths.descriptor());
        var active = coordinates.lessThan(prefixes);
        var bodyFormals = template.formals();
        var actuals = formals(bodyFormals);
        var roots = new ArrayList<>(template.nextCarry());
        roots.addAll(template.emissions());
        var values = ScopedRows.function(FunctionBody.recomputing(bodyFormals, roots), actuals,
                bodyFormals.stream().map(facts::get).toList(), active, false);
        var next = new ArrayList<Tensor>(c);
        for (int i = 0; i < c; i++) {
            var value = values.get(template.nextCarry().get(i));
            next.add(choose(ScopedRows.predicate(value, active, OptionalInt.of(0)), value, actuals.get(i)));
        }
        var emissions = template.emissions().stream().map(t -> ScopedRows.mask(values.get(t), active, facts.get(t).rowAxis())).toList();
        var steps = new ArrayList<>(actuals.subList(c, c + s));
        steps.add(coordinates);
        var invariants = new ArrayList<>(actuals.subList(c + s, actuals.size()));
        invariants.add(prefixes);
        var streams = new ArrayList<>(formals.subList(c, c + s));
        streams.add(clock);
        var plain = Scan.apply(formals.subList(0, c), streams, formals.subList(c + s, formals.size()),
                new ScanBody(actuals.subList(0, c), steps, invariants, next, emissions), scan.reverse());
        var expanded = new ArrayList<>(plain.finalCarry());
        expanded.addAll(plain.outputs());
        return transpose(inputs, formals, expanded, seeds);
    }

    static boolean hasSharedWhile(ScanBody body, Map<Tensor, Scan.ValueSemantics> facts, Dimension batch) {
        for (var producer : body.producers()) {
            if (!(producer.operation() instanceof StructuredOperation.If || producer.operation() instanceof StructuredOperation.While))
                continue;
            if (hasSharedWhile(producer.operation(), producer.inputs(), producer.inputs().stream().map(facts::get).toList(), batch))
                return true;
        }
        return false;
    }

    private static boolean hasSharedWhile(Operation operation, List<Tensor> inputs, List<Scan.ValueSemantics> facts, Dimension batch) {
        return switch (operation) {
            case StructuredOperation.While loop -> {
                var shared = new BitSet(inputs.size());
                for (int i = 0; i < inputs.size(); i++)
                    if (facts.get(i).rowAxis().isEmpty() && inputs.get(i).descriptor().dataType().isFloating()) shared.set(i);
                boolean reduces = false;
                for (int i = 0; i < loop.carryCount() && !shared.isEmpty(); i++)
                    if (facts.get(i).rowAxis().isPresent() && inputs.get(i).descriptor().dataType().isFloating()
                            && ClosedDependencies.loop(loop, i).intersects(shared)) { reduces = true; break; }
                yield reduces || hasSharedWhile(loop.body(), facts, batch);
            }
            case StructuredOperation.If branch ->
                    hasSharedWhile(branch.whenTrue(), facts.subList(1, facts.size()), batch)
                    || hasSharedWhile(branch.whenFalse(), facts.subList(1, facts.size()), batch);
            default -> false;
        };
    }

    private static boolean hasSharedWhile(FunctionBody body, List<Scan.ValueSemantics> inputs, Dimension batch) {
        var facts = new IdentityHashMap<Tensor, Scan.ValueSemantics>();
        for (int i = 0; i < inputs.size(); i++) facts.put(body.formals().get(i), inputs.get(i));
        for (var producer : body.producers()) {
            var operands = producer.inputs().stream().map(facts::get).toList();
            if (hasSharedWhile(producer.operation(), producer.inputs(), operands, batch)) return true;
            var results = ScanSemantics.ordinary(producer.operation(),
                    producer.inputs().stream().map(Tensor::descriptor).toList(), operands, producer.outputDescriptors(), batch);
            for (int i = 0; i < results.size(); i++) facts.put(producer.output(i), results.get(i));
        }
        return false;
    }

    private static List<Tensor> transpose(List<Tensor> inputs, List<Tensor> formals,
                                          List<Tensor> expanded, List<Tensor> seeds) {
        var roots = new ArrayList<Tensor>(); var liveSeeds = new ArrayList<Tensor>();
        for (int i = 0; i < expanded.size(); i++) if (seeds.get(i) != null) {
            roots.add(expanded.get(i)); liveSeeds.add(seeds.get(i));
        }
        var function = new FunctionBody(formals, roots);
        return ClosedVjp.reverse(function, function.outputs(), inputs, liveSeeds);
    }

    /**
     * Expands the Scan across a runtime loop boundary. Output descriptors follow the
     * Scan's carry, emission and saved history order. Returns the selected ports in
     * caller order and omits histories for unrequested private residuals.
     */
    public static List<Tensor> staged(StructuredOperation.Scan scan, List<Tensor> inputs,
                                      List<TensorDescriptor> outputs, List<Integer> selected) {
        int carries = scan.body().carry().size();
        var stored = new BitSet(outputs.size());
        stored.set(carries, carries + scan.body().emissions().size());
        for (int port : selected) if (port >= carries) stored.set(port);
        int[] historySlots = stored.stream().toArray();
        var values = expand(scan, inputs, outputs, historySlots, true);
        return selected.stream().map(port -> values.get(port < carries ? port
                : carries + Arrays.binarySearch(historySlots, port))).toList();
    }

    private static List<Tensor> expand(StructuredOperation.Scan scan, List<Tensor> inputs,
                                       List<TensorDescriptor> outputs, int[] historySlots, boolean staged) {
        ScanBody template = scan.body(); int c = template.carry().size(), s = template.step().size();
        int stored = c + historySlots.length;
        // A full traversal emits its tape directly instead of updating a loop-carried
        // history buffer on every host-dispatched step.
        boolean emitHistories = staged && !scan.lengthAware();
        Tensor time = RuntimeShapeOps.extent(inputs.get(c), 0);
        if (scan.lengthAware()) {
            var lengths = inputs.getLast();
            Tensor witness = RuntimeControlOps.scanLengthWitness(lengths, time);
            time = (staged ? lengths.max().maximum(integer(0)) : time).add(witness);
        }
        var initial = new ArrayList<Tensor>(); initial.add(integer(0)); initial.addAll(inputs.subList(0, c));
        if (!emitHistories) for (int slot : historySlots) initial.add(zero(outputs.get(slot)));
        ScanActivity activity = template.activity().orElse(null);
        if (activity != null) for (boolean present : activity.initialPresence())
            initial.add(scan.lengthAware() ? Tensor.full(inputs.getLast().descriptor().shape(), ScalarValue.bool(present)) : bool(present));
        int stateCount = initial.size();
        var invariantActuals = new ArrayList<Tensor>(1 + inputs.size() - c);
        invariantActuals.add(time);
        invariantActuals.addAll(inputs.subList(c, inputs.size()));
        var all = new ArrayList<>(initial); all.addAll(invariantActuals);
        List<Tensor> bf = formals(all);
        Tensor iteration = bf.getFirst();
        Tensor physical = scan.reverse() ? bf.get(stateCount).sub(integer(1)).sub(iteration) : iteration;
        Tensor active = scan.lengthAware() ? physical.lessThan(bf.getLast()) : bool(true);
        var values = new IdentityHashMap<Tensor, Tensor>();
        Map<Tensor, Scan.ValueSemantics> facts = scan.lengthAware()
                ? ScanSemantics.facts(scan, inputs.stream().map(Tensor::descriptor).toList()) : Map.of();
        for (int i = 0; i < c; i++) values.put(template.carry().get(i),
                scan.lengthAware() ? ScopedRows.mask(bf.get(1 + i), active, facts.get(template.carry().get(i)).rowAxis()) : bf.get(1 + i));
        for (int i = 0; i < s; i++) {
            Tensor value = bf.get(stateCount + 1 + i).gather(physical, 0);
            values.put(template.step().get(i), scan.lengthAware() ? ScopedRows.mask(value, active, facts.get(template.step().get(i)).rowAxis()) : value);
        }
        for (int i = 0; i < template.invariants().size(); i++) values.put(template.invariants().get(i), bf.get(stateCount + 1 + s + i));
        List<Tensor> presence = activity == null ? List.of() : bf.subList(1 + (emitHistories ? c : stored), stateCount);
        for (TensorProducer producer : template.producers()) {
            List<Tensor> operands = producer.inputs().stream().map(values::get).toList();
            Tensor eligible = activity == null ? active : scope(activity.operations().get(producer), activity, presence, active);
            ScanActivity.Merge merge = activity == null ? null : activity.merges().get(producer);
            List<Integer> accumulator = activity == null ? null : activity.accumulators().get(producer);
            if (merge != null) {
                Tensor left = scope(merge.left(), activity, presence, active), right = scope(merge.right(), activity, presence, active);
                eligible = left.logicalOr(right);
                OptionalInt axis = scan.lengthAware() ? facts.get(producer.output(0)).rowAxis() : OptionalInt.empty();
                operands = List.of(select(operands.get(0), left, axis, scan.lengthAware()), select(operands.get(1), right, axis, scan.lengthAware()));
            } else if (accumulator != null) eligible = scope(accumulator, activity, presence, active);
            List<Tensor> result = scan.lengthAware()
                    ? ScopedRows.operation(producer.operation(), operands,
                        producer.inputs().stream().map(facts::get).toList(), producer.outputDescriptors(),
                        producer.outputs().stream().map(facts::get).toList(), eligible, staged)
                    : staged ? ScopedRows.staged(producer.operation(), operands, activity == null ? null : eligible, producer.outputDescriptors())
                    : ScopedRows.guard(eligible, operands, f -> new TensorProducer(producer.operation(), f).outputs(), producer.outputDescriptors());
            if (accumulator != null) {
                Tensor predicate = scan.lengthAware() ? ScopedRows.predicate(result.getFirst(), eligible, facts.get(producer.output(0)).rowAxis()) : eligible;
                result = List.of(Tensor.where(predicate, result.getFirst(), operands.getFirst()));
            }
            for (int i = 0; i < producer.outputs().size(); i++) values.put(producer.output(i), result.get(i));
        }
        var next = new ArrayList<Tensor>(); next.add(iteration.add(integer(1)));
        for (int i = 0; i < c; i++) {
            Tensor value = values.get(template.nextCarry().get(i));
            if (activity != null && i < activity.channelCount()) {
                Tensor present = scope(activity.nextCarryScopes().get(i), activity, presence, active);
                value = select(value, present, scan.lengthAware() && i < scan.rowCarryCount() ? OptionalInt.of(0) : OptionalInt.empty(), scan.lengthAware());
            }
            if (scan.lengthAware()) {
                Tensor predicate = ScopedRows.predicate(value, active, i < scan.rowCarryCount() ? OptionalInt.of(0) : OptionalInt.empty());
                value = choose(predicate, value, bf.get(1 + i));
            }
            next.add(value);
        }
        int firstResidual = c + template.emissions().size();
        var emissions = new ArrayList<Tensor>(emitHistories ? historySlots.length : 0);
        for (int i = 0; i < historySlots.length; i++) {
            int slot = historySlots[i];
            Tensor original = slot < firstResidual ? template.emissions().get(slot - c)
                    : template.retainedValues().get(slot - firstResidual);
            Tensor value = values.get(original);
            if (scan.lengthAware()) value = select(value, active, facts.get(original).rowAxis(), true);
            if (emitHistories) emissions.add(value);
            else next.add(ScopedRows.update(bf.get(1 + c + i), value.expandDims(0), physical, 0));
        }
        if (activity != null) for (int i = 0; i < activity.channelCount(); i++) {
            Tensor present = scope(activity.nextCarryScopes().get(i), activity, presence, active);
            next.add(scan.lengthAware() ? choose(active, present, presence.get(i)) : present);
        }
        if (staged) {
            var formals = new ArrayList<Tensor>(bf.size() + 1);
            formals.add(iteration);
            formals.add(Tensor.input(bool(true).descriptor()));
            formals.addAll(bf.subList(1, bf.size()));
            next.set(0, bool(true)); // The runtime supplies the next physical iteration counter.
            next.addAll(emissions);
            var results = RuntimeControlOps.loop(time, bool(true), initial.subList(1, stateCount), invariantActuals,
                    FunctionBody.recomputing(formals, next), true, false);
            if (!emitHistories) return results.subList(0, stored);
            var published = new ArrayList<Tensor>(stored);
            published.addAll(results.subList(0, c));
            for (int i = 0; i < historySlots.length; i++) {
                var history = results.get(stateCount - 1 + i);
                Shape shape = outputs.get(historySlots[i]).shape();
                if (shape.isFullyStatic()) history = history.reshape(shape);
                else {
                    var extents = Tensor.concat(0, time.expandDims(0), RuntimeShapeOps.shape(history, 1, Integer.MAX_VALUE));
                    history = RuntimeShapeOps.reshape(history, extents, true, shape);
                }
                published.add(scan.reverse() ? history.flip(0) : history);
            }
            return published;
        }
        List<Tensor> cf = formals(all);
        return While.apply(initial, invariantActuals,
                new FunctionBody(cf, List.of(cf.getFirst().lessThan(cf.get(stateCount)))),
                new FunctionBody(bf, next)).subList(1, 1 + stored);
    }

    private static Tensor select(Tensor value, Tensor active, OptionalInt row, boolean rows) {
        return choose(rows ? ScopedRows.predicate(value, active, row) : active, value, zero(value));
    }
    private static Tensor scope(List<Integer> roots, ScanActivity activity, List<Tensor> presence, Tensor active) {
        if (roots == null) return active;
        Tensor result = Tensor.full(active.descriptor().shape(), ScalarValue.bool(false));
        for (int root : roots) result = result.logicalOr(root == activity.channelCount() ?
                Tensor.full(active.descriptor().shape(), ScalarValue.bool(activity.emissionSeed())) : presence.get(root));
        return result.logicalAnd(active);
    }
}
