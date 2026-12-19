package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StateCapture;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import io.github.pho001.synaptik.state.StateRole;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.OptionalInt;
import java.util.Set;
import java.util.function.Function;
import java.util.function.Supplier;

/** Fixed-shape random observations shared by loop and scan bodies and their conditional arms. */
final class RecordedLoopMasks {
    private static final ValueType.Tensor PREDICATE = new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, Shape.scalar()));
    private static final int MAX_REGION_DEPTH = 64;
    private static final int SHARED_REGION_EXPANSION = 8;

    private RecordedLoopMasks() {}

    static Loop recordConditionals(Loop loop, Function<String, ValueType> enclosing, Supplier<String> names) {
        var body = loop.body();
        if (!withinExpansionBudget(body)) return loop;
        var fresh = freshNames(localNames(body), names);
        var recorded = recordBody(body, false, false, enclosing, fresh);
        if (recorded == null || recorded.outputs().size() == body.outputs().size()) return loop;
        var publications = new ArrayList<>(loop.outputs());
        for (var tape : recorded.outputs().subList(body.outputs().size(), recorded.outputs().size())) {
            if (!stackable(tape)) return loop;
            publications.add(new Port(fresh.get(), StructuredOps.stackedHistoryType(tape.type())));
        }
        return new Loop(loop.tripCount(), loop.condition(), loop.initial(), recorded, publications);
    }

    private static If record(If branch, Port predicate, boolean batched, Function<String, ValueType> visible,
                             Supplier<String> fresh) {
        var yes = recordBody(branch.whenTrue(), true, batched, visible, fresh);
        var no = recordBody(branch.whenFalse(), true, batched, visible, fresh);
        if (yes == null || no == null) return null;
        int originals = branch.outputs().size();
        if (yes.outputs().size() == originals && no.outputs().size() == originals) return null;

        var yesSteps = new ArrayList<>(yes.steps());
        var noSteps = new ArrayList<>(no.steps());
        var yesOutputs = new ArrayList<>(yes.outputs());
        var noOutputs = new ArrayList<>(branch.whenFalse().outputs());
        var publications = new ArrayList<>(branch.outputs());
        // Each slot belongs to one arm. The inactive arm emits an inert value;
        // even an inner predicate is read only after the outer branch is selected.
        for (var tape : yes.outputs().subList(originals, yes.outputs().size())) {
            noOutputs.add(placeholder(tape, noSteps, fresh));
            publications.add(new Port(fresh.get(), tape.type()));
        }
        for (var tape : no.outputs().subList(originals, no.outputs().size())) {
            yesOutputs.add(placeholder(tape, yesSteps, fresh));
            noOutputs.add(tape);
            publications.add(new Port(fresh.get(), tape.type()));
        }
        return new If(predicate.name(), withOutputs(yes, yesSteps, yesOutputs),
                withOutputs(no, noSteps, noOutputs), publications);
    }

    static Block recordBody(Block body, boolean direct, boolean batched, Function<String, ValueType> enclosing,
                            Supplier<String> fresh) {
        var steps = new ArrayList<Step>(body.steps().size());
        var observations = new ArrayList<>(body.outputs());
        var locals = new HashMap<String, ValueType>();
        body.inputs().forEach(port -> locals.put(port.name(), port.type()));
        Function<String, ValueType> visible = name -> {
            var local = locals.get(name);
            return local == null ? enclosing.apply(name) : local;
        };
        for (var step : body.steps()) {
            Step recorded;
            if (!StructuredOps.hasRandomUpdates(step)) {
                if (StructuredAdjoints.containsDraw(step)) return null;
                recorded = step;
            } else {
                switch (unannotated(step)) {
                    case If branch -> {
                        var predicate = bind(new Port(branch.condition(), PREDICATE), steps, fresh);
                        recorded = record(branch, predicate, batched, visible, fresh);
                        observations.add(predicate);
                    }
                    case Scan scan when !batched -> recorded = RecordedScanMasks.recordNested(scan, visible, fresh);
                    case Kernel kernel when direct -> recorded = record(kernel, batched, fresh);
                    default -> { return null; }
                }
                if (recorded == null) return null;
                observations.addAll(recorded.outputs().subList(step.outputs().size(), recorded.outputs().size()));
                recorded = replace(step, recorded);
            }
            steps.add(recorded);
            step.outputs().forEach(port -> locals.put(port.name(), port.type()));
        }
        return withOutputs(body, steps, observations);
    }

    static boolean stackable(Port observation) {
        return observation.type() instanceof ValueType.Tensor tensor && tensor.descriptor().shape().isFullyStatic()
                && tensor.descriptor().shape().rank() < 32;
    }

    private static Kernel record(Kernel kernel, boolean samples, Supplier<String> fresh) {
        var stateful = kernel.graph();
        var captured = stateful.graph();
        var graph = captured.graph();
        int originals = kernel.outputs().size();
        if (!kernel.dimensions().isEmpty() || !captured.gradients().isEmpty()
                || captured.forwardOutputs().size() != originals + 1) return null;
        int update = -1;
        for (int i = 0; i < stateful.bindings().size(); i++) {
            var binding = stateful.bindings().get(i);
            if (stateful.schema().entries().get(i).role() == StateRole.RNG) {
                if (update >= 0 || binding.updateIndex().orElse(-1) != originals) return null;
                update = i;
            } else if (binding.updateIndex().isPresent()) return null;
        }
        if (update < 0) return null;
        var values = new ArrayList<ValueId>();
        var ports = new ArrayList<Port>();
        var cursors = new HashSet<ValueId>();
        cursors.add(graph.inputs().get(stateful.bindings().get(update).inputIndex()));
        for (var node : graph.nodes()) {
            if (!(node.operation() instanceof GraphOperation.Primitive primitive)) return null;
            int slot = observationSlot(primitive);
            if (slot >= 0) {
                if (slot == 0 && !samples) return null;
                var operands = node.inputs();
                if (!cursors.contains(operands.getLast()) || operands.subList(0, operands.size() - 1).stream().anyMatch(cursors::contains))
                    return null;
                var value = node.outputs().get(slot);
                var descriptor = graph.value(value).descriptor();
                if (!descriptor.shape().isFullyStatic() || descriptor.shape().rank() >= 32) return null;
                var port = new Port(fresh.get(), new ValueType.Tensor(descriptor));
                ports.add(port);
                values.add(value);
                cursors.add(node.outputs().getLast());
            } else if (node.inputs().stream().anyMatch(cursors::contains)
                    || primitive.operation() instanceof StructuredOperation.Dropout) return null;
        }
        var successor = captured.forwardOutputs().getLast();
        if (ports.isEmpty() || !cursors.contains(successor)
                || captured.forwardOutputs().subList(0, originals).stream().anyMatch(cursors::contains)) return null;
        return publishObservations(kernel, update, ports, values);
    }

    private static int observationSlot(GraphOperation.Primitive primitive) {
        return switch (primitive.operation()) {
            case StructuredOperation.DropoutWithMode ignored -> 1;
            case StructuredOperation.RandomDraw _, StructuredOperation.RandomUniform _, StructuredOperation.RandomNormal _ -> 0;
            default -> -1;
        };
    }

    private static Kernel publishObservations(Kernel kernel, int update, List<Port> observations, List<ValueId> observed) {
        var stateful = kernel.graph();
        var captured = stateful.graph();
        int originals = kernel.outputs().size();
        var ports = new ArrayList<>(kernel.outputs());
        ports.addAll(observations);
        var values = new ArrayList<>(captured.forwardOutputs().subList(0, originals));
        values.addAll(observed);
        values.add(captured.forwardOutputs().getLast());
        var graph = captured.graph();
        var outputGraph = new Graph(graph.values(), graph.nodes(), graph.inputs(), values.stream().distinct().toList());
        var bindings = new ArrayList<>(stateful.bindings());
        bindings.set(update, new StateBinding(bindings.get(update).inputIndex(), OptionalInt.of(ports.size())));
        return new Kernel(kernel.inputs(), ports, new StatefulGraph(new CapturedGraph(outputGraph, values, List.of()),
                stateful.schema(), bindings, ports.size()), kernel.dimensions(), kernel.stateNames());
    }

    static Loop retain(Loop original, Loop observed, Set<String> names) {
        if (original == observed || names.isEmpty()) return original;
        int originals = original.outputs().size();
        var outputs = new ArrayList<>(original.outputs());
        var body = observed.body();
        var emissions = new ArrayList<>(original.body().outputs());
        for (int i = originals; i < observed.outputs().size(); i++) {
            var port = observed.outputs().get(i);
            if (!names.contains(port.name())) continue;
            outputs.add(port);
            emissions.add(body.outputs().get(i + 1));
        }
        if (outputs.size() == originals) return original;
        if (outputs.size() == observed.outputs().size()) return observed;
        return new Loop(original.tripCount(), original.condition(), original.initial(),
                retainBody(original.body(), body, emissions), outputs);
    }

    private static If retain(If original, If observed, Step binding, Set<String> live, List<Step> steps) {
        boolean predicate = live.contains(observed.condition());
        if (predicate) steps.add(binding);
        int originals = original.outputs().size();
        var slots = new ArrayList<Integer>();
        for (int i = 0; i < observed.outputs().size(); i++)
            if (i < originals || live.contains(observed.outputs().get(i).name())) slots.add(i);
        if (!predicate && slots.size() == originals) return original;
        if (predicate && slots.size() == observed.outputs().size()) return observed;
        return new If(predicate ? observed.condition() : original.condition(),
                retainArm(original.whenTrue(), observed.whenTrue(), slots),
                retainArm(original.whenFalse(), observed.whenFalse(), slots),
                slots.stream().map(observed.outputs()::get).toList());
    }

    private static Block retainArm(Block original, Block observed, List<Integer> slots) {
        return retainBody(original, observed, slots.stream().map(observed.outputs()::get).toList());
    }

    static Block retainBody(Block original, Block observed, List<Port> outputs) {
        var live = new HashSet<String>();
        outputs.forEach(port -> live.add(port.name()));
        var steps = new ArrayList<Step>(observed.steps().size());
        int cursor = 0;
        for (var step : original.steps()) {
            var next = observed.steps().get(cursor++);
            if (next == step) {
                steps.add(step);
            } else if (unannotated(step) instanceof If branch) {
                // Recording inserts a predicate binding just before the modified conditional.
                var modified = (If) unannotated(observed.steps().get(cursor++));
                steps.add(replace(step, retain(branch, modified, next, live, steps)));
            } else if (unannotated(step) instanceof Scan scan) {
                steps.add(replace(step, RecordedScanMasks.retain(scan, (Scan) unannotated(next), live)));
            } else {
                steps.add(replace(step, retain((Kernel) unannotated(step), (Kernel) unannotated(next), live)));
            }
        }
        // Inactive placeholders are appended and only publish one observation each.
        for (; cursor < observed.steps().size(); cursor++) {
            var step = observed.steps().get(cursor);
            if (live.contains(step.outputs().getFirst().name())) steps.add(step);
        }
        return withOutputs(observed, steps, outputs);
    }

    private static Kernel retain(Kernel original, Kernel observed, Set<String> live) {
        var observations = new ArrayList<Port>();
        var values = new ArrayList<ValueId>();
        for (int i = original.outputs().size(); i < observed.outputs().size(); i++) {
            var port = observed.outputs().get(i);
            if (!live.contains(port.name())) continue;
            observations.add(port);
            values.add(observed.graph().graph().forwardOutputs().get(i));
        }
        if (observations.isEmpty()) return original;
        if (observations.size() == observed.outputs().size() - original.outputs().size()) return observed;
        var bindings = original.graph().bindings();
        for (int i = 0; i < bindings.size(); i++)
            if (bindings.get(i).updateIndex().isPresent()) return publishObservations(original, i, observations, values);
        throw new IllegalStateException("Recorded observation producer has no RNG update");
    }

    private static Port bind(Port value, List<Step> steps, Supplier<String> fresh) {
        var binding = StructuredOps.kernel(List.of(value), List.of(fresh.get()), args -> List.of(args.getFirst()));
        steps.add(binding);
        return binding.outputs().getFirst();
    }

    private static Port placeholder(Port observation, List<Step> steps, Supplier<String> fresh) {
        var descriptor = ((ValueType.Tensor) observation.type()).descriptor();
        var zero = StructuredOps.kernel(List.of(), List.of(fresh.get()),
                ignored -> List.of(Tensor.full(descriptor.shape(), ScalarValue.zero(descriptor.dataType()))));
        steps.add(zero);
        return zero.outputs().getFirst();
    }

    static Block withOutputs(Block original, List<Step> steps, List<Port> outputs) {
        return new Block(original.inputs(), steps, outputs, original.description(), original.quantization());
    }

    static boolean withinExpansionBudget(Block root) {
        // Guard recursive record, retain and replay walks before creating any observations.
        // Slots are assigned by lexical occurrence, so shared subtrees also need a size cap.
        var seen = Collections.newSetFromMap(new IdentityHashMap<Block, Boolean>());
        var compact = measureRegions(root, seen, Long.MAX_VALUE);
        return compact != null && (!compact.shared()
                || measureRegions(root, null, compact.size() * SHARED_REGION_EXPANSION) != null);
    }

    private record RegionSize(long size, boolean shared) {}

    private static RegionSize measureRegions(Block root, Set<Block> distinct, long budget) {
        var pending = new ArrayDeque<Block>();
        pending.addLast(root);
        long size = 0;
        boolean shared = false;
        // Walk by lexical depth. When a block is shared, the second pass checks
        // every occurrence including paths deeper than the first visit.
        for (int depth = 0; !pending.isEmpty(); depth++) {
            if (depth > MAX_REGION_DEPTH) return null;
            for (int width = pending.size(); width > 0; width--) {
                var block = pending.removeFirst();
                if (distinct != null && !distinct.add(block)) {
                    shared = true;
                    continue;
                }
                size += 1L + block.steps().size();
                if (size > budget) return null;
                for (var step : block.steps()) appendRegions(step, pending);
            }
        }
        return new RegionSize(size, shared);
    }

    private static void appendRegions(Step step, ArrayDeque<Block> pending) {
        switch (unannotated(step)) {
            case If branch -> {
                pending.addLast(branch.whenTrue());
                pending.addLast(branch.whenFalse());
            }
            case Loop loop -> pending.addLast(loop.body());
            case Scan scan -> pending.addLast(scan.body());
            case StructuredGraph.SequenceMap map -> pending.addLast(map.body());
            default -> {}
        }
    }

    static Set<String> localNames(Block body) {
        var used = new HashSet<String>();
        var pending = new ArrayDeque<Block>();
        var seen = Collections.newSetFromMap(new IdentityHashMap<Block, Boolean>());
        pending.addLast(body);
        while (!pending.isEmpty()) {
            var block = pending.removeLast();
            if (!seen.add(block)) continue;
            block.inputs().forEach(port -> used.add(port.name()));
            for (var step : block.steps()) {
                step.outputs().forEach(port -> used.add(port.name()));
                appendRegions(step, pending);
            }
        }
        return used;
    }

    static Supplier<String> freshNames(Set<String> used, Supplier<String> names) {
        return () -> {
            String name;
            do { name = names.get(); } while (!used.add(name));
            return name;
        };
    }

    record Frozen(Block block, PackedReplaySlice.Replay replay) {}

    static Frozen freeze(Block objective, Supplier<String> fresh) {
        // The result-cone projection also walks lexical occurrences, including
        // in unreplayed steps. Check the whole objective, not only its tapes.
        if (!withinExpansionBudget(objective)) return null;
        var inputs = new LinkedHashMap<String, Port>();
        objective.inputs().forEach(port -> inputs.put(port.name(), port));
        var steps = new ArrayList<Step>(objective.steps().size());
        var replay = new PackedReplaySlice.Replay(Collections.newSetFromMap(new IdentityHashMap<Kernel, Boolean>()),
                new IdentityHashMap<>());
        for (var step : objective.steps()) {
            if (StructuredOps.hasRandomUpdates(step)) {
                switch (unannotated(step)) {
                    case Loop loop -> {
                        var prelude = new ArrayList<Step>();
                        var frozen = freeze(loop, inputs, prelude, replay, fresh);
                        if (frozen != null) {
                            steps.addAll(prelude);
                            steps.add(frozen);
                            continue;
                        }
                    }
                    case Scan scan -> {
                        var frozen = RecordedScanMasks.freeze(scan, inputs, replay, fresh);
                        if (frozen != null) {
                            steps.add(frozen);
                            continue;
                        }
                    }
                    default -> {}
                }
            }
            // Unreplayed effects may disappear from the result cone. Never execute one in the adjoint.
            steps.add(step);
        }
        return inputs.size() == objective.inputs().size() ? null
                : new Frozen(new Block(List.copyOf(inputs.values()), steps, objective.outputs()), replay);
    }

    private static final class Histories {
        final Set<String> consumed = new HashSet<>();
        final Set<String> locals;
        final List<Step> prelude;
        final Supplier<String> fresh;
        final Map<String, Port> outerBindings = new HashMap<>();

        Histories(Set<String> locals, List<Step> prelude, Supplier<String> fresh) {
            this.locals = locals;
            this.prelude = prelude;
            this.fresh = fresh;
        }

        Port read(Port history) {
            consumed.add(history.name());
            return locals.contains(history.name())
                    ? outerBindings.computeIfAbsent(history.name(), _ -> bind(history, prelude, fresh))
                    : history;
        }
    }

    private static Loop freeze(Loop loop, Map<String, Port> inputs, List<Step> prelude,
                               PackedReplaySlice.Replay replay, Supplier<String> names) {
        var body = loop.body();
        var iteration = body.inputs().getFirst();
        var localNames = localNames(body);
        var fresh = freshNames(localNames, names);
        var histories = new Histories(localNames, prelude, fresh);
        int carry = loop.initial().size();
        var available = new HashMap<String, Port>();
        for (int i = carry; i < loop.outputs().size(); i++) {
            var history = loop.outputs().get(i);
            // An independent public coordinate cannot supply the private recurrence.
            if (!inputs.containsKey(history.name()))
                available.merge(body.outputs().get(i + 1).name(), history, RecordedLoopMasks::rankedHistory);
        }
        var steps = new ArrayList<Step>(body.steps().size());
        // Nested arms can have local names matching the loop's iteration formal.
        var index = body.steps().stream().anyMatch(step -> unannotated(step) instanceof If && StructuredOps.hasRandomUpdates(step))
                ? bind(iteration, steps, fresh) : iteration;
        if (!freezeBody(body, available, replay, steps, new Rows(1,
                (history, _, at) -> gather(histories.read(history), index, at, fresh)), fresh)) return null;
        var consumed = histories.consumed;
        if (consumed.isEmpty()) return null;
        var history = loop.outputs().stream().filter(port -> consumed.contains(port.name())).findFirst().orElseThrow();
        var tripCount = StructuredOps.kernel(List.of(history), List.of(fresh.get()),
                args -> List.of(RuntimeShapeOps.shape(args.getFirst(), 0, 1).squeeze(0)));
        prelude.add(tripCount);
        var publications = new ArrayList<Port>(loop.outputs().size() - consumed.size());
        var emissions = new ArrayList<Port>(publications.size() + 1);
        // Replay exactly the number of executed steps. If the condition could
        // stop the loop, it was true on entry to every executed iteration.
        // Otherwise the condition is still passed to the next body as data.
        emissions.add(loop.condition().isPresent() ? body.inputs().get(1) : body.outputs().getFirst());
        for (int i = 0; i < loop.outputs().size(); i++) {
            var published = loop.outputs().get(i);
            if (consumed.contains(published.name())) inputs.put(published.name(), published);
            else {
                publications.add(published);
                emissions.add(body.outputs().get(i + 1));
            }
        }
        return new Loop(Optional.of(tripCount.outputs().getFirst().name()), Optional.empty(), loop.initial(),
                withOutputs(body, steps, emissions), publications);
    }

    @FunctionalInterface
    interface ObservationRow {
        Port read(Port history, TensorDescriptor descriptor, List<Step> at);
    }

    record Rows(int axes, ObservationRow read) {
        Port read(Port history, TensorDescriptor descriptor, List<Step> at) {
            return read.read(history, descriptor, at);
        }
    }

    private static If freeze(If branch, Map<String, Port> available, PackedReplaySlice.Replay replay,
                             List<Step> steps, Rows rows, Supplier<String> fresh) {
        var predicate = available.get(branch.condition());
        if (predicate == null) return null;
        var selected = rows.read(predicate, PREDICATE.descriptor(), steps);
        if (selected == null) return null;
        var yes = freezeArm(branch.whenTrue(), branch.outputs(), available, replay, rows, fresh);
        var no = freezeArm(branch.whenFalse(), branch.outputs(), available, replay, rows, fresh);
        if (yes == null || no == null) return null;
        // Other instructions in this iteration may still consume the branch's
        // original results, including the mask. Only stacked observations are cut.
        return new If(selected.name(), yes, no, branch.outputs());
    }

    private static Block freezeArm(Block arm, List<Port> publications, Map<String, Port> available,
                                   PackedReplaySlice.Replay replay, Rows rows, Supplier<String> fresh) {
        var observations = new HashMap<String, Port>();
        for (int i = 0; i < publications.size(); i++) {
            var history = available.get(publications.get(i).name());
            if (history != null) observations.merge(arm.outputs().get(i).name(), history, RecordedLoopMasks::rankedHistory);
        }
        var steps = new ArrayList<Step>(arm.steps().size());
        return freezeBody(arm, observations, replay, steps, rows, fresh) ? withOutputs(arm, steps, arm.outputs()) : null;
    }

    static boolean freezeBody(Block body, Map<String, Port> available, PackedReplaySlice.Replay replay, List<Step> steps,
                              Rows rows, Supplier<String> fresh) {
        var definitions = new HashMap<String, Integer>();
        for (int i = 0; i < body.steps().size(); i++)
            for (var port : body.steps().get(i).outputs()) definitions.put(port.name(), i);
        for (int i = 0; i < body.steps().size(); i++) {
            var step = body.steps().get(i);
            if (!StructuredOps.hasRandomUpdates(step)) {
                if (StructuredAdjoints.containsDraw(step)) return false;
                steps.add(step);
                continue;
            }
            Step frozen = switch (unannotated(step)) {
                // Observations are resolved at body exit, not at this branch's entry.
                case If branch -> definitions.getOrDefault(branch.condition(), -1) < i
                        ? freeze(branch, available, replay, steps, rows, fresh) : null;
                case Scan scan when rows.axes() == 1 && !scan.batched() && scan.lengths().isEmpty() ->
                        RecordedScanMasks.freezeNested(scan, available, replay, rows, steps, fresh);
                case Kernel kernel -> freeze(kernel, available, replay.kernels(), rows, steps);
                default -> null;
            };
            if (frozen == null) return false;
            steps.add(frozen);
        }
        return true;
    }

    static Port rankedHistory(Port first, Port second) {
        if (first.type() instanceof ValueType.Tensor a && second.type() instanceof ValueType.Tensor b
                && !a.descriptor().shape().isRanked() && b.descriptor().shape().isRanked()) return second;
        return first;
    }

    static boolean exactRows(Port history, TensorDescriptor member, int axes) {
        if (!(history.type() instanceof ValueType.Tensor tensor)) return false;
        var descriptor = tensor.descriptor();
        var shape = descriptor.shape();
        var row = member.shape();
        return shape.isRanked() && row.isRanked() && shape.rank() == row.rank() + axes
                && descriptor.hasSameElementType(member)
                && shape.dimensions().subList(axes, shape.rank()).equals(row.dimensions());
    }

    private static Port gather(Port history, Port iteration, List<Step> steps, Supplier<String> fresh) {
        var row = StructuredOps.kernel(List.of(history, iteration), List.of(fresh.get()),
                args -> List.of(args.getFirst().gather(args.getLast(), 0)));
        steps.add(row);
        return row.outputs().getFirst();
    }

    private static Kernel freeze(Kernel kernel, Map<String, Port> available, Set<Kernel> replayed, Rows rows,
                                 List<Step> steps) {
        var stateful = kernel.graph();
        var captured = stateful.graph();
        var graph = captured.graph();
        if (!kernel.dimensions().isEmpty() || !captured.gradients().isEmpty()
                || captured.forwardOutputs().size() != kernel.outputs().size() + 1) return null;
        var cursor = new HashSet<ValueId>();
        ValueId successor = null;
        var arguments = new ArrayList<Tensor>(graph.inputs().size());
        var formals = new ArrayList<Tensor>(graph.inputs().size());
        for (var id : graph.inputs()) {
            var formal = Tensor.input(graph.value(id).descriptor());
            arguments.add(formal);
            formals.add(formal);
        }
        var entries = new ArrayList<StateEntry>();
        var buffers = new HashMap<String, Tensor>();
        var links = new HashMap<String, String>();
        for (int i = 0; i < stateful.bindings().size(); i++) {
            var binding = stateful.bindings().get(i);
            var entry = stateful.schema().entries().get(i);
            var formal = arguments.get(binding.inputIndex());
            if (entry.role() == StateRole.RNG) {
                if (successor != null || binding.updateIndex().orElse(-1) != kernel.outputs().size()) return null;
                cursor.add(graph.inputs().get(binding.inputIndex()));
                successor = captured.forwardOutputs().getLast();
                formals.remove(formal);
            } else {
                if (binding.updateIndex().isPresent()) return null;
                entries.add(entry);
                buffers.put(entry.name(), formal);
                links.put(entry.name(), kernel.stateNames().get(entry.name()));
            }
        }
        if (successor == null) return null;
        // A named publication can be the observation itself or a contiguous alias of it.
        var aliases = new HashMap<ValueId, ValueId>();
        var histories = new HashMap<ValueId, Port>();
        for (var node : graph.nodes()) if (node.operation() instanceof GraphOperation.Primitive primitive
                && primitive.operation() instanceof IndexOperation.Contiguous) {
            var input = node.inputs().getFirst();
            aliases.put(node.outputs().getFirst(), aliases.getOrDefault(input, input));
        }
        for (int i = 0; i < kernel.outputs().size(); i++) {
            var history = available.get(kernel.outputs().get(i).name());
            if (history == null) continue;
            var value = captured.forwardOutputs().get(i);
            var observation = aliases.getOrDefault(value, value);
            var descriptor = graph.value(observation).descriptor();
            histories.merge(observation, history, (first, second) ->
                    !exactRows(first, descriptor, rows.axes()) && exactRows(second, descriptor, rows.axes()) ? second : first);
        }
        var saved = new HashMap<ValueId, Tensor>();
        var names = new ArrayList<>(kernel.inputs());
        for (var node : graph.nodes()) {
            if (!(node.operation() instanceof GraphOperation.Primitive primitive)) return null;
            var operands = node.inputs();
            int slot = observationSlot(primitive);
            if (slot >= 0) {
                if (!cursor.contains(operands.getLast()) || operands.subList(0, operands.size() - 1).stream().anyMatch(cursor::contains))
                    return null;
                var value = node.outputs().get(slot);
                var history = histories.get(value);
                if (history == null) return null;
                var row = rows.read(history, graph.value(value).descriptor(), steps);
                if (row == null) return null;
                var observation = Tensor.input(((ValueType.Tensor) row.type()).descriptor());
                formals.add(observation);
                names.add(row.name());
                saved.put(value, observation);
                cursor.add(node.outputs().getLast());
            } else if (operands.stream().anyMatch(cursor::contains) || primitive.operation() instanceof StructuredOperation.Dropout) return null;
        }
        var publications = captured.forwardOutputs().subList(0, kernel.outputs().size());
        if (saved.isEmpty() || !cursor.contains(successor) || publications.stream().anyMatch(cursor::contains)) return null;
        var values = DenseRowReplay.evaluate(graph, arguments, (node, args) -> {
            if (!(node.operation() instanceof GraphOperation.Primitive primitive)) return null;
            int slot = observationSlot(primitive);
            if (slot < 0) return null;
            var observation = saved.get(node.outputs().get(slot));
            if (slot == 0) return List.of(observation, args.getLast());
            // With its mask fixed, dropout is a diagonal linear map; the same
            // native scaling applies to its primal data and to its cotangent.
            return List.of(RandomOps.dropoutPullback(args.getFirst(), observation, fixedRatio(args.get(1)), args.get(2)),
                    observation, args.getLast());
        });
        var outputs = publications.stream().map(id -> values[id.value()]).toList();
        var replay = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(formals),
                new StateSchema(entries), buffers, Map.of());
        var frozen = new Kernel(names, kernel.outputs(), replay, Map.of(), links);
        replayed.add(frozen);
        return frozen;
    }

    private static Tensor fixedRatio(Tensor ratio) {
        // Preserve the scalar's exact bits. The dropout VJP has no edge to the ratio.
        var floating = ratio.descriptor();
        var type = floating.dataType();
        if (type == DataType.FLOAT32 || type == DataType.FLOAT64) {
            var word = type == DataType.FLOAT32 ? DataType.INT32 : DataType.INT64;
            var bits = new TensorProducer(new ElementwiseOperation.BitCast(word), List.of(ratio)).output(0);
            return new TensorProducer(new ElementwiseOperation.BitCast(type), List.of(bits)).output(0);
        }
        var word = new TensorDescriptor(type.bitWidth() == 8 ? NarrowInteger.INT8 : NarrowInteger.INT16, floating.shape());
        var bits = new TensorProducer(new IndexOperation.LogicalBitCast(floating, word), List.of(ratio)).output(0);
        return new TensorProducer(new IndexOperation.LogicalBitCast(word, floating), List.of(bits)).output(0);
    }

    private static Step replace(Step original, Step replacement) {
        if (replacement == unannotated(original)) return original;
        if (!(original instanceof Annotated annotated)) return replacement;
        var descriptions = annotated.descriptions();
        if (replacement instanceof Kernel kernel) {
            var provenance = descriptions.exportGraph().map(graph -> new Graph(graph.values(), graph.nodes(), graph.inputs(),
                    kernel.graph().graph().graph().outputs()));
            descriptions = new GraphAnnotations(descriptions.nodes(), descriptions.configurations(), provenance);
        }
        return new Annotated(replacement, descriptions, annotated.ports());
    }

    static Step unannotated(Step step) {
        return step instanceof Annotated annotated ? annotated.operation() : step;
    }
}
