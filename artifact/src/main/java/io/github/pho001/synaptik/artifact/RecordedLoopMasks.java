package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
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
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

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
import java.util.function.Predicate;
import java.util.function.Supplier;

/** Random observations shared by loop and scan bodies and their conditional arms. */
final class RecordedLoopMasks {
    private static final ValueType.Tensor PREDICATE = new ValueType.Tensor(new TensorDescriptor(DataType.BOOL, Shape.scalar()));
    private static final int MAX_REGION_DEPTH = 64;
    private static final int SHARED_REGION_EXPANSION = 8;

    private RecordedLoopMasks() {}

    private sealed interface History {
        Port row();
        Port result();
    }

    private record StackedHistory(Port row, Port result) implements History {}
    private record SequenceHistory(Port row, Port result, Builtin empty, Port previous, Builtin append) implements History {}

    record Plan(Loop original, Block recorded, List<History> histories) {
        List<Step> initializers(Loop selected) {
            if (selected == original) return List.of();
            var steps = new ArrayList<Step>();
            for (var history : histories)
                if (history instanceof SequenceHistory sequence
                        && selected.initial().contains(sequence.empty().outputs().getFirst().name()))
                    steps.add(sequence.empty());
            return List.copyOf(steps);
        }

        Loop retain(Loop forward, Set<String> names) {
            if (names.isEmpty()) return original;
            return histories.stream().allMatch(history -> names.contains(history.result().name()))
                    ? forward : select(names::contains);
        }

        Loop select(Predicate<String> keep) {
            if (histories.isEmpty()) return original;
            var outputs = new ArrayList<Port>(original.outputs().size() + histories.size());
            var emissions = new ArrayList<>(original.body().outputs());
            int carried = original.initial().size();
            var initial = new ArrayList<>(original.initial());
            var formals = new ArrayList<>(recorded.inputs());
            var appends = new ArrayList<Step>();
            outputs.addAll(original.outputs().subList(0, carried));
            for (var history : histories) {
                if (!(history instanceof SequenceHistory sequence) || !keep.test(history.result().name())) continue;
                emissions.add(sequence.row());
                initial.add(sequence.empty().outputs().getFirst().name());
                formals.add(sequence.previous());
                appends.add(sequence.append());
                outputs.add(sequence.result());
            }
            outputs.addAll(original.outputs().subList(carried, original.outputs().size()));
            for (var history : histories) {
                if (!(history instanceof StackedHistory) || !keep.test(history.result().name())) continue;
                emissions.add(history.row());
                outputs.add(history.result());
            }
            if (outputs.size() == original.outputs().size()) return original;
            var body = retainBody(original.body(), recorded, emissions);
            if (appends.isEmpty()) return new Loop(original.tripCount(), original.condition(), original.initial(), body, outputs);
            var steps = new ArrayList<Step>(body.steps().size() + appends.size());
            steps.addAll(body.steps());
            steps.addAll(appends);
            // Sequence carries precede original scan emissions in the Loop ABI.
            var results = new ArrayList<>(body.outputs().subList(0, 1 + carried));
            appends.forEach(append -> results.add(append.outputs().getFirst()));
            results.addAll(body.outputs().subList(1 + carried, original.body().outputs().size()));
            results.addAll(body.outputs().subList(original.body().outputs().size() + appends.size(), body.outputs().size()));
            return new Loop(original.tripCount(), original.condition(), initial,
                    new Block(formals, steps, results, body.description(), body.quantization()), outputs);
        }
    }

    static Plan recordLoop(Loop loop, Function<String, ValueType> enclosing, Supplier<String> names) {
        var body = loop.body();
        if (!withinExpansionBudget(body)) return new Plan(loop, body, List.of());
        var fresh = freshNames(localNames(body), names);
        var recorded = recordBody(body, DirectMasks.RAGGED, false, enclosing, fresh);
        if (recorded == null) return new Plan(loop, body, List.of());
        var histories = new ArrayList<History>();
        for (var row : recorded.outputs().subList(body.outputs().size(), recorded.outputs().size())) {
            if (stackable(row)) {
                histories.add(new StackedHistory(row, new Port(fresh.get(), StructuredOps.stackedHistoryType(row.type()))));
            } else if (raggedRow(row.type())) {
                var empty = StructuredOps.sequenceEmpty(fresh.get(), row.type());
                var sequence = empty.outputs().getFirst().type();
                var previous = new Port(fresh.get(), sequence);
                var append = StructuredOps.sequenceInsert(fresh.get(), previous, row, Optional.empty());
                histories.add(new SequenceHistory(row, new Port(fresh.get(), sequence), empty, previous, append));
            } else {
                return new Plan(loop, body, List.of());
            }
        }
        return new Plan(loop, recorded, List.copyOf(histories));
    }

    private static Loop recordNested(Loop loop, DirectMasks parent, Function<String, ValueType> visible, Supplier<String> fresh) {
        var time = fixedTime(loop);
        if (time == null && parent == DirectMasks.STATIC) return null;
        var body = loop.body();
        var recorded = recordBody(body, false, visible, fresh);
        if (recorded == null || recorded.outputs().size() == body.outputs().size()) return null;
        var publications = new ArrayList<>(loop.outputs());
        for (var observation : recorded.outputs().subList(body.outputs().size(), recorded.outputs().size())) {
            if (!stackable(observation)) return null;
            var type = observation.type();
            var history = time == null ? StructuredOps.stackedHistoryType(type)
                    : ValueTypes.withShape(type, ValueTypes.insertAxis(ValueTypes.shape(type), 0, time));
            publications.add(new Port(fresh.get(), history));
        }
        return new Loop(loop.tripCount(), loop.condition(), loop.initial(), recorded, publications);
    }

    private static StaticDimension fixedTime(Loop loop) {
        if (loop.tripCount().isEmpty() || loop.condition().isPresent()) return null;
        // The forward checks the leading extent of each declared history.
        // Such an extent fixes the length of the private histories too.
        for (int i = loop.initial().size(); i < loop.outputs().size(); i++) {
            var type = loop.outputs().get(i).type();
            switch (type) {
                case ValueType.Tensor _, ValueType.Text _, ValueType.Complex _ -> {
                    var shape = ValueTypes.shape(type);
                    if (shape.isRanked() && shape.rank() > 0 && shape.dimension(0) instanceof StaticDimension time) return time;
                }
                default -> {}
            }
        }
        return null;
    }

    private static If record(If branch, Port predicate, DirectMasks masks, boolean batched,
                             Function<String, ValueType> visible, Supplier<String> fresh) {
        var yes = recordBody(branch.whenTrue(), masks, batched, visible, fresh);
        var no = recordBody(branch.whenFalse(), masks, batched, visible, fresh);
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

    enum DirectMasks { STATIC, RAGGED }

    static Block recordBody(Block body, boolean batched, Function<String, ValueType> enclosing, Supplier<String> fresh) {
        return recordBody(body, DirectMasks.STATIC, batched, enclosing, fresh);
    }

    static Block recordBody(Block body, DirectMasks directMasks, boolean batched, Function<String, ValueType> enclosing,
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
                        recorded = record(branch, predicate, directMasks, batched, visible, fresh);
                        observations.add(predicate);
                    }
                    case Scan scan when !batched -> recorded = RecordedScanMasks.recordNested(scan, directMasks == DirectMasks.RAGGED, visible, fresh);
                    case Loop loop when !batched -> recorded = recordNested(loop, directMasks, visible, fresh);
                    case Kernel kernel -> recorded = record(kernel, directMasks, fresh);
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
        return observation.type() instanceof ValueType.Tensor tensor && fixedRow(tensor.descriptor());
    }

    private static boolean fixedRow(TensorDescriptor descriptor) {
        var shape = descriptor.shape();
        return shape.isFullyStatic() && shape.rank() < 32;
    }

    static boolean raggedRow(ValueType type) {
        return type instanceof ValueType.Tensor tensor ? raggedObservation(tensor.descriptor())
                : CollectionAdjoints.sequenceDepth(type) > 0;
    }

    private static boolean raggedObservation(TensorDescriptor descriptor) {
        var shape = descriptor.shape();
        return !descriptor.hasLogicalFormat() && shape.isRanked() && shape.rank() < 32 && !shape.isFullyStatic();
    }

    private static Kernel record(Kernel kernel, DirectMasks mode, Supplier<String> fresh) {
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
                var operands = node.inputs();
                if (!cursors.contains(operands.getLast()) || operands.subList(0, operands.size() - 1).stream().anyMatch(cursors::contains))
                    return null;
                var value = node.outputs().get(slot);
                var descriptor = graph.value(value).descriptor();
                if (!fixedRow(descriptor) && !(mode == DirectMasks.RAGGED && raggedObservation(descriptor))) return null;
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
            // Law parameters are operation metadata; the optional Like operand supplies only extents.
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

    private static Loop retainNested(Loop original, Loop observed, Set<String> live) {
        var outputs = new ArrayList<>(original.outputs());
        var emissions = new ArrayList<>(original.body().outputs());
        for (int i = original.outputs().size(); i < observed.outputs().size(); i++) {
            var port = observed.outputs().get(i);
            if (!live.contains(port.name())) continue;
            outputs.add(port);
            emissions.add(observed.body().outputs().get(i + 1));
        }
        if (outputs.size() == original.outputs().size()) return original;
        if (outputs.size() == observed.outputs().size()) return observed;
        return new Loop(original.tripCount(), original.condition(), original.initial(),
                retainBody(original.body(), observed.body(), emissions), outputs);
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
            } else if (unannotated(step) instanceof Loop loop) {
                steps.add(replace(step, retainNested(loop, (Loop) unannotated(next), live)));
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
        if (observation.type() instanceof ValueType.Sequence sequence)
            return publish(StructuredOps.sequenceEmpty(fresh.get(), sequence.element()), steps);
        var descriptor = ((ValueType.Tensor) observation.type()).descriptor();
        var shape = descriptor.shape();
        // Keep the rank and fixed axes, but store no payload for a variable mask
        // in an inactive arm. Only the recorded predicate determines which row is read.
        var placeholder = shape.isFullyStatic() ? shape : Shape.of(shape.dimensions().stream()
                .mapToLong(axis -> axis instanceof StaticDimension fixed ? fixed.size() : 0L).toArray());
        var zero = StructuredOps.kernel(List.of(), List.of(fresh.get()),
                ignored -> List.of(Tensor.full(placeholder, ScalarValue.zero(descriptor.dataType()))));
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
                new IdentityHashMap<>(), new IdentityHashMap<>());
        var empty = new HashMap<String, Port>();
        for (var step : objective.steps()) {
            if (!empty.isEmpty()) for (var output : step.outputs()) empty.remove(output.name());
            if (unannotated(step) instanceof Builtin builtin && builtin.kind() == Kind.SEQUENCE_EMPTY) {
                var output = builtin.outputs().getFirst();
                if (!inputs.containsKey(output.name())) empty.put(output.name(), output);
            }
            if (StructuredOps.hasRandomUpdates(step)) {
                switch (unannotated(step)) {
                    case Loop loop -> {
                        var prelude = new ArrayList<Step>();
                        var frozen = freeze(loop, empty, inputs, prelude, replay, fresh);
                        if (frozen != null) {
                            steps.addAll(prelude);
                            steps.add(frozen);
                            continue;
                        }
                    }
                    case Scan scan -> {
                        var prelude = new ArrayList<Step>();
                        var frozen = RecordedScanMasks.freeze(scan, inputs, replay, prelude, fresh);
                        if (frozen != null) {
                            steps.addAll(prelude);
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
                    ? outerBindings.computeIfAbsent(history.name(), _ -> history.type() instanceof ValueType.Sequence
                            ? publish(new Builtin(Kind.IDENTITY, List.of(history.name()),
                                    List.of(new Port(fresh.get(), history.type())), 0, false), prelude)
                            : bind(history, prelude, fresh))
                    : history;
        }
    }

    private static Loop freeze(Loop loop, Map<String, Port> empty, Map<String, Port> inputs, List<Step> prelude,
                               PackedReplaySlice.Replay replay, Supplier<String> names) {
        var body = loop.body();
        var localNames = localNames(body);
        var fresh = freshNames(localNames, names);
        var histories = new Histories(localNames, prelude, fresh);
        int carry = loop.initial().size();
        var available = new HashMap<String, Port>();
        var declarations = definitions(body);
        var sampleRows = new SampleRows();
        for (int i = 0; i < carry; i++) {
            var history = loop.outputs().get(i);
            if (inputs.containsKey(history.name())) continue;
            var row = appendedRow(loop, i, empty.get(loop.initial().get(i)), declarations);
            if (row == null) continue;
            var member = ((ValueType.Sequence) history.type()).element();
            if (sampleRows.canCut(body, row, member)) available.put(row, history);
        }
        for (int i = carry; i < loop.outputs().size(); i++) {
            var history = loop.outputs().get(i);
            var row = body.outputs().get(i + 1);
            if (!inputs.containsKey(history.name()) && sampleRows.canCut(body, row.name(), row.type()))
                available.merge(row.name(), history, RecordedLoopMasks::rankedHistory);
        }
        var steps = new ArrayList<Step>(body.steps().size());
        var index = replayIndex(body, steps, fresh);
        if (!freezeBody(body, available, replay, steps, new Rows(1, (history, member, at) -> {
            if (history.type() instanceof ValueType.Sequence) {
                if (!matchingRows(history, member, 1)) return null;
                return publish(StructuredOps.sequenceAt(fresh.get(), histories.read(history), index), at);
            }
            return gather(histories.read(history), index, at, fresh);
        }), fresh, declarations)) return null;
        var consumed = histories.consumed;
        if (consumed.isEmpty()) return null;
        var history = loop.outputs().stream().filter(port -> consumed.contains(port.name())).findFirst().orElseThrow();
        var tripCount = tripCount(history, fresh.get());
        if (consumed.size() > 1)
            replay.loopTrips().put(tripCount, loop.outputs().stream().filter(port -> consumed.contains(port.name())).toList());
        // When closing the cone backwards, choose a length source after seeing
        // the live rows and resolving any of their outer-scope aliases.
        prelude.addFirst(tripCount);
        var publications = new ArrayList<Port>(loop.outputs().size());
        var emissions = new ArrayList<Port>(publications.size() + 1);
        // Replay exactly the number of executed steps. If the condition could
        // stop the loop, it was true on entry to every executed iteration.
        // Otherwise the condition is still passed to the next body as data.
        emissions.add(loop.condition().isPresent() ? body.inputs().get(1) : body.outputs().getFirst());
        for (int i = 0; i < loop.outputs().size(); i++) {
            var published = loop.outputs().get(i);
            if (consumed.contains(published.name())) {
                inputs.put(published.name(), published);
                if (i >= carry) continue;
                // Keep the carry ABI intact until the pure result-cone projection
                // removes this dead append, without republishing the saved input.
                published = new Port(fresh.get(), published.type());
            }
            publications.add(published);
            emissions.add(body.outputs().get(i + 1));
        }
        return new Loop(Optional.of(tripCount.outputs().getFirst().name()), Optional.empty(), loop.initial(),
                withOutputs(body, steps, emissions), publications);
    }

    private static Port replayIndex(Block body, List<Step> steps, Supplier<String> fresh) {
        // Nested arms can have local names matching the loop's iteration formal.
        var iteration = body.inputs().getFirst();
        return body.steps().stream().anyMatch(step -> unannotated(step) instanceof If && StructuredOps.hasRandomUpdates(step))
                ? bind(iteration, steps, fresh) : iteration;
    }

    private static Loop freezeNested(Loop loop, Map<String, Port> enclosing, PackedReplaySlice.Replay replay,
                                     Rows parent, List<Step> parentSteps, Supplier<String> fresh) {
        var time = fixedTime(loop);
        var body = loop.body();
        var available = new HashMap<String, Port>();
        for (int i = loop.initial().size(); i < loop.outputs().size(); i++) {
            var history = loop.outputs().get(i);
            var saved = enclosing.get(history.name());
            if (saved != null && matchingRows(saved, history.type(), parent.axes()))
                available.merge(body.outputs().get(i + 1).name(), history, RecordedLoopMasks::rankedHistory);
        }
        if (available.isEmpty()) return null;
        var steps = new ArrayList<Step>(body.steps().size());
        var index = replayIndex(body, steps, fresh);
        var captures = new LinkedHashMap<Port, Port>();
        if (!freezeBody(body, available, replay, steps, new Rows(1, (history, member, at) -> {
            if (!matchingRows(history, member, 1)) return null;
            var stream = captures.computeIfAbsent(history, port -> parent.read(enclosing.get(port.name()), port.type(), parentSteps));
            return stream == null ? null : gather(stream, index, at, fresh);
        }), fresh)) return null;
        if (captures.isEmpty()) return null;
        Step count;
        if (time != null) {
            // The original loop has already validated its declared extent.
            count = StructuredOps.kernel(List.of(), List.of(fresh.get()), _ -> List.of(Tensor.scalar(ScalarValue.int64(time.size()))));
        } else {
            // Each outer step owns its own stream. Its leading extent is the
            // actual inner trip count, not the original limit or the stop test.
            count = tripCount(captures.sequencedValues().getFirst(), fresh.get());
            if (captures.size() > 1) replay.loopTrips().put(count, List.copyOf(captures.values()));
        }
        var limit = publish(count, parentSteps);
        var results = body.outputs();
        if (loop.condition().isPresent()) {
            results = new ArrayList<>(results);
            results.set(0, body.inputs().get(1)); // Every executed step entered with condition true.
        }
        // Later local instructions can still consume the original publications.
        return new Loop(Optional.of(limit.name()), Optional.empty(), loop.initial(), withOutputs(body, steps, results), loop.outputs());
    }

    static Step tripCount(Port history, String result) {
        return history.type() instanceof ValueType.Sequence
                ? StructuredOps.sequenceLength(result, history)
                : StructuredOps.kernel(List.of(history), List.of(result),
                        args -> List.of(RuntimeShapeOps.shape(args.getFirst(), 0, 1).squeeze(0)));
    }

    private static String appendedRow(Loop loop, int slot, Port empty, Map<String, Definition> definitions) {
        var published = loop.outputs().get(slot);
        if (empty == null || !empty.type().equals(published.type())
                || !(published.type() instanceof ValueType.Sequence sequence)
                || !raggedRow(sequence.element())) return null;
        var previous = loop.body().inputs().get(slot + 2);
        var next = loop.body().outputs().get(slot + 1);
        if (!previous.type().equals(published.type()) || !next.type().equals(published.type())) return null;
        int appendAt = definitionStep(definitions, next.name());
        if (appendAt < 0 || definitions.containsKey(previous.name())
                || !(unannotated(loop.body().steps().get(appendAt)) instanceof Builtin append)
                || append.kind() != Kind.SEQUENCE_INSERT || append.inputs().size() != 2
                || !append.inputs().getFirst().equals(previous.name())) return null;
        var row = append.inputs().get(1);
        return definitionStep(definitions, row) < appendAt ? row : null;
    }

    static final class SampleRows {
        private record Region(Map<String, Definition> definitions, Map<String, Boolean> fixed) {}

        private Map<Block, Region> regions;
        private Map<Kernel, Set<ValueId>> samples;

        boolean canCut(Block body, String name, ValueType type) {
            // A public floating history can mix samples with differentiable
            // values. Cut it only when every publishing path is cotangent-free.
            while (type instanceof ValueType.Sequence sequence) type = sequence.element();
            if (!(type instanceof ValueType.Tensor tensor) || !tensor.descriptor().dataType().isFloating()) return true;
            if (regions == null) regions = new IdentityHashMap<>();
            return fixed(body, name);
        }

        private boolean fixed(Block body, String name) {
            var region = regions.computeIfAbsent(body, block -> new Region(definitions(block), new HashMap<>()));
            return region.fixed().computeIfAbsent(name, value -> {
                var definition = region.definitions().get(value);
                if (definition == null) return false;
                var step = unannotated(body.steps().get(definition.step()));
                int slot = definition.output();
                return switch (step) {
                    case If branch -> fixed(branch.whenTrue(), branch.whenTrue().outputs().get(slot).name())
                            && fixed(branch.whenFalse(), branch.whenFalse().outputs().get(slot).name());
                    case Loop loop -> slot >= loop.initial().size() && fixed(loop.body(), loop.body().outputs().get(slot + 1).name());
                    case Scan scan -> slot >= scan.carried() && fixed(scan.body(), scan.body().outputs().get(slot).name());
                    case Kernel kernel -> fixed(kernel, slot);
                    case StructuredGraph.ValueConstant _ -> true;
                    case Builtin builtin -> builtin.kind() == Kind.SEQUENCE_EMPTY;
                    default -> false;
                };
            });
        }

        private boolean fixed(Kernel kernel, int slot) {
            if (kernel.inputs().isEmpty() && kernel.graph().schema().entries().isEmpty()) return true;
            if (samples == null) samples = new IdentityHashMap<>();
            return samples.computeIfAbsent(kernel, SampleRows::samples).contains(kernel.graph().graph().forwardOutputs().get(slot));
        }

        private static Set<ValueId> samples(Kernel kernel) {
            var values = new HashSet<ValueId>();
            for (var node : kernel.graph().graph().graph().nodes()) {
                if (!(node.operation() instanceof GraphOperation.Primitive primitive)) continue;
                if (observationSlot(primitive) == 0
                        || primitive.operation() instanceof IndexOperation.Contiguous && values.contains(node.inputs().getFirst()))
                    values.add(node.outputs().getFirst());
            }
            return values;
        }
    }

    @FunctionalInterface
    interface ObservationRow {
        Port read(Port history, ValueType member, List<Step> at);
    }

    record Rows(int axes, ObservationRow read) {
        Port read(Port history, ValueType member, List<Step> at) {
            return read.read(history, member, at);
        }
    }

    private static If freeze(If branch, Map<String, Port> available, PackedReplaySlice.Replay replay,
                             List<Step> steps, Rows rows, Supplier<String> fresh) {
        var predicate = available.get(branch.condition());
        if (predicate == null) return null;
        var selected = rows.read(predicate, PREDICATE, steps);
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

    private record Definition(int step, int output) {}

    private static Map<String, Definition> definitions(Block body) {
        var definitions = new HashMap<String, Definition>();
        for (int i = 0; i < body.steps().size(); i++) {
            var outputs = body.steps().get(i).outputs();
            for (int j = 0; j < outputs.size(); j++) definitions.put(outputs.get(j).name(), new Definition(i, j));
        }
        return definitions;
    }

    private static int definitionStep(Map<String, Definition> definitions, String name) {
        var definition = definitions.get(name);
        return definition == null ? -1 : definition.step();
    }

    static boolean freezeBody(Block body, Map<String, Port> available, PackedReplaySlice.Replay replay, List<Step> steps,
                              Rows rows, Supplier<String> fresh) {
        return freezeBody(body, available, replay, steps, rows, fresh, definitions(body));
    }

    private static boolean freezeBody(Block body, Map<String, Port> available, PackedReplaySlice.Replay replay,
                                      List<Step> steps, Rows rows, Supplier<String> fresh, Map<String, Definition> definitions) {
        for (int i = 0; i < body.steps().size(); i++) {
            var step = body.steps().get(i);
            if (!StructuredOps.hasRandomUpdates(step)) {
                if (StructuredAdjoints.containsDraw(step)) return false;
                steps.add(step);
                continue;
            }
            int at = i;
            Step frozen = switch (unannotated(step)) {
                // Observations are resolved at body exit, not at this branch's entry.
                case If branch -> definitionStep(definitions, branch.condition()) < i
                        ? freeze(branch, available, replay, steps, rows, fresh) : null;
                case Scan scan when rows.axes() == 1 && !scan.batched() && scan.lengths().isEmpty() ->
                        RecordedScanMasks.freezeNested(scan, available, replay, rows, steps, fresh);
                case Loop loop when rows.axes() == 1 -> freezeNested(loop, available, replay, rows, steps, fresh);
                case Kernel kernel -> freeze(kernel, name -> definitionStep(definitions, name) == at ? available.get(name) : null,
                        replay.kernels(), rows, steps);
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

    static boolean matchingRows(Port history, ValueType member, int axes) {
        if (history.type() instanceof ValueType.Sequence sequence) return axes == 1 && sequence.element().equals(member);
        return member instanceof ValueType.Tensor tensor && exactRows(history, tensor.descriptor(), axes);
    }

    private static boolean exactRows(Port history, TensorDescriptor member, int axes) {
        if (!(history.type() instanceof ValueType.Tensor tensor)) return false;
        var descriptor = tensor.descriptor();
        var shape = descriptor.shape();
        var row = member.shape();
        return shape.isRanked() && row.isRanked() && shape.rank() == row.rank() + axes
                && descriptor.hasSameElementType(member)
                && shape.dimensions().subList(axes, shape.rank()).equals(row.dimensions());
    }

    private static Port gather(Port history, Port iteration, List<Step> steps, Supplier<String> fresh) {
        return publish(StructuredOps.kernel(List.of(history, iteration), List.of(fresh.get()),
                args -> List.of(args.getFirst().gather(args.getLast(), 0))), steps);
    }

    private static Port publish(Step step, List<Step> steps) {
        steps.add(step);
        return step.outputs().getFirst();
    }

    private static Kernel freeze(Kernel kernel, Function<String, Port> available, Set<Kernel> replayed, Rows rows,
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
            var history = available.apply(kernel.outputs().get(i).name());
            if (history == null) continue;
            var value = captured.forwardOutputs().get(i);
            var observation = aliases.getOrDefault(value, value);
            var member = new ValueType.Tensor(graph.value(observation).descriptor());
            histories.merge(observation, history, (first, second) ->
                    !matchingRows(first, member, rows.axes()) && matchingRows(second, member, rows.axes()) ? second : first);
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
                var row = rows.read(history, new ValueType.Tensor(graph.value(value).descriptor()), steps);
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
            if (slot == 0) return List.of(fixedFloating(observation), args.getLast());
            // With its mask fixed, dropout is a diagonal linear map; the same
            // native scaling applies to its primal data and to its cotangent.
            return List.of(RandomOps.dropoutPullback(args.getFirst(), observation, fixedFloating(args.get(1)), args.get(2)),
                    observation, args.getLast());
        });
        var outputs = publications.stream().map(id -> values[id.value()]).toList();
        var replay = StateCapture.capture(CaptureRequest.forward(outputs).withInputs(formals),
                new StateSchema(entries), buffers, Map.of());
        var frozen = new Kernel(names, kernel.outputs(), replay, Map.of(), links);
        replayed.add(frozen);
        return frozen;
    }

    private static Tensor fixedFloating(Tensor value) {
        // Preserve exact bits, but do not differentiate the observed value.
        var floating = value.descriptor();
        var type = floating.dataType();
        if (type == DataType.FLOAT32 || type == DataType.FLOAT64) {
            var word = type == DataType.FLOAT32 ? DataType.INT32 : DataType.INT64;
            var bits = new TensorProducer(new ElementwiseOperation.BitCast(word), List.of(value)).output(0);
            return new TensorProducer(new ElementwiseOperation.BitCast(type), List.of(bits)).output(0);
        }
        var element = floating.withShape(Shape.scalar());
        var word = new TensorDescriptor(type.bitWidth() == 8 ? NarrowInteger.INT8 : NarrowInteger.INT16, Shape.scalar());
        var bits = new TensorProducer(new IndexOperation.LogicalBitCast(element, word), List.of(value)).output(0);
        return new TensorProducer(new IndexOperation.LogicalBitCast(word, element), List.of(bits)).output(0);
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
