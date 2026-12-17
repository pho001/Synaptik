package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.*;
import io.github.pho001.synaptik.tensor.dtype.*;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.RandomOps;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.*;

/** Ordinary-operation dropout VJP and closed, composable reverse control flow. */
final class StructuredVjpRules {
    private StructuredVjpRules() {}
    static List<Tensor> apply(StructuredOperation operation, List<Tensor> inputs,
                              List<Tensor> outputs, int outputIndex, Tensor gradient) {
        Occurrence producer = new Occurrence(operation, inputs, outputs);
        return switch (operation) {
            case StructuredOperation.If _ -> throw new IllegalStateException("If requires joint cotangents");
            case StructuredOperation.While _ -> throw new IllegalStateException("While requires joint cotangents");
            case StructuredOperation.RuntimeIf _, StructuredOperation.RuntimeLoop _ ->
                    throw new UnsupportedOperationException("Runtime control flow is inference-only");
            case StructuredOperation.RngState ignored -> List.of();
            case StructuredOperation.RandomUniform ignored -> Collections.singletonList(null);
            case StructuredOperation.RandomNormal ignored -> Collections.singletonList(null);
            case StructuredOperation.RandomDraw ignored -> Collections.nCopies(inputs.size(), null);
            case StructuredOperation.Dropout dropout -> dropout(producer, outputIndex, gradient, dropout.probability());
            case StructuredOperation.DropoutWithMode ignored -> dropoutWithMode(producer, outputIndex, gradient);
            case StructuredOperation.Scan _ -> throw new IllegalStateException("Scan requires joint cotangents");
            case StructuredOperation.Rnn ignored -> RecurrentVjpRules.single(operation, inputs, outputs, outputIndex, gradient);
            case StructuredOperation.Gru ignored -> RecurrentVjpRules.single(operation, inputs, outputs, outputIndex, gradient);
            case StructuredOperation.Lstm ignored -> RecurrentVjpRules.single(operation, inputs, outputs, outputIndex, gradient);
        };
    }
    private record Occurrence(StructuredOperation operation, List<Tensor> inputs, List<Tensor> outputs) {
        Tensor output(int index) { return outputs.get(index); }
    }
    private static List<Tensor> dropout(Occurrence p, int slot, Tensor gradient, double probability) {
        if (slot != 0) return Arrays.asList(null, null);
        return Arrays.asList(fixedDropoutPullback(gradient, p.output(1), probability), null);
    }
    static Tensor fixedDropoutPullback(Tensor gradient, Tensor mask, double probability) {
        DataType type = gradient.descriptor().dataType();
        DataType work = type == DataType.FLOAT64 ? type : DataType.FLOAT32;
        Tensor denominator = Tensor.scalar(work == DataType.FLOAT64 ? ScalarValue.float64(1 - probability) : ScalarValue.float32((float) (1 - probability)));
        Tensor scaled = working(gradient, work).div(denominator);
        return Tensor.where(mask, working(scaled, type), Tensor.scalar(ScalarValue.zero(type)));
    }
    private static List<Tensor> dropoutWithMode(Occurrence p, int slot, Tensor gradient) {
        if (slot != 0) return Collections.nCopies(p.inputs().size(), null);
        return Arrays.asList(RandomOps.dropoutPullback(gradient, p.output(1), p.inputs().get(1), p.inputs().get(2)),
                null, null, null);
    }
    private static Tensor zero(Tensor value) {
        return Tensor.full(value.descriptor().shape(), ScalarValue.zero(value.descriptor().dataType()));
    }
    private static Tensor formal(Tensor value) { return Tensor.input(value.descriptor()); }
    private static Tensor working(Tensor value, DataType type) { return value.descriptor().dataType() == type ? value : value.cast(type); }
    static List<Tensor> scan(StructuredOperation.Scan scan, List<Tensor> inputs,
                             List<Tensor> outputs, List<Tensor> seeds) {
        Occurrence producer = new Occurrence(scan, inputs, outputs);
        ScanBody body = scan.body(); int c = body.carry().size(), s = body.step().size();
        boolean retainedSeed = false;
        for (int i = c + body.emissions().size(); i < seeds.size(); i++) retainedSeed |= seeds.get(i) != null;
        Map<Tensor, Scan.ValueSemantics> roles = scan.lengthAware() && !retainedSeed && body.activity().isEmpty()
                ? ScanSemantics.facts(scan, inputs.stream().map(Tensor::descriptor).toList()) : Map.of();
        if (!roles.isEmpty() && scan.rowCarryCount() == c && ScanReplayVjp.hasSharedWhile(body, roles,
                inputs.getLast().descriptor().shape().dimension(0)))
            return ScanReplayVjp.withExplicitMask(scan, inputs, seeds, roles);
        if (retainedSeed || !body.hasCompleteHistory() || body.activity().isPresent() || requiresGeometryReplay(scan))
            return ScanReplayVjp.apply(scan, inputs, outputs, seeds);
        // With symbolic time, iterate the recurrence's presence analysis to its fixpoint.
        var extent = inputs.get(c).descriptor().shape().dimension(0);
        long time = extent instanceof StaticDimension fixed ? fixed.size() : Long.MAX_VALUE;
        Tensor[] result = new Tensor[producer.inputs().size()];
        if (time == 0) {
            for (int i = 0; i < c; i++) result[i] = seeds.get(i);
            return Arrays.asList(result);
        }
        var carry = new ArrayList<Tensor>(); var initial = new ArrayList<Tensor>();
        var next = new ArrayList<Tensor>(); var steps = new ArrayList<Tensor>(); var sequences = new ArrayList<Tensor>();
        var invariants = new ArrayList<Tensor>(); var invariantActuals = new ArrayList<Tensor>();
        var axes = new ArrayList<OptionalInt>(); var emissions = new ArrayList<Tensor>();
        var primal = new IdentityHashMap<Tensor, Tensor>(); var cotangents = new IdentityHashMap<Tensor, Tensor>();
        var carriedPositions = new ArrayList<Integer>(); var invariantPositions = new ArrayList<Integer>(); var sequencePositions = new ArrayList<Integer>();
        ActivityBuilder activity = new ActivityBuilder();
        BitSet activeCarryRoots = activeCarryRoots(body, seeds, time);
        for (int i = 0; i < c; i++) if (body.carry().get(i).descriptor().dataType().isFloating()) {
            Tensor channel = formal(body.carry().get(i)); carry.add(channel); carriedPositions.add(i);
            initial.add(seeds.get(i) != null ? seeds.get(i) : zero(producer.inputs().get(i)));
            activity.seed(channel, carry.size() - 1);
            if (activeCarryRoots.get(i)) activity.accumulate(cotangents, body.nextCarry().get(i), channel);
        }
        int channels = carry.size();
        activity.channelCount = channels;
        for (int i = c; i < c + body.emissions().size(); i++) activity.emissionSeed |= seeds.get(i) != null;
        for (int position : carriedPositions) activity.initialPresence.add(seeds.get(position) != null);
        for (int i = 0; i < s; i++) {
            Tensor step = formal(body.step().get(i)); steps.add(step); sequences.add(producer.inputs().get(c + i));
            axes.add(scan.lengthAware() ? scan.sequenceRowAxes().get(i) : OptionalInt.empty()); primal.put(body.step().get(i), step);
        }
        var emissionSteps = new ArrayList<Tensor>();
        for (int i = 0; i < body.emissions().size(); i++) if (seeds.get(c + i) != null) {
            Tensor root = body.emissions().get(i), seed = formal(root);
            steps.add(seed); emissionSteps.add(seed); sequences.add(seeds.get(c + i));
            axes.add(scan.lengthAware() ? OptionalInt.of(0) : OptionalInt.empty());
            activity.seed(seed, channels);
            activity.accumulate(cotangents, root, seed);
        }
        for (int i = 0; i < body.invariants().size(); i++) {
            Tensor original = body.invariants().get(i), bound = formal(original); invariants.add(bound);
            invariantActuals.add(producer.inputs().get(c + s + i)); primal.put(original, bound);
            if (original.descriptor().dataType().isFloating()) {
                carry.add(formal(original)); initial.add(zero(original)); invariantPositions.add(c + s + i);
            }
        }
        Map<Tensor, Tensor> invariantViews = invariantViews(body, inputs.subList(c + s, c + s + body.invariants().size()));
        for (int i = 0; i < body.retainedValues().size(); i++) {
            Tensor original = body.retainedValues().get(i);
            if (primal.containsKey(original)) continue;
            Tensor bound = formal(original);
            Tensor saved = invariantViews.get(original);
            if (saved != null) {
                invariants.add(bound); invariantActuals.add(saved);
            } else {
                steps.add(bound); sequences.add(producer.output(c + body.emissions().size() + i));
                axes.add(scan.lengthAware() ? roles.get(original).rowAxis() : OptionalInt.empty());
            }
            primal.put(original, bound);
        }
        RowContext context = scan.lengthAware() ? new RowContext(roles, producer.inputs().getLast()
                .descriptor().shape().dimension(0), extent, steps, sequences, axes) : null;
        if (context != null) {
            primal.forEach((source, bound) -> context.bind(bound, roles.get(source).rowAxis()));
            for (int i = 0; i < carriedPositions.size(); i++) context.bind(carry.get(i), OptionalInt.of(0));
            for (int i = channels; i < carry.size(); i++) context.bind(carry.get(i), OptionalInt.empty());
            for (Tensor seed : emissionSteps) context.bind(seed, OptionalInt.of(0));
        }
        List<TensorProducer> ordered = body.producers();
        for (int i = ordered.size() - 1; i >= 0; i--) {
            TensorProducer original = ordered.get(i);
            // Different presence scopes must remain separate: a present zero seed cannot stand
            // in for an absent route through singular arithmetic. Equal scopes share one pullback.
            var groups = new LinkedHashMap<BitSet, Tensor[]>();
            for (int slot = 0; slot < original.outputs().size(); slot++) {
                Tensor incoming = cotangents.get(original.output(slot)); if (incoming == null) continue;
                BitSet scope = (BitSet) activity.scope(incoming).clone();
                groups.computeIfAbsent(scope, ignored -> new Tensor[original.outputs().size()])[slot] = incoming;
            }
            for (var group : groups.entrySet()) {
                List<Tensor> incoming = Arrays.stream(group.getValue()).filter(Objects::nonNull).toList();
                var vjpContext = new VjpContext();
                List<Tensor> contributions = VjpDispatcher.applyJoint(original.operation(),
                        original.inputs().stream().map(primal::get).toList(),
                        original.outputs().stream().map(primal::get).toList(),
                        Arrays.asList(group.getValue()), vjpContext);
                for (int j = 0; j < contributions.size(); j++) {
                    Tensor target = original.inputs().get(j), contribution = contributions.get(j);
                    if (contribution == null || !target.descriptor().dataType().isFloating()) continue;
                    contribution = vjpContext.bind(contribution);
                    contribution = bindRowLiterals(contribution, incoming, target, context);
                    if (context != null && roles.get(target).rowAxis().isEmpty()) {
                        int row = context.resolve(contribution).rowAxis().orElse(-1);
                        if (row >= 0) contribution = contribution.sum(row,
                                contribution.descriptor().shape().rank() == target.descriptor().shape().rank());
                    }
                    if (!contribution.descriptor().shape().equals(target.descriptor().shape()))
                        contribution = contribution.sumToShape(target.descriptor().shape());
                    contribution = working(contribution, target.descriptor().dataType());
                    activity.mark(contribution, group.getKey());
                    activity.accumulate(cotangents, target, contribution);
                }
            }
        }
        for (int position : carriedPositions) {
            Tensor original = body.carry().get(position), value = cotangents.get(original);
            next.add(value != null ? value : context == null ? zero(original) : context.zero(original));
        }
        for (int i = 0; i < invariantPositions.size(); i++) {
            Tensor original = body.formals().get(invariantPositions.get(i));
            Tensor contribution = cotangents.get(original);
            Tensor accumulated = carry.get(channels + i).add(contribution != null ? contribution : zero(original));
            activity.accumulators.put(accumulated.provenance().orElseThrow().producer(),
                    contribution == null ? List.of() : ActivityBuilder.indices(activity.scope(contribution)));
            next.add(accumulated);
        }
        for (int i = 0; i < s; i++) if (body.step().get(i).descriptor().dataType().isFloating()) {
            Tensor original = body.step().get(i), value = cotangents.get(original);
            sequencePositions.add(c + i);
            if (value == null) value = context == null ? zero(original) : context.zero(original);
            // Scan histories have a leading row axis; sequence slices need not.
            int row = scan.lengthAware() ? scan.sequenceRowAxes().get(i).orElse(0) : 0;
            if (row != 0) {
                Tensor normalized = swapAxes(value, 0, row);
                activity.mark(normalized, activity.scope(value));
                value = normalized;
            }
            emissions.add(value);
        }
        if (next.isEmpty() && emissions.isEmpty()) return Arrays.asList(result);
        ScanBody reverseBody = withoutUnusedSteps(
                new ScanBody(carry, steps, invariants, next, emissions, activity.finish(next, emissions)), sequences, axes);
        ScanResult reverse = scan.lengthAware()
                ? Scan.apply(initial, sequences, invariantActuals, producer.inputs().getLast(), channels, axes, reverseBody, !scan.reverse())
                : Scan.apply(initial, sequences, invariantActuals, reverseBody, !scan.reverse());
        for (int i = 0; i < carriedPositions.size(); i++) result[carriedPositions.get(i)] = reverse.finalCarry().get(i);
        for (int i = 0; i < invariantPositions.size(); i++) result[invariantPositions.get(i)] = reverse.finalCarry().get(channels + i);
        for (int i = 0; i < sequencePositions.size(); i++) {
            int position = sequencePositions.get(i);
            Tensor history = reverse.outputs().get(i);
            int row = scan.lengthAware() ? scan.sequenceRowAxes().get(position - c).orElse(0) : 0;
            result[position] = row == 0 ? history : swapAxes(history, 1, row + 1);
        }
        return Arrays.asList(result);
    }

    private static Tensor swapAxes(Tensor value, int a, int b) {
        int[] axes = new int[value.descriptor().shape().rank()];
        Arrays.setAll(axes, i -> i);
        axes[a] = b;
        axes[b] = a;
        return value.permute(axes);
    }

    private static ScanBody withoutUnusedSteps(ScanBody body, List<Tensor> sequences, List<OptionalInt> axes) {
        var read = ScanBody.identitySet();
        read.addAll(body.nextCarry());
        read.addAll(body.emissions());
        for (var producer : body.producers()) read.addAll(producer.inputs());
        var steps = body.step();
        var needed = new ArrayList<Tensor>(steps.size());
        for (int i = 0; i < steps.size(); i++) {
            if (!read.contains(steps.get(i))) continue;
            int slot = needed.size();
            needed.add(steps.get(i));
            sequences.set(slot, sequences.get(i));
            axes.set(slot, axes.get(i));
        }
        if (needed.size() == steps.size()) return body;
        // Even a constant pullback carries a stream to establish the time extent.
        if (needed.isEmpty()) needed.add(steps.getFirst());
        sequences.subList(needed.size(), sequences.size()).clear();
        axes.subList(needed.size(), axes.size()).clear();
        return new ScanBody(body.carry(), needed, body.invariants(), body.nextCarry(),
                body.emissions(), body.activity().orElseThrow());
    }

    private static boolean requiresGeometryReplay(StructuredOperation.Scan scan) {
        if (!scan.lengthAware()) return false;
        var body = scan.body();
        if (scan.rowCarryCount() != body.carry().size()) return true;
        for (int i = 0; i < body.step().size(); i++) {
            // A shared discrete selector has no cotangent to reduce across active rows.
            if (scan.sequenceRowAxes().get(i).isEmpty() && body.step().get(i).descriptor().dataType().isFloating())
                return true;
        }
        return false;
    }

    /** Recreate scalar literals and total invariant-only views once instead of taping them per step. */
    private static Map<Tensor, Tensor> invariantViews(ScanBody body, List<Tensor> inputs) {
        var values = new IdentityHashMap<Tensor, Tensor>();
        for (int i = 0; i < inputs.size(); i++) values.put(body.invariants().get(i), inputs.get(i));
        for (TensorProducer producer : body.producers()) {
            boolean view = switch (producer.operation()) {
                case Operation.Full full -> full.shape().isRanked() && full.shape().rank() == 0;
                case Operation.Cast _, Operation.Reshape _, Operation.Expand _, Operation.ExpandDims _,
                     Operation.Squeeze _, IndexOperation.Permute _, IndexOperation.Contiguous _ -> true;
                default -> false;
            };
            if (!view || !producer.inputs().stream().allMatch(values::containsKey)) continue;
            var rebound = new TensorProducer(producer.operation(), producer.inputs().stream().map(values::get).toList());
            for (int i = 0; i < producer.outputs().size(); i++) values.put(producer.output(i), rebound.output(i));
        }
        return values;
    }
    private static BitSet activeCarryRoots(ScanBody body, List<Tensor> seeds, long time) {
        int c = body.carry().size();
        var dependencies = new ArrayList<BitSet>();
        for (Tensor root : body.nextCarry()) dependencies.add(carryDependencies(body, root));
        BitSet emission = new BitSet();
        for (int i = 0; i < body.emissions().size(); i++)
            if (seeds.get(c + i) != null) emission.or(carryDependencies(body, body.emissions().get(i)));
        BitSet current = new BitSet(), ever = new BitSet();
        for (int i = 0; i < c; i++) if (seeds.get(i) != null) current.set(i);
        Set<BitSet> seen = new HashSet<>();
        for (long step = 0; step < time && seen.add((BitSet) current.clone()); step++) {
            ever.or(current); BitSet next = (BitSet) emission.clone();
            for (int i = current.nextSetBit(0); i >= 0; i = current.nextSetBit(i + 1)) next.or(dependencies.get(i));
            current = next;
        }
        return ever;
    }
    private static BitSet carryDependencies(ScanBody body, Tensor root) {
        BitSet result = new BitSet(); Set<Tensor> seen = ScanBody.identitySet();
        var pending = new ArrayDeque<Tensor>(); pending.add(root);
        while (!pending.isEmpty()) {
            Tensor value = pending.removeLast();
            if (!seen.add(value) || !value.descriptor().dataType().isFloating()) continue;
            int carry = body.carry().indexOf(value);
            if (carry >= 0) result.set(carry);
            else value.provenance().ifPresent(p -> pending.addAll(p.producer().inputs()));
        }
        return result;
    }
    static final class ActivityBuilder {
        int channelCount;
        boolean emissionSeed;
        final List<Boolean> initialPresence = new ArrayList<>();
        final IdentityHashMap<Tensor, BitSet> values = new IdentityHashMap<>();
        final IdentityHashMap<TensorProducer, BitSet> operations = new IdentityHashMap<>();
        final IdentityHashMap<TensorProducer, ScanActivity.Merge> merges = new IdentityHashMap<>();
        final IdentityHashMap<TensorProducer, List<Integer>> accumulators = new IdentityHashMap<>();
        static List<Integer> indices(BitSet bits) { return bits.stream().boxed().toList(); }
        BitSet scope(Tensor value) { return values.getOrDefault(value, new BitSet()); }
        void seed(Tensor value, int root) { BitSet scope = new BitSet(); scope.set(root); values.put(value, scope); }
        void mark(Tensor root, BitSet scope) {
            Set<Tensor> seen = ScanBody.identitySet(); var pending = new ArrayDeque<Tensor>(); pending.add(root);
            while (!pending.isEmpty()) {
                Tensor value = pending.removeLast(); if (!seen.add(value)) continue;
                if (values.containsKey(value) && value != root) continue;
                value.provenance().ifPresent(p -> {
                    operations.computeIfAbsent(p.producer(), ignored -> new BitSet()).or(scope);
                    pending.addAll(p.producer().inputs());
                });
            }
            values.put(root, (BitSet) scope.clone());
        }
        void accumulate(IdentityHashMap<Tensor, Tensor> gradients, Tensor target, Tensor incoming) {
            Tensor previous = gradients.get(target);
            gradients.put(target, previous == null ? incoming : merge(previous, incoming));
        }
        Tensor merge(Tensor previous, Tensor incoming) {
            Tensor sum = previous.add(incoming); BitSet combined = (BitSet) scope(previous).clone(); combined.or(scope(incoming));
            TensorProducer producer = sum.provenance().orElseThrow().producer();
            merges.put(producer, new ScanActivity.Merge(indices(scope(previous)), indices(scope(incoming))));
            operations.put(producer, (BitSet) combined.clone()); values.put(sum, combined);
            return sum;
        }
        ScanActivity finish(List<Tensor> next, List<Tensor> emissions) {
            Set<TensorProducer> live = ScanBody.identitySet(); var pending = new ArrayDeque<Tensor>(next); pending.addAll(emissions);
            while (!pending.isEmpty()) pending.removeLast().provenance().ifPresent(p -> {
                if (live.add(p.producer())) pending.addAll(p.producer().inputs());
            });
            var scopes = new IdentityHashMap<TensorProducer, List<Integer>>();
            operations.forEach((p, scope) -> { if (live.contains(p)) scopes.put(p, indices(scope)); });
            merges.keySet().retainAll(live); accumulators.keySet().retainAll(live);
            List<List<Integer>> nextScopes = next.subList(0, channelCount).stream().map(value -> indices(scope(value))).toList();
            return new ScanActivity(channelCount, initialPresence, nextScopes, emissionSeed, scopes, merges, accumulators);
        }
    }
    /** Proves literal coordinates from contributor rules, never from coincident extents alone. */
    private static Tensor bindRowLiterals(Tensor root, List<Tensor> incoming, Tensor target, RowContext context) {
        if (context == null) return root;
        record Visit(Tensor value, boolean complete) {}
        Set<Tensor> boundaries = ScanBody.identitySet(); boundaries.addAll(incoming);
        var pending = new ArrayDeque<Visit>(); pending.add(new Visit(root, false));
        Set<TensorProducer> seen = ScanBody.identitySet();
        var ordered = new ArrayList<TensorProducer>();
        while (!pending.isEmpty()) {
            Visit visit = pending.removeLast(); Tensor value = visit.value();
            if (boundaries.contains(value) || value.provenance().isEmpty()) continue;
            TensorProducer producer = value.provenance().orElseThrow().producer();
            if (visit.complete()) { ordered.add(producer); continue; }
            if (!seen.add(producer)) continue;
            pending.add(new Visit(value, true));
            for (Tensor input : producer.inputs()) pending.add(new Visit(input, false));
        }
        var literalSlots = new IdentityHashMap<TensorProducer, Integer>();
        var choices = new ArrayList<List<Integer>>();
        for (TensorProducer producer : ordered) if (producer.operation() instanceof Operation.Full full) {
            var axes = new ArrayList<Integer>();
            if (full.shape().isFullyStatic()) axes.add(-1);
            for (int axis = 0; axis < full.shape().rank(); axis++)
                if (full.shape().dimension(axis).equals(context.batch)) axes.add(axis);
            if (axes.isEmpty()) throw new IllegalArgumentException("generated literal has no admissible scan coordinate");
            literalSlots.put(producer, choices.size()); choices.add(List.copyOf(axes));
        }
        int[] positions = new int[choices.size()];
        int stepCount = context.steps.size(), sequenceCount = context.sequences.size(), axisCount = context.axes.size();
        RuntimeException failure;
        for (;;) {
            var bindings = new IdentityHashMap<Tensor, Tensor>();
            for (Tensor value : incoming) bindings.put(value, value);
            var dependencies = new IdentityHashMap<Tensor, BitSet>();
            BitSet conflict = new BitSet();
            try {
                for (TensorProducer producer : ordered) {
                    Integer literal = literalSlots.get(producer);
                    if (literal != null) {
                        int axis = choices.get(literal).get(positions[literal]);
                        Tensor value = axis < 0 ? producer.output(0)
                                : context.literal((Operation.Full) producer.operation(), OptionalInt.of(axis));
                        bindings.put(producer.output(0), value);
                        BitSet dependency = new BitSet(); dependency.set(literal);
                        dependencies.put(producer.output(0), dependency); conflict = dependency;
                        context.resolve(value);
                        continue;
                    }
                    List<Tensor> inputs = producer.inputs().stream().map(input -> bindings.getOrDefault(input, input)).toList();
                    BitSet dependency = new BitSet();
                    for (Tensor input : producer.inputs()) {
                        BitSet upstream = dependencies.get(input); if (upstream != null) dependency.or(upstream);
                    }
                    conflict = dependency;
                    boolean changed = false;
                    for (int i = 0; i < inputs.size(); i++) changed |= inputs.get(i) != producer.inputs().get(i);
                    List<Tensor> outputs = changed ? new TensorProducer(producer.operation(), inputs).outputs() : producer.outputs();
                    for (int i = 0; i < outputs.size(); i++) {
                        bindings.put(producer.output(i), outputs.get(i));
                        dependencies.put(producer.output(i), dependency);
                    }
                    context.resolve(outputs.getFirst());
                }
                Tensor result = bindings.getOrDefault(root, root);
                conflict = dependencies.getOrDefault(root, new BitSet());
                Scan.ValueSemantics fact = context.resolve(result);
                int targetRow = context.source.get(target).rowAxis().orElse(-1);
                if (targetRow >= 0 && fact.rowAxis().orElse(-1) != targetRow
                        + result.descriptor().shape().rank() - target.descriptor().shape().rank())
                    throw new IllegalArgumentException("generated cotangent does not preserve its target row");
                return result;
            } catch (IllegalArgumentException | ArithmeticException rejected) {
                failure = rejected;
                while (context.steps.size() > stepCount) context.steps.removeLast();
                while (context.sequences.size() > sequenceCount) context.sequences.removeLast();
                while (context.axes.size() > axisCount) context.axes.removeLast();
            }
            int literal = conflict.length();
            do {
                literal = conflict.previousSetBit(literal - 1);
                if (literal < 0) throw failure;
                if (++positions[literal] < choices.get(literal).size()) break;
                positions[literal] = 0;
            } while (true);
            Arrays.fill(positions, literal + 1, positions.length, 0);
        }
    }
    /** Request-local coordinate facts; literal rows are explicit sequences, never hidden inputs. */
    private static final class RowContext {
        final Map<Tensor, Scan.ValueSemantics> source;
        final Dimension batch;
        final Dimension time;
        final List<Tensor> steps, sequences;
        final List<OptionalInt> axes;
        final IdentityHashMap<Tensor, Scan.ValueSemantics> facts = new IdentityHashMap<>();
        RowContext(Map<Tensor, Scan.ValueSemantics> source, Dimension batch, Dimension time,
                   List<Tensor> steps, List<Tensor> sequences, List<OptionalInt> axes) {
            this.source = source; this.batch = batch; this.time = time;
            this.steps = steps; this.sequences = sequences; this.axes = axes;
        }
        void bind(Tensor value, OptionalInt axis) { facts.put(value, ScanSemantics.declared(value.descriptor(), axis, batch)); }
        Tensor literal(Operation.Full full, OptionalInt axis) {
            Tensor formal = Tensor.input(full.value().dataType(), full.shape());
            Dimension[] shape = new Dimension[full.shape().rank() + 1];
            shape[0] = time;
            for (int i = 1; i < shape.length; i++) shape[i] = full.shape().dimension(i - 1);
            steps.add(formal); sequences.add(Tensor.full(Shape.ofDimensions(shape), full.value()));
            axes.add(axis); bind(formal, axis); return formal;
        }
        Tensor zero(Tensor original) {
            OptionalInt axis = source.get(original).rowAxis();
            if (axis.isEmpty()) return StructuredVjpRules.zero(original);
            return literal(new Operation.Full(original.descriptor().shape(), ScalarValue.zero(original.descriptor().dataType())), axis);
        }
        Scan.ValueSemantics resolve(Tensor root) {
            record Visit(Tensor value, boolean complete) {}
            var pending = new ArrayDeque<Visit>(); pending.add(new Visit(root, false));
            while (!pending.isEmpty()) {
                Visit visit = pending.removeLast(); Tensor value = visit.value(); if (facts.containsKey(value)) continue;
                TensorProducer producer = value.provenance().orElseThrow(
                        () -> new IllegalArgumentException("unbound reverse scan formal")).producer();
                if (!visit.complete()) {
                    pending.add(new Visit(value, true));
                    for (Tensor input : producer.inputs()) if (!facts.containsKey(input)) pending.add(new Visit(input, false));
                } else {
                    List<Scan.ValueSemantics> results = ScanSemantics.ordinary(producer.operation(),
                            producer.inputs().stream().map(Tensor::descriptor).toList(),
                            producer.inputs().stream().map(facts::get).toList(), producer.outputDescriptors(), batch);
                    for (int i = 0; i < results.size(); i++) facts.put(producer.output(i), results.get(i));
                }
            }
            return facts.get(root);
        }
    }
}
