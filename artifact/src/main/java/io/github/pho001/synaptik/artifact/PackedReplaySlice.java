package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Annotated;
import io.github.pho001.synaptik.artifact.StructuredGraph.Block;
import io.github.pho001.synaptik.artifact.StructuredGraph.Builtin;
import io.github.pho001.synaptik.artifact.StructuredGraph.If;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kernel;
import io.github.pho001.synaptik.artifact.StructuredGraph.Kind;
import io.github.pho001.synaptik.artifact.StructuredGraph.Loop;
import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.Scan;
import io.github.pho001.synaptik.artifact.StructuredGraph.SequenceMap;
import io.github.pho001.synaptik.artifact.StructuredGraph.Step;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.graph.capture.CapturedGraph;
import io.github.pho001.synaptik.graph.capture.StateBinding;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;

import java.util.ArrayList;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.Set;
import java.util.function.Function;
import java.util.function.IntPredicate;
import java.util.function.Supplier;

/** Selects a pure typed result cone before unsupported value types are converted to packed fields. */
final class PackedReplaySlice {
    private PackedReplaySlice() {}

    record Replay(Set<Kernel> kernels, Map<Scan, Integer> scanInputs, Map<Step, List<Port>> loopTrips) {
        static final Replay NONE = new Replay(Set.of(), Map.of(), Map.of());

        Step selectTripCount(Step fallback, Set<String> needed) {
            var histories = loopTrips.get(fallback);
            if (histories == null) return fallback;
            for (var history : histories) {
                if (!needed.contains(history.name())) continue;
                return history == histories.getFirst() ? fallback
                        : RecordedLoopMasks.tripCount(history, fallback.outputs().getFirst().name());
            }
            return fallback;
        }
    }

    static Block close(Block block, Function<String, ValueType> lexicalType) {
        var all = new BitSet(block.outputs().size());
        all.set(0, block.outputs().size());
        return close(block, all, lexicalType).block();
    }

    static Optional<Block> gradient(Block prefix, Supplier<String> temporary) {
        return gradient(prefix, prefix.inputs().size(), Replay.NONE, temporary);
    }

    /** Keeps user formals in place; unused synthetic inputs do not need a forward publication. */
    static Optional<Block> gradient(Block prefix, int userInputs, Replay replayed, Supplier<String> temporary) {
        return gradient(prefix, userInputs == prefix.inputs().size() ? null : index -> index < userInputs, replayed, temporary);
    }

    /** After moving fixed host operations, keep differentiated formals and only those with a live use. */
    static Optional<Block> gradient(Block prefix, BitSet mandatory, Supplier<String> temporary) {
        return gradient(prefix, mandatory::get, Replay.NONE, temporary);
    }

    private static Optional<Block> gradient(Block prefix, IntPredicate keep, Replay replayed,
                                            Supplier<String> temporary) {
        var cuts = new HashSet<String>();
        for (var input : prefix.inputs())
            if (!cuts.add(input.name())) throw new IllegalArgumentException("Duplicate Gradient formal " + input.name());
        var outputs = new BitSet(prefix.outputs().size());
        outputs.set(0, prefix.outputs().size());
        var closed = close(prefix, outputs, ignored -> null, cuts, replayed, temporary);
        // Effects beyond the declared cuts belong to the forward program, not
        // to the derivative. An implicit draw still in the cone must be threaded.
        if (closed == null || !cuts.containsAll(closed.dependencies()) || StructuredOps.hasRandomUpdates(closed.block()))
            return Optional.empty();
        var block = closed.block();
        if (keep == null) return Optional.of(block);
        ArrayList<Port> retained = null;
        for (int i = 0; i < block.inputs().size(); i++) {
            var port = block.inputs().get(i);
            if (keep.test(i) || closed.dependencies().contains(port.name())) {
                if (retained != null) retained.add(port);
            } else if (retained == null) retained = new ArrayList<>(block.inputs().subList(0, i));
        }
        return Optional.of(retained == null ? block : new Block(retained, block.steps(), block.outputs()));
    }

    private static Optional<Kernel> projectKernel(Kernel kernel, BitSet used, Set<String> cuts) {
        var names = kernel.outputs();
        var state = kernel.graph();
        var captured = state.graph();
        var graph = captured.graph();
        if (!kernel.dimensions().isEmpty() || names.size() != captured.forwardOutputs().size()
                || !captured.gradients().isEmpty()
                || state.bindings().stream().anyMatch(binding -> binding.updateIndex().isPresent())
                || StructuredAdjoints.containsDraw(graph)) return Optional.empty();
        var replaced = new BitSet(graph.values().size());
        var live = new BitSet(graph.values().size());
        var published = new BitSet(graph.values().size());
        for (int i = 0; i < names.size(); i++) {
            int id = captured.forwardOutputs().get(i).value();
            if (cuts.contains(names.get(i).name())) {
                // A later alias is only a lexical edge; the first role owns the internal replacement.
                if (!published.get(id)) replaced.set(id);
            } else if (used.get(i)) live.set(id);
            published.set(id);
        }
        var liveCuts = new BitSet(graph.values().size());
        var retained = new BitSet(graph.nodes().size());
        for (var node : graph.nodes().reversed()) {
            for (var output : node.outputs()) {
                if (!live.get(output.value())) continue;
                retained.set(node.id().value());
                // Operands can use a cut even when a sibling publication still needs its original producer.
                for (var input : node.inputs()) {
                    int id = input.value();
                    (replaced.get(id) ? liveCuts : live).set(id);
                }
                break;
            }
        }

        var values = new ArrayList<GraphValue>();
        var inputs = new ArrayList<ValueId>();
        var lexical = new ArrayList<String>();
        var mapped = new ValueId[graph.values().size()];
        var replacements = liveCuts.isEmpty() ? null : new ValueId[mapped.length];
        var stateInputs = new BitSet(graph.inputs().size());
        for (var binding : state.bindings()) stateInputs.set(binding.inputIndex());
        var positions = new int[graph.inputs().size()];
        for (int i = 0, port = 0; i < graph.inputs().size(); i++) {
            var input = graph.inputs().get(i);
            boolean stored = stateInputs.get(i);
            var name = stored ? null : kernel.inputs().get(port++);
            // A publication aliasing an original input does not establish a distinct
            // edge. It cannot replace other uses of that input inside the same kernel.
            if (liveCuts.get(input.value())) return Optional.empty();
            if (!stored && !live.get(input.value())) continue;
            positions[i] = inputs.size();
            inputs.add(mapped[input.value()] = appendValue(values, graph.value(input)));
            if (!stored) lexical.add(name);
        }
        if (replacements != null) for (int i = 0; i < names.size(); i++) {
            var id = captured.forwardOutputs().get(i);
            var name = names.get(i).name();
            if (!liveCuts.get(id.value()) || !cuts.contains(name) || replacements[id.value()] != null) continue;
            lexical.add(name);
            inputs.add(replacements[id.value()] = appendValue(values, graph.value(id)));
        }

        var nodes = new ArrayList<GraphNode>(retained.cardinality());
        for (int i = retained.nextSetBit(0); i >= 0; i = retained.nextSetBit(i + 1)) {
            var node = graph.nodes().get(i);
            var operands = node.inputs().stream().map(id ->
                    liveCuts.get(id.value()) ? replacements[id.value()] : mapped[id.value()]).toList();
            var results = new ArrayList<ValueId>(node.outputs().size());
            for (var id : node.outputs()) {
                var result = appendValue(values, graph.value(id));
                results.add(result);
                mapped[id.value()] = result;
            }
            nodes.add(new GraphNode(new NodeId(nodes.size()), node.operation(), operands, results));
        }
        var publications = select(captured.forwardOutputs(), used).stream().map(id -> mapped[id.value()]).toList();
        var physical = publications.stream().distinct().toList();
        var projected = new CapturedGraph(new Graph(values, nodes, inputs, physical), publications, List.of());
        var bindings = state.bindings().stream()
                .map(binding -> new StateBinding(positions[binding.inputIndex()], binding.updateIndex())).toList();
        var rebound = new StatefulGraph(projected, state.schema(), bindings, publications.size());
        return Optional.of(new Kernel(lexical, select(names, used), rebound, kernel.dimensions(), kernel.stateNames()));
    }

    private static ValueId appendValue(List<GraphValue> values, GraphValue original) {
        var id = new ValueId(values.size());
        values.add(new GraphValue(id, original.descriptor()));
        return id;
    }

    static boolean hasEditedSelection(Block block) {
        var collections = new HashMap<String, Builtin>();
        for (var step : block.steps()) if (step instanceof Builtin builtin) {
            if (builtin.kind() == Kind.SEQUENCE_AT) {
                var name = builtin.inputs().getFirst();
                for (Builtin source; (source = collections.get(name)) != null;) {
                    switch (source.kind()) {
                        // Eager packing would pull a zero cotangent through an unselected
                        // member's singular expression. It also loses the checked host edit.
                        case SEQUENCE_CONSTRUCT, SEQUENCE_INSERT, SEQUENCE_ERASE -> { return true; }
                        case IDENTITY -> name = source.inputs().getFirst();
                        case OPTIONAL_GET_ELEMENT -> {
                            var wrapper = collections.get(source.inputs().getFirst());
                            name = wrapper != null && wrapper.kind() == Kind.OPTIONAL && !wrapper.inputs().isEmpty()
                                    ? wrapper.inputs().getFirst() : null;
                        }
                        default -> name = null;
                    }
                }
            }
            collections.put(builtin.outputs().getFirst().name(), builtin);
        }
        return false;
    }

    static Optional<Loop> appendedHistory(Loop loop, Builtin initial, String sequence, String history) {
        int carried = loop.initial().size(), slot = 0;
        while (slot < carried && !loop.outputs().get(slot).name().equals(sequence)) slot++;
        if (slot == carried || initial.kind() != Kind.SEQUENCE_EMPTY || initial.outputs().size() != 1
                || !initial.outputs().getFirst().name().equals(loop.initial().get(slot))
                || StructuredOps.hasRandomUpdates(loop.body())) return Optional.empty();

        var body = loop.body();
        var previous = body.inputs().get(slot + 2).name();
        var next = body.outputs().get(slot + 1);
        if (!(next.type() instanceof ValueType.Sequence entries)) return Optional.empty();
        Builtin append = null;
        for (var step : body.steps()) {
            if (!(step instanceof Builtin candidate) || candidate.kind() != Kind.SEQUENCE_INSERT
                    || candidate.inputs().size() != 2 || !candidate.inputs().getFirst().equals(previous)
                    || !candidate.outputs().getFirst().name().equals(next.name()))
                continue;
            append = candidate;
            break;
        }
        if (append == null) return Optional.empty();
        var member = append.inputs().get(1);
        // Sequence type joins may erase dimensions of every member. Prove the
        // repeated emission from its definition rather than from that join.
        var actual = declaration(body, member);
        if (!(actual instanceof ValueType.Tensor item) || !entries.element().accepts(item)
                || !item.descriptor().shape().isFullyStatic() || item.descriptor().shape().rank() >= 32
                || item.descriptor().hasLogicalFormat()) return Optional.empty();

        var emissions = new ArrayList<>(body.outputs());
        emissions.add(new Port(member, item));
        var outputs = new ArrayList<>(loop.outputs());
        var roots = new BitSet(outputs.size() + 1);
        roots.set(outputs.size());
        outputs.add(new Port(history, StructuredOps.stackedHistoryType(item)));
        var augmented = new Loop(loop.tripCount(), loop.condition(), loop.initial(),
                new Block(body.inputs(), body.steps(), emissions), outputs);
        var projected = loop(augmented, roots, new HashSet<>(), ignored -> null, Replay.NONE);
        return projected.body().inputs().stream().anyMatch(port -> port.name().equals(previous))
                ? Optional.empty() : Optional.of(projected);
    }

    private static ValueType declaration(Block body, String name) {
        for (var port : body.inputs()) if (port.name().equals(name)) return port.type();
        for (var step : body.steps())
            for (var port : step.outputs()) if (port.name().equals(name)) return port.type();
        return null;
    }

    private record Closed(Block block, Set<String> dependencies) {
        void captureInto(Set<String> names) {
            var formals = new HashSet<String>();
            for (var port : block.inputs()) formals.add(port.name());
            for (var name : dependencies) if (!formals.contains(name)) names.add(name);
        }
    }

    private static Closed close(Block block, BitSet live, Function<String, ValueType> lexicalType) {
        return close(block, live, lexicalType, Set.of(), Replay.NONE, null);
    }

    private static Closed close(Block block, BitSet live, Function<String, ValueType> lexicalType,
                                Set<String> cuts, Replay replayed, Supplier<String> temporary) {
        var visible = new HashMap<String, ValueType>();
        for (var step : block.steps())
            for (var port : step.outputs())
                if (!cuts.contains(port.name())) visible.put(port.name(), port.type());
        for (var port : block.inputs()) visible.put(port.name(), port.type());
        Function<String, ValueType> types = name -> {
            var local = visible.get(name);
            return local == null ? lexicalType.apply(name) : local;
        };
        var outputs = select(block.outputs(), live);
        var needed = new HashSet<String>();
        outputs.forEach(port -> needed.add(port.name()));
        var steps = new ArrayList<Step>();
        for (var declaration : block.steps().reversed()) {
            var step = declaration instanceof Annotated annotated ? annotated.operation() : declaration;
            var used = new BitSet(step.outputs().size());
            boolean publishesCut = false;
            for (int i = 0; i < step.outputs().size(); i++) {
                var name = step.outputs().get(i).name();
                if (cuts.contains(name)) {
                    publishesCut = true;
                } else {
                    // A nested region sees the scope before this instruction's publications.
                    visible.remove(name);
                    if (needed.remove(name)) used.set(i);
                }
            }
            if (used.isEmpty()) continue;
            if (!publishesCut) {
                steps.add(project(replayed.selectTripCount(step, needed), used, needed, types, replayed));
                continue;
            }
            var projected = withoutCutPublications(step, used, needed, types, cuts, replayed, temporary);
            if (projected == null) return null;
            steps.add(projected);
        }
        return new Closed(new Block(block.inputs(), steps.reversed(), outputs), needed);
    }

    private static Step withoutCutPublications(Step step, BitSet used, Set<String> needed,
                                               Function<String, ValueType> types, Set<String> cuts, Replay replayed,
                                               Supplier<String> temporary) {
        return switch (step) {
            case If _, SequenceMap _ -> project(step, used, needed, types, replayed);
            case Loop loop -> {
                var projected = loop(loop, used, needed, types, replayed);
                yield new Loop(projected.tripCount(), projected.condition(), projected.initial(), projected.body(),
                        privatePublications(projected.outputs(), cuts, temporary));
            }
            case Scan scan -> {
                // A scan must still check every state against its original input geometry.
                used.set(0, scan.carried());
                var projected = scan(scan, used, needed, types, replayed);
                yield new Scan(projected.lengths(), projected.batched(), projected.inputs(), projected.inputAxes(),
                        projected.reverseInputs(), projected.outputAxes(), projected.reverseOutputs(), projected.body(),
                        privatePublications(projected.outputs(), cuts, temporary));
            }
            case Kernel kernel -> {
                var projected = projectKernel(kernel, used, cuts).orElse(null);
                if (projected != null) needed.addAll(projected.inputs());
                yield projected;
            }
            default -> null;
        };
    }

    private static List<Port> privatePublications(List<Port> outputs, Set<String> cuts, Supplier<String> temporary) {
        // A cut replaces the public value, not the state needed by later steps of the recurrence.
        return outputs.stream().map(port -> cuts.contains(port.name()) ? new Port(temporary.get(), port.type()) : port).toList();
    }

    private static Step project(Step step, BitSet used, Set<String> needed, Function<String, ValueType> types, Replay replayed) {
        return switch (step) {
            case If branch -> {
                needed.add(branch.condition());
                var yes = close(branch.whenTrue(), used, types, Set.of(), replayed, null);
                var no = close(branch.whenFalse(), used, types, Set.of(), replayed, null);
                yes.captureInto(needed);
                no.captureInto(needed);
                yield new If(branch.condition(), yes.block(), no.block(), select(branch.outputs(), used));
            }
            case Loop loop -> loop(loop, used, needed, types, replayed);
            case Scan scan -> scan(scan, used, needed, types, replayed);
            case SequenceMap map -> {
                var row = close(map.body(), used, types, Set.of(), replayed, null);
                row.captureInto(needed);
                var formals = row.block().inputs();
                var kept = new BitSet(formals.size());
                for (int i = 0; i < formals.size(); i++) {
                    if (i == 0 || row.dependencies().contains(formals.get(i).name())) kept.set(i);
                    else {
                        // Even an unused sequence determines row agreement. Only
                        // a known nonsequence invariant can disappear from the ABI.
                        var type = types.apply(map.inputs().get(i));
                        if (type == null || type instanceof ValueType.Sequence) kept.set(i);
                    }
                }
                var inputs = select(map.inputs(), kept);
                needed.addAll(inputs);
                var body = new Block(select(formals, kept), row.block().steps(), row.block().outputs());
                yield new SequenceMap(inputs, body, select(map.outputs(), used));
            }
            case Kernel kernel -> {
                // In a same-point replay, trace through ordinary multi-result
                // consumers too, so unrelated outputs do not retain observations.
                boolean project = replayed.kernels().contains(kernel) || replayed != Replay.NONE
                        && used.cardinality() < kernel.outputs().size() && DenseRowReplay.readOnly(kernel);
                var projected = project ? projectKernel(kernel, used, Set.of()).orElse(kernel) : kernel;
                needed.addAll(projected.inputs());
                yield projected;
            }
            case Builtin builtin -> { needed.addAll(builtin.inputs()); yield builtin; }
            case ValueOperation operation -> { needed.addAll(operation.inputs()); yield operation; }
            default -> step;
        };
    }

    private static Loop loop(Loop loop, BitSet used, Set<String> needed, Function<String, ValueType> types, Replay replayed) {
        loop.tripCount().ifPresent(needed::add);
        loop.condition().ifPresent(needed::add);
        var roots = new BitSet(loop.body().outputs().size());
        roots.set(0);
        used.stream().forEach(slot -> roots.set(slot + 1));
        int carried = loop.initial().size();
        var closed = recurrence(loop.body(), roots, 2, 1, carried, types, replayed);
        closed.captureInto(needed);
        var liveCarries = roots.get(1, 1 + carried);
        var initial = select(loop.initial(), liveCarries);
        needed.addAll(initial);
        var formals = new ArrayList<>(loop.body().inputs().subList(0, 2));
        formals.addAll(select(loop.body().inputs().subList(2, 2 + carried), liveCarries));
        return new Loop(loop.tripCount(), loop.condition(), initial,
                new Block(formals, closed.block().steps(), closed.block().outputs()),
                select(loop.outputs(), roots.get(1, loop.body().outputs().size())));
    }

    private static Scan scan(Scan scan, BitSet roots, Set<String> needed, Function<String, ValueType> types, Replay replayed) {
        scan.lengths().ifPresent(needed::add);
        int carried = scan.carried();
        // Even a carry that does not feed a live history determines batch agreement.
        if (scan.batched()) roots.set(0, carried);
        var closed = recurrence(scan.body(), roots, 0, 0, carried, types, replayed);
        closed.captureInto(needed);
        var liveCarries = roots.get(0, carried);
        var histories = roots.get(carried, scan.outputs().size());
        var streams = new BitSet(scan.inputAxes().size());
        int originalInputs = replayed.scanInputs().getOrDefault(scan, scan.inputs().size());
        streams.set(0, originalInputs - carried); // Original streams establish the checked scan geometry.
        for (int i = originalInputs; i < scan.inputs().size(); i++)
            if (closed.dependencies().contains(scan.body().inputs().get(i).name())) streams.set(i - carried);
        var inputs = new ArrayList<>(select(scan.inputs().subList(0, carried), liveCarries));
        inputs.addAll(select(scan.inputs().subList(carried, scan.inputs().size()), streams));
        needed.addAll(inputs);
        var formals = new ArrayList<Port>(select(scan.body().inputs().subList(0, carried), liveCarries));
        formals.addAll(select(scan.body().inputs().subList(carried, scan.body().inputs().size()), streams));
        return new Scan(scan.lengths(), scan.batched(), inputs, select(scan.inputAxes(), streams), select(scan.reverseInputs(), streams),
                select(scan.outputAxes(), histories), select(scan.reverseOutputs(), histories),
                new Block(formals, closed.block().steps(), closed.block().outputs()), select(scan.outputs(), roots));
    }

    private static Closed recurrence(Block body, BitSet roots, int formalOffset, int resultOffset, int carried,
                                     Function<String, ValueType> types, Replay replayed) {
        for (;;) {
            var closed = close(body, roots, types, Set.of(), replayed, null);
            boolean grew = false;
            for (int i = 0; i < carried; i++) {
                int slot = i + resultOffset;
                if (!roots.get(slot) && closed.dependencies().contains(body.inputs().get(i + formalOffset).name())) {
                    roots.set(slot);
                    grew = true;
                }
            }
            if (!grew) return closed;
        }
    }

    private static <T> List<T> select(List<T> values, BitSet indices) {
        return indices.cardinality() == values.size() ? values : indices.stream().mapToObj(values::get).toList();
    }
}
