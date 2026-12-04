package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.GraphScanActivity;
import io.github.pho001.synaptik.graph.ir.GraphValue;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.RuntimeRandomResiduals;
import io.github.pho001.synaptik.tensor.operation.ScanActivity;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;

/** Identity-based structural conversion; both producer and lexical-scope stacks are explicit. */
final class CaptureTraversal {
    private CaptureTraversal() {}

    record Result(Graph graph, IdentityHashMap<Tensor, ValueId> values) {}

    static Result capture(List<Tensor> roots, Optional<List<Tensor>> declaredInputs) {
        var scopes = new ArrayDeque<Scope>();
        scopes.push(new Scope(roots, List.of(), Objects.requireNonNull(declaredInputs, "declaredInputs")));
        while (true) {
            Scope scope = scopes.peek();
            if (scope.pending.isEmpty()) {
                if (scope.nextRoot < scope.roots.size()) {
                    scope.visit(scope.roots.get(scope.nextRoot++));
                    continue;
                }
                Graph graph = new Graph(scope.graphValues, scope.nodes, scope.inputs,
                        scope.resolve(scope.roots));
                scopes.pop();
                if (scopes.isEmpty()) return new Result(graph, scope.values);
                GraphRegion region = new GraphRegion(graph, scope.resolve(scope.results),
                        scope.resolve(scope.residuals));
                scopes.peek().pending.peek().addRegion(new CapturedRegion(region, scope.producers));
                continue;
            }

            Frame frame = scope.pending.peek();
            if (frame.nextInput < frame.producer.inputs().size()) {
                scope.visit(frame.producer.inputs().get(frame.nextInput++));
                continue;
            }
            Scope child = nextRegion(frame);
            if (child != null) {
                scopes.push(child);
                continue;
            }
            scope.emit(frame);
            scope.pending.pop();
        }
    }

    private static Scope nextRegion(Frame frame) {
        int index = frame.regionCount;
        if (!(frame.producer.operation() instanceof StructuredOperation operation)) return null;
        return switch (operation) {
            case StructuredOperation.If conditional -> index < 2
                    ? function(index == 0 ? conditional.whenTrue() : conditional.whenFalse(), true) : null;
            case StructuredOperation.While loop -> index < 2
                    ? function(index == 0 ? loop.condition() : loop.body(), false) : null;
            case StructuredOperation.RuntimeIf conditional -> index < 2
                    ? runtimeBranch(conditional, index == 0, frame.runtimeResiduals) : null;
            case StructuredOperation.RuntimeLoop loop -> index == 0 ? runtimeLoop(loop, frame.runtimeResiduals) : null;
            case StructuredOperation.Scan scan -> index == 0 ? scan(scan.body()) : null;
            case StructuredOperation.RngState ignored -> null;
            case StructuredOperation.Dropout ignored -> null;
            case StructuredOperation.DropoutWithMode ignored -> null;
            case StructuredOperation.RandomUniform ignored -> null;
            case StructuredOperation.RandomNormal ignored -> null;
            case StructuredOperation.RandomDraw ignored -> null;
            case StructuredOperation.Rnn ignored -> null;
            case StructuredOperation.Gru ignored -> null;
            case StructuredOperation.Lstm ignored -> null;
        };
    }

    private static Scope function(FunctionBody body, boolean retain) {
        return new Scope(body.outputs(), retain ? body.retainedValues() : List.of(),
                Optional.of(body.formals()));
    }

    private static Scope runtimeBranch(StructuredOperation.RuntimeIf conditional, boolean yes, BitSet retained) {
        var body = yes ? conditional.whenTrue() : conditional.whenFalse();
        if (retained == null) return function(body, false);
        var outputs = new ArrayList<>(body.outputs());
        var trueValues = RuntimeRandomResiduals.conditional(conditional.whenTrue());
        var falseValues = RuntimeRandomResiduals.conditional(conditional.whenFalse());
        int slot = outputs.size();
        for (var value : trueValues) {
            if (retained.get(slot++)) outputs.add(yes ? value : inactive(value));
        }
        for (var value : falseValues) {
            if (retained.get(slot++)) outputs.add(yes ? inactive(value) : value);
        }
        return new Scope(outputs, List.of(), Optional.of(body.formals()));
    }

    private static Scope runtimeLoop(StructuredOperation.RuntimeLoop loop, BitSet retained) {
        var body = loop.body();
        if (retained == null) return function(body, false);
        var outputs = new ArrayList<>(body.outputs());
        var packed = new ArrayList<Tensor>();
        for (var slot : RuntimeRandomResiduals.loop(loop)) {
            int first = slot.firstOutput();
            int used = retained.nextSetBit(first);
            if (used < 0 || used >= first + slot.width()) continue;
            if (slot.packed()) {
                packed.add(slot.value());
                retained.set(first, first + slot.width());
            } else outputs.add(slot.value());
        }
        return new Scope(outputs, packed, Optional.of(body.formals()));
    }

    private static Tensor inactive(Tensor residual) {
        return Tensor.full(RuntimeRandomResiduals.inactiveShape(residual), ScalarValue.zero(residual.descriptor().dataType()));
    }

    private static Scope scan(ScanBody body) {
        var results = new ArrayList<Tensor>(body.nextCarry().size() + body.emissions().size());
        results.addAll(body.nextCarry());
        results.addAll(body.emissions());
        return new Scope(results, body.retainedValues(), Optional.of(body.formals()));
    }

    private static GraphOperation operation(Frame frame) {
        if (!(frame.producer.operation() instanceof StructuredOperation operation))
            return new GraphOperation.Primitive(frame.producer.operation());
        return switch (operation) {
            case StructuredOperation.If ignored -> new GraphOperation.If(
                    frame.firstRegion.region(), frame.secondRegion.region());
            case StructuredOperation.While loop -> new GraphOperation.While(
                    frame.firstRegion.region(), frame.secondRegion.region(), loop.carryCount());
            case StructuredOperation.RuntimeIf ignored -> new GraphOperation.RuntimeIf(
                    frame.firstRegion.region(), frame.secondRegion.region());
            case StructuredOperation.RuntimeLoop loop -> new GraphOperation.RuntimeLoop(
                    frame.firstRegion.region(), loop.carryCount(), loop.hasLimit(), loop.usesCondition());
            case StructuredOperation.Scan scan -> {
                ScanBody body = scan.body();
                CapturedRegion captured = frame.firstRegion;
                yield new GraphOperation.Scan(captured.region(), body.carry().size(), body.step().size(),
                        body.invariants().size(), body.emissions().size(), scan.reverse(), scan.lengthAware(),
                        scan.rowCarryCount(), scan.sequenceRowAxes(),
                        body.activity().map(activity -> activity(activity, captured.producers())));
            }
            case StructuredOperation.RngState state -> new GraphOperation.Primitive(state);
            case StructuredOperation.Dropout dropout -> new GraphOperation.Primitive(dropout);
            case StructuredOperation.DropoutWithMode dropout -> new GraphOperation.Primitive(dropout);
            case StructuredOperation.RandomUniform uniform -> new GraphOperation.Primitive(uniform);
            case StructuredOperation.RandomNormal normal -> new GraphOperation.Primitive(normal);
            case StructuredOperation.RandomDraw draw -> new GraphOperation.Primitive(draw);
            case StructuredOperation.Rnn rnn -> new GraphOperation.Primitive(rnn);
            case StructuredOperation.Gru gru -> new GraphOperation.Primitive(gru);
            case StructuredOperation.Lstm lstm -> new GraphOperation.Primitive(lstm);
        };
    }

    private static GraphScanActivity activity(ScanActivity source,
                                              IdentityHashMap<TensorProducer, NodeId> producers) {
        var merges = new LinkedHashMap<NodeId, GraphScanActivity.Merge>();
        for (Map.Entry<TensorProducer, ScanActivity.Merge> entry : source.merges().entrySet()) {
            ScanActivity.Merge merge = entry.getValue();
            merges.put(node(producers, entry.getKey()), new GraphScanActivity.Merge(merge.left(), merge.right()));
        }
        return new GraphScanActivity(source.channelCount(), source.initialPresence(), source.nextCarryScopes(),
                source.emissionSeed(), remap(source.operations(), producers), merges,
                remap(source.accumulators(), producers));
    }

    private static Map<NodeId, List<Integer>> remap(Map<TensorProducer, List<Integer>> source,
                                                  IdentityHashMap<TensorProducer, NodeId> producers) {
        var mapped = new LinkedHashMap<NodeId, List<Integer>>();
        source.forEach((producer, scope) -> mapped.put(node(producers, producer), scope));
        return mapped;
    }

    private static NodeId node(IdentityHashMap<TensorProducer, NodeId> producers, TensorProducer producer) {
        NodeId node = producers.get(producer);
        if (node == null) throw new IllegalArgumentException("scan activity references a nonlocal producer");
        return node;
    }

    private static int semanticResults(TensorProducer producer) {
        return switch (producer.operation()) {
            case StructuredOperation.RuntimeIf branch -> branch.whenTrue().outputs().size();
            case StructuredOperation.RuntimeLoop loop -> loop.body().outputs().size() - 1;
            default -> producer.outputs().size();
        };
    }

    private record CapturedRegion(GraphRegion region, IdentityHashMap<TensorProducer, NodeId> producers) {}

    private static final class Frame {
        final TensorProducer producer;
        final BitSet runtimeResiduals;
        CapturedRegion firstRegion;
        CapturedRegion secondRegion;
        int regionCount;
        int nextInput;

        Frame(TensorProducer producer, BitSet runtimeResiduals) {
            this.producer = producer;
            this.runtimeResiduals = runtimeResiduals;
        }

        void addRegion(CapturedRegion region) {
            if (regionCount++ == 0) firstRegion = region;
            else secondRegion = region;
        }
    }

    private static final class Scope {
        final List<Tensor> results;
        final List<Tensor> residuals;
        final List<Tensor> roots;
        final boolean explicitInputs;
        final IdentityHashMap<Tensor, ValueId> values = new IdentityHashMap<>();
        final IdentityHashMap<TensorProducer, NodeId> producers = new IdentityHashMap<>();
        final IdentityHashMap<TensorProducer, Boolean> visiting = new IdentityHashMap<>();
        final ArrayList<GraphValue> graphValues = new ArrayList<>();
        final ArrayList<GraphNode> nodes = new ArrayList<>();
        final ArrayList<ValueId> inputs = new ArrayList<>();
        final ArrayDeque<Frame> pending = new ArrayDeque<>();
        IdentityHashMap<TensorProducer, BitSet> usedRuntimeResiduals;
        int nextRoot;

        Scope(List<Tensor> results, List<Tensor> residuals, Optional<List<Tensor>> declarations) {
            this.results = List.copyOf(results);
            this.residuals = List.copyOf(residuals);
            if (this.results.isEmpty()) throw new IllegalArgumentException("capture requires roots");
            var seen = new IdentityHashMap<Tensor, Boolean>();
            var roots = new ArrayList<Tensor>();
            for (Tensor value : this.results) if (seen.put(value, Boolean.TRUE) == null) roots.add(value);
            for (Tensor value : this.residuals) if (seen.put(value, Boolean.TRUE) == null) roots.add(value);
            this.roots = List.copyOf(roots);
            explicitInputs = declarations.isPresent();
            declarations.ifPresent(formals -> {
                for (Tensor formal : formals) {
                    Objects.requireNonNull(formal, "declared input");
                    if (formal.provenance().isPresent() || values.containsKey(formal))
                        throw new IllegalArgumentException("declared inputs must be distinct leaves");
                    inputs.add(allocate(formal));
                }
            });
        }

        void visit(Tensor value) {
            var provenance = value.provenance().orElse(null);
            if (provenance == null) {
                if (!values.containsKey(value)) {
                    if (explicitInputs) throw new IllegalArgumentException("undeclared capture input");
                    inputs.add(allocate(value));
                }
                return;
            }
            TensorProducer producer = provenance.producer();
            int slot = provenance.outputIndex();
            if (slot < 0 || slot >= producer.outputs().size() || producer.output(slot) != value)
                throw new IllegalArgumentException("noncanonical capture value");
            if (producers.containsKey(producer)) return;

            if (visiting.put(producer, Boolean.TRUE) != null)
                throw new IllegalArgumentException("cyclic tensor provenance");
            pending.push(new Frame(producer, runtimeResiduals(producer)));
        }

        // Discover hidden uses before entering a runtime region: a gradient root can reference
        // its tape after a forward root first encounters the producer.
        private BitSet runtimeResiduals(TensorProducer producer) {
            if (producer.outputs().size() == semanticResults(producer)) return null;
            if (usedRuntimeResiduals == null) {
                usedRuntimeResiduals = new IdentityHashMap<>();
                var seen = new IdentityHashMap<TensorProducer, Boolean>();
                var work = new ArrayDeque<>(roots);
                while (!work.isEmpty()) {
                    var provenance = work.pop().provenance().orElse(null);
                    if (provenance == null) continue;
                    var source = provenance.producer();
                    if (provenance.outputIndex() >= semanticResults(source))
                        usedRuntimeResiduals.computeIfAbsent(source, ignored -> new BitSet()).set(provenance.outputIndex());
                    if (seen.put(source, Boolean.TRUE) == null) work.addAll(source.inputs());
                }
            }
            return usedRuntimeResiduals.get(producer);
        }
        ValueId allocate(Tensor value) {
            var id = new ValueId(graphValues.size());
            graphValues.add(new GraphValue(id, value.descriptor()));
            values.put(value, id);
            return id;
        }

        List<ValueId> resolve(List<Tensor> tensors) {
            var ids = new ArrayList<ValueId>(tensors.size());
            for (Tensor tensor : tensors) {
                ValueId id = values.get(tensor);
                if (id == null) throw new IllegalArgumentException("unresolved capture value");
                ids.add(id);
            }
            return ids;
        }

        void emit(Frame frame) {
            TensorProducer producer = frame.producer;
            GraphOperation operation = operation(frame);
            List<ValueId> inputIds = resolve(producer.inputs());
            var outputs = new ArrayList<ValueId>(producer.outputs().size());
            int results = semanticResults(producer);
            for (int i = 0; i < results; i++) outputs.add(allocate(producer.output(i)));
            if (frame.runtimeResiduals != null)
                for (int i = frame.runtimeResiduals.nextSetBit(results); i >= 0; i = frame.runtimeResiduals.nextSetBit(i + 1))
                    outputs.add(allocate(producer.output(i)));
            var id = new NodeId(nodes.size());
            nodes.add(new GraphNode(id, operation, inputIds, outputs));
            producers.put(producer, id);
            visiting.remove(producer);
        }
    }
}
