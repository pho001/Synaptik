package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Scan;
import io.github.pho001.synaptik.tensor.ScanBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.ArrayList;
import java.util.BitSet;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Binds authored graph values to symbolic arguments before differentiation or lowering. */
public final class GraphBinding {
    private GraphBinding() {}

    /**
     * Replays a forward graph consisting of primitives, aliases, residual-free conditionals and
     * pre-test loops and fixed-count scans without length masks or activity rules. Alias results
     * are the very same tensor as their operands. A literal conditional predicate binds only the
     * selected branch, positionally. A symbolic predicate preserves lazy selection between
     * independently bound branches. Loop and scan regions bind their own formals, keeping carries
     * and sequence slices symbolic even when the corresponding outer arguments are literals.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="bindAuthoredGraph"}
     * @param source closed forward graph and named state bindings; no captured gradient roles
     * @param inputs symbolic arguments in graph input order, including state and bound predicates
     * @return logical user outputs and updates keyed in schema order, without state mutation
     * @throws IllegalArgumentException if signatures disagree or the graph requires unsupported replay operations
     */
    public static Forward bind(StatefulGraph source, List<Tensor> inputs) {
        var capture = source.graph();
        if (!capture.gradients().isEmpty()) throw new IllegalArgumentException("Binding requires an authored forward graph");
        var values = bindValues(capture.graph(), inputs, null);
        var publications = capture.forwardOutputs();
        var outputs = select(values, publications.subList(0, source.forwardOutputCount()));
        var updates = new LinkedHashMap<String, Tensor>();
        for (int i = 0; i < source.bindings().size(); i++) {
            var update = source.bindings().get(i).updateIndex();
            if (update.isPresent()) {
                updates.put(source.schema().entries().get(i).name(), values[publications.get(update.getAsInt()).value()]);
            }
        }
        return new Forward(outputs, updates);
    }

    /**
     * Bound logical publications. Multiple output positions or update names can share a tensor.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="bindAuthoredGraph"}
     * @param outputs ordered public forward tensors
     * @param updates ordered named state successor expressions
     */
    public record Forward(List<Tensor> outputs, Map<String, Tensor> updates) {
        /** Freezes the supplied publications without copying tensor values. */
        public Forward {
            outputs = List.copyOf(outputs);
            updates = Collections.unmodifiableMap(new LinkedHashMap<>(updates));
        }
    }

    /**
     * Replays every root value, including intermediate results and aliases. The tensor at
     * each value ID shares its identity with all aliases of the same expression.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="bindAuthoredGraph"}
     * @param graph authored operations to bind
     * @param inputs symbolic arguments in graph input order
     * @return immutable bindings indexed by local value ID
     * @throws IllegalArgumentException if signatures disagree or the graph requires unsupported replay operations
     */
    public static List<Tensor> values(Graph graph, List<Tensor> inputs) {
        var all = new BitSet(graph.values().size());
        all.set(0, graph.values().size());
        return List.of(bindValues(graph, inputs, all));
    }

    private static Tensor[] bindValues(Graph graph, List<Tensor> inputs, BitSet live) {
        var frame = new Frame(graph, inputs, null, null, null, null, live);
        while (true) {
            if (frame.next == frame.graph.nodes().size()) {
                if (frame.parent == null) return frame.values;
                var child = frame;
                frame = frame.parent;
                var owner = frame.graph.nodes().get(frame.next - 1);
                if (child.call == null) {
                    for (int i = 0; i < child.results.size(); i++) {
                        put(frame, owner.outputs().get(i), child.values[child.results.get(i).value()]);
                    }
                } else {
                    frame = child.call.complete(child, frame, owner);
                }
                continue;
            }
            var node = frame.graph.nodes().get(frame.next++);
            if (frame.live != null && !usedOutput(node, frame.live)) continue;
            switch (node.operation()) {
                case GraphOperation.Alias ignored -> put(frame, node.outputs().getFirst(),
                        frame.values[node.inputs().getFirst().value()]);
                case GraphOperation.Primitive primitive -> primitive(frame, node, primitive);
                case GraphOperation.If conditional -> {
                    if (!conditional.whenTrue().residuals().isEmpty() || !conditional.whenFalse().residuals().isEmpty())
                        throw new IllegalArgumentException("Binding requires If branches with no retained residuals");
                    var predicate = frame.values[node.inputs().getFirst().value()];
                    var actuals = select(frame.values, node.inputs().subList(1, node.inputs().size()));
                    var constant = literalBoolean(predicate);
                    if (constant != null) {
                        var selected = constant.value().booleanValue() ? conditional.whenTrue() : conditional.whenFalse();
                        frame = new Frame(selected.graph(), actuals, frame, selected.results(), null, null, null);
                    } else {
                        var pair = new DynamicIf(predicate, actuals, conditional.whenFalse());
                        frame = bodyFrame(conditional.whenTrue(), frame, pair, null);
                    }
                }
                case GraphOperation.While loop -> {
                    var pair = new Loop(select(frame.values, node.inputs()), loop.body(), loop.carryCount());
                    frame = bodyFrame(loop.condition(), frame, pair, null);
                }
                case GraphOperation.Scan scan -> {
                    if (scan.lengthAware() || scan.activity().isPresent())
                        throw new IllegalArgumentException("Binding does not support length-aware scans or scans with activity rules");
                    var call = new FixedScan(scan, select(frame.values, node.inputs()));
                    frame = bodyFrame(scan.body(), frame, call, call.bodyUses(frame, node));
                }
                default -> throw new IllegalArgumentException("Cannot bind authored operation: " + node.operation());
            }
        }
    }

    private static Frame bodyFrame(GraphRegion region, Frame parent, RegionCall call, BitSet live) {
        var graph = region.graph();
        var formals = new ArrayList<Tensor>(graph.inputs().size());
        for (var input : graph.inputs()) formals.add(Tensor.input(graph.value(input).descriptor()));
        var frame = new Frame(graph, formals, parent, region.results(), call, formals, live);
        // Specialize known modes without importing constants across independent scopes.
        for (int i = call.literalStart(); i < call.actuals.size(); i++) {
            var constant = literalBoolean(call.actuals.get(i));
            if (constant != null) put(frame, graph.inputs().get(i), Tensor.scalar(constant.value()));
        }
        return frame;
    }

    private static Operation.Full literalBoolean(Tensor tensor) {
        var descriptor = tensor.descriptor();
        if (descriptor.dataType() != DataType.BOOL || !descriptor.shape().isRanked() || descriptor.shape().rank() != 0)
            return null;
        var origin = tensor.provenance().orElse(null);
        return origin != null && origin.producer().operation() instanceof Operation.Full constant ? constant : null;
    }

    private static void primitive(Frame frame, GraphNode node, GraphOperation.Primitive primitive) {
        var descriptors = node.outputs().stream().map(id -> frame.graph.value(id).descriptor()).toList();
        var produced = TensorProducer.replay(primitive.operation(), select(frame.values, node.inputs()), descriptors).outputs();
        for (int i = 0; i < produced.size(); i++) frame.values[node.outputs().get(i).value()] = produced.get(i);
    }

    private static List<Tensor> select(Tensor[] values, List<ValueId> roles) {
        var selected = new ArrayList<Tensor>(roles.size());
        for (var role : roles) selected.add(values[role.value()]);
        return selected;
    }

    private static void put(Frame frame, ValueId id, Tensor argument) {
        if (!frame.graph.value(id).descriptor().equals(argument.descriptor()))
            throw new IllegalArgumentException("Bound tensor descriptor differs at " + id + ": expected "
                    + frame.graph.value(id).descriptor() + ", got " + argument.descriptor());
        frame.values[id.value()] = argument;
    }

    private abstract static class RegionCall {
        final List<Tensor> actuals;

        RegionCall(List<Tensor> actuals) { this.actuals = actuals; }

        abstract int literalStart();

        abstract Frame complete(Frame child, Frame parent, GraphNode owner);
    }

    private abstract static class BodyPair extends RegionCall {
        final GraphRegion secondRegion;
        FunctionBody first;

        BodyPair(List<Tensor> actuals, GraphRegion secondRegion) {
            super(actuals);
            this.secondRegion = secondRegion;
        }

        @Override Frame complete(Frame child, Frame parent, GraphNode owner) {
            var body = FunctionBody.recomputing(child.formals, select(child.values, child.results));
            if (first == null) {
                first = body;
                return bodyFrame(secondRegion, parent, this, null);
            }
            var results = apply(body);
            for (int i = 0; i < results.size(); i++) put(parent, owner.outputs().get(i), results.get(i));
            return parent;
        }

        abstract List<Tensor> apply(FunctionBody second);
    }

    private static final class DynamicIf extends BodyPair {
        final Tensor predicate;

        DynamicIf(Tensor predicate, List<Tensor> actuals, GraphRegion whenFalse) {
            super(actuals, whenFalse);
            this.predicate = predicate;
        }

        @Override int literalStart() { return 0; }

        @Override List<Tensor> apply(FunctionBody whenFalse) {
            return If.apply(predicate, actuals, first, whenFalse);
        }
    }

    private static final class Loop extends BodyPair {
        final int carryCount;

        Loop(List<Tensor> actuals, GraphRegion body, int carryCount) {
            super(actuals, body);
            this.carryCount = carryCount;
        }

        @Override int literalStart() { return carryCount; }

        @Override List<Tensor> apply(FunctionBody body) {
            return While.apply(actuals.subList(0, carryCount), actuals.subList(carryCount, actuals.size()), first, body);
        }
    }

    private static final class FixedScan extends RegionCall {
        final GraphOperation.Scan scan;
        final int carryEnd;
        final int resultEnd;

        FixedScan(GraphOperation.Scan scan, List<Tensor> actuals) {
            super(actuals);
            this.scan = scan;
            carryEnd = scan.carryCount();
            resultEnd = scan.body().results().size();
        }

        @Override int literalStart() { return carryEnd + scan.sequenceCount(); }

        BitSet bodyUses(Frame parent, GraphNode owner) {
            var region = scan.body();
            var graph = region.graph();
            var live = new BitSet(graph.values().size());
            for (var result : region.results()) live.set(result.value());
            for (int i = resultEnd; i < owner.outputs().size(); i++) {
                if (parent.uses(owner.outputs().get(i))) live.set(region.residuals().get(i - resultEnd).value());
            }
            // Old residual-only producers are not roots unless an outer consumer needs their history.
            for (int i = graph.nodes().size() - 1; i >= 0; i--) {
                var node = graph.nodes().get(i);
                if (usedOutput(node, live)) for (var input : node.inputs()) live.set(input.value());
            }
            return live;
        }

        @Override Frame complete(Frame child, Frame parent, GraphNode owner) {
            var nextCarry = select(child.values, child.results.subList(0, carryEnd));
            var emissions = select(child.values, child.results.subList(carryEnd, resultEnd));
            var body = body(child.formals, nextCarry, emissions);
            var outputs = owner.outputs();
            var histories = scan.body().residuals();
            IdentityHashMap<Tensor, Integer> retained = null;
            IdentityHashMap<Tensor, Integer> emitted = null;
            for (int i = resultEnd; i < outputs.size(); i++) {
                if (!parent.uses(outputs.get(i))) continue;
                if (retained == null) retained = positions(body.retainedValues());
                var value = child.values[histories.get(i - resultEnd).value()];
                if (retained.containsKey(value)) continue;
                // Folding or aliases can make an old history cease to be retained. Preserve a
                // consumed history as a semantic emission (e.g. a direct sequence slice).
                if (emitted == null) emitted = positions(emissions);
                if (emitted.putIfAbsent(value, emissions.size()) == null) emissions.add(value);
            }
            if (emissions.size() != scan.emissionCount()) {
                body = body(child.formals, nextCarry, emissions);
                retained = positions(body.retainedValues());
            }
            int invariantStart = literalStart();
            var result = Scan.apply(actuals.subList(0, carryEnd), actuals.subList(carryEnd, invariantStart),
                    actuals.subList(invariantStart, actuals.size()), body, scan.reverse());
            for (int i = 0; i < carryEnd; i++) put(parent, outputs.get(i), result.finalCarry().get(i));
            for (int i = carryEnd; i < resultEnd; i++) put(parent, outputs.get(i), result.outputs().get(i - carryEnd));
            if (retained != null) {
                for (int i = resultEnd; i < outputs.size(); i++) {
                    if (!parent.uses(outputs.get(i))) continue;
                    var value = child.values[histories.get(i - resultEnd).value()];
                    var index = retained.get(value);
                    var history = index != null ? result.residuals().get(index) : result.outputs().get(emitted.get(value));
                    put(parent, outputs.get(i), history);
                }
            }
            return parent;
        }

        private ScanBody body(List<Tensor> formals, List<Tensor> nextCarry, List<Tensor> emissions) {
            int invariantStart = literalStart();
            return new ScanBody(formals.subList(0, carryEnd), formals.subList(carryEnd, invariantStart),
                    formals.subList(invariantStart, formals.size()), nextCarry, emissions);
        }

        private static IdentityHashMap<Tensor, Integer> positions(List<Tensor> values) {
            var positions = new IdentityHashMap<Tensor, Integer>(values.size());
            for (int i = 0; i < values.size(); i++) positions.putIfAbsent(values.get(i), i);
            return positions;
        }
    }

    private static boolean usedOutput(GraphNode node, BitSet uses) {
        for (var output : node.outputs()) if (uses.get(output.value())) return true;
        return false;
    }

    private static final class Frame {
        final Graph graph;
        final Frame parent;
        final List<ValueId> results;
        final RegionCall call;
        final List<Tensor> formals;
        final Tensor[] values;
        final BitSet live;
        int next;
        private BitSet uses;

        Frame(Graph graph, List<Tensor> inputs, Frame parent, List<ValueId> results,
              RegionCall call, List<Tensor> formals, BitSet live) {
            if (inputs.size() != graph.inputs().size()) throw new IllegalArgumentException("Bound graph input count differs");
            this.graph = graph;
            this.parent = parent;
            this.results = results;
            this.call = call;
            this.formals = formals;
            this.live = live;
            uses = live;
            values = new Tensor[graph.values().size()];
            int port = 0;
            for (var input : inputs) put(this, graph.inputs().get(port++), input);
        }

        boolean uses(ValueId value) {
            if (uses == null) {
                uses = new BitSet(values.length);
                for (var output : graph.outputs()) uses.set(output.value());
                for (var node : graph.nodes()) for (var input : node.inputs()) uses.set(input.value());
            }
            return uses.get(value.value());
        }
    }
}
