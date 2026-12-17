package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.Operation;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Binds authored graph values to symbolic arguments before differentiation or lowering. */
public final class GraphBinding {
    private GraphBinding() {}

    /**
     * Replays a forward graph consisting of primitives, aliases and residual-free conditionals.
     * Alias results are the very same tensor as their operands. A literal predicate binds only
     * the selected branch, positionally. A symbolic predicate preserves lazy selection between
     * independently bound branches that recompute their intermediates for differentiation.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="bindAuthoredGraph"}
     * @param source closed forward graph and named state bindings; no captured gradient roles
     * @param inputs symbolic arguments in graph input order, including state and bound predicates
     * @return logical user outputs and updates keyed in schema order, without state mutation
     * @throws IllegalArgumentException if signatures disagree or the graph requires unsupported replay operations
     */
    public static Forward bind(StatefulGraph source, List<Tensor> inputs) {
        var capture = source.graph();
        if (!capture.gradients().isEmpty()) throw new IllegalArgumentException("Binding requires an authored forward graph");
        var values = bindValues(capture.graph(), inputs);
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

    private static Tensor[] bindValues(Graph graph, List<Tensor> inputs) {
        var frame = new Frame(graph, inputs, null, null, null, null);
        while (true) {
            if (frame.next == frame.graph.nodes().size()) {
                if (frame.parent == null) return frame.values;
                var child = frame;
                frame = frame.parent;
                var conditional = frame.graph.nodes().get(frame.next - 1);
                if (child.dynamic == null) {
                    for (int i = 0; i < child.results.size(); i++) {
                        put(frame, conditional.outputs().get(i), child.values[child.results.get(i).value()]);
                    }
                } else {
                    var dynamic = child.dynamic;
                    var body = FunctionBody.recomputing(child.formals, select(child.values, child.results));
                    if (dynamic.whenTrue == null) {
                        dynamic.whenTrue = body;
                        frame = bodyFrame(dynamic.whenFalse, frame, dynamic);
                    } else {
                        var results = If.apply(dynamic.predicate, dynamic.actuals, dynamic.whenTrue, body);
                        for (int i = 0; i < results.size(); i++) put(frame, conditional.outputs().get(i), results.get(i));
                    }
                }
                continue;
            }
            var node = frame.graph.nodes().get(frame.next++);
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
                        frame = new Frame(selected.graph(), actuals, frame, selected.results(), null, null);
                    } else {
                        var dynamic = new DynamicIf(predicate, actuals, conditional.whenFalse());
                        frame = bodyFrame(conditional.whenTrue(), frame, dynamic);
                    }
                }
                default -> throw new IllegalArgumentException("Cannot bind authored operation: " + node.operation());
            }
        }
    }

    private static Frame bodyFrame(GraphRegion region, Frame parent, DynamicIf dynamic) {
        var graph = region.graph();
        var formals = new ArrayList<Tensor>(graph.inputs().size());
        for (var input : graph.inputs()) formals.add(Tensor.input(graph.value(input).descriptor()));
        ArrayList<Tensor> rebound = null;
        for (int i = 0; i < dynamic.actuals.size(); i++) {
            var constant = literalBoolean(dynamic.actuals.get(i));
            if (constant == null) continue;
            if (rebound == null) rebound = new ArrayList<>(formals);
            // A known mode remains known inside a dynamic branch. Each region owns its own constant.
            rebound.set(i, Tensor.scalar(constant.value()));
        }
        return new Frame(graph, rebound == null ? formals : rebound, parent, region.results(), dynamic, formals);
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

    private static final class DynamicIf {
        final Tensor predicate;
        final List<Tensor> actuals;
        final GraphRegion whenFalse;
        FunctionBody whenTrue;

        DynamicIf(Tensor predicate, List<Tensor> actuals, GraphRegion whenFalse) {
            this.predicate = predicate;
            this.actuals = actuals;
            this.whenFalse = whenFalse;
        }
    }

    private static final class Frame {
        final Graph graph;
        final Frame parent;
        final List<ValueId> results;
        final DynamicIf dynamic;
        final List<Tensor> formals;
        final Tensor[] values;
        int next;

        Frame(Graph graph, List<Tensor> inputs, Frame parent, List<ValueId> results,
              DynamicIf dynamic, List<Tensor> formals) {
            if (inputs.size() != graph.inputs().size()) throw new IllegalArgumentException("Bound graph input count differs");
            this.graph = graph;
            this.parent = parent;
            this.results = results;
            this.dynamic = dynamic;
            this.formals = formals;
            values = new Tensor[graph.values().size()];
            int port = 0;
            for (var input : inputs) put(this, graph.inputs().get(port++), input);
        }
    }
}
