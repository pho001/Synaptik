package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.graph.capture.CaptureRequest;
import io.github.pho001.synaptik.graph.capture.GraphCapture;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphEdit;
import io.github.pho001.synaptik.graph.ir.GraphNode;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.nn.model.AuthoredPorts;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.nn.model.ModelStructure.Anchor;
import io.github.pho001.synaptik.nn.model.ModelStructure.RegionStep;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayDeque;
import java.util.BitSet;
import java.util.Comparator;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.UUID;

/** Resolves authored shape-only references before retyping a native graph. */
final class DescriptorConstants {
    private DescriptorConstants() {}

    static boolean isFill(ModelStructure use) {
        var kind = use.layer().kind();
        return use.attributes().containsKey("transformPrecision") && (kind.equals("zerosLike") || kind.equals("onesLike"));
    }

    static Map<List<GraphEdit.Region>, Map<NodeId, GraphEdit.DescriptorRecipe>> index(Model.Source source) {
        Map<List<GraphEdit.Region>, Map<NodeId, GraphEdit.DescriptorRecipe>> recipes = null;
        Map<Graph, AuthoredPorts> producerIndexes = null;
        Map<Graph, int[]> consumers = null;
        Map<List<RegionStep>, BitSet> declared = null;
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(source.structure());
        while (!pending.isEmpty()) {
            var use = pending.removeFirst();
            pending.addAll(use.children());
            boolean fill = isFill(use);
            boolean recurrence = "sequence".equals(use.attributes().get("outputRole"))
                    && ("false".equals(use.attributes().get("lengthAware")) || "ZERO".equals(use.attributes().get("initialState")))
                    && use.anchor().isPresent() && switch (use.layer().kind()) {
                        case "RNN", "GRU", "LSTM", "RNNScan", "GRUScan", "LSTMScan" -> true;
                        default -> false;
                    };
            if (!fill && !recurrence) continue;
            if (recipes == null) {
                recipes = new HashMap<>();
                producerIndexes = new IdentityHashMap<>();
            }
            var anchor = use.anchor().orElseThrow();
            var graph = AuthoredModelEdit.region(source.graph(), anchor.region());
            var ports = producerIndexes.computeIfAbsent(graph, AuthoredPorts::new);
            var result = ports.producer(anchor.result());
            var local = recipes.computeIfAbsent(scope(anchor.region()), ignored -> new HashMap<>());
            if (recurrence) {
                if (consumers == null) {
                    consumers = new IdentityHashMap<>();
                    declared = new HashMap<>();
                    indexAnchors(source.structure(), declared);
                }
                indexRecurrentControls(use, graph, ports, result,
                        consumers.computeIfAbsent(graph, DescriptorConstants::consumers),
                        declared.get(anchor.region()), local);
            } else {
                var marker = marker(use).anchor().orElseThrow();
                if (!anchor.region().equals(marker.region()) || result == null)
                    throw new IllegalArgumentException("Invalid descriptor boundary for " + use.layer().name());
                boolean ones = use.layer().kind().equals("onesLike");
                local.put(result.id(), new GraphEdit.DescriptorRecipe(marker.result(), descriptor -> recipe(descriptor, ones)));
            }
        }
        if (recipes == null) return Map.of();
        recipes.values().removeIf(Map::isEmpty);
        return recipes;
    }

    private static void indexRecurrentControls(ModelStructure use, Graph graph, AuthoredPorts ports, GraphNode result,
                                               int[] consumers, BitSet declared, Map<NodeId, GraphEdit.DescriptorRecipe> recipes) {
        // The authored factory declaration supplies the meaning. The primitive and its exact
        // operands prove where (and whether) those implicit values still occur in the graph.
        if (result == null || !(result.operation() instanceof GraphOperation.Primitive primitive)
                || !result.outputs().getFirst().equals(use.anchor().orElseThrow().result())) return;
        var attributes = use.attributes();
        boolean full = "false".equals(attributes.get("lengthAware"));
        boolean zero = "ZERO".equals(attributes.get("initialState"));
        if (!full && !"true".equals(attributes.get("lengthAware"))
                || !zero && !"INPUT".equals(attributes.get("initialState"))) return;
        var kind = use.layer().kind();
        var direction = switch (primitive.operation()) {
            case StructuredOperation.Rnn r when kind.equals(full ? "RNN" : "RNNScan") -> r.direction();
            case StructuredOperation.Gru r when kind.equals(full ? "GRU" : "GRUScan") -> r.direction();
            case StructuredOperation.Lstm r when kind.equals(full ? "LSTM" : "LSTMScan") -> r.direction();
            default -> null;
        };
        if (direction == null || !direction.name().equals(attributes.get("direction"))) return;
        var logical = ports.inputs(use);
        var inputs = use.layer().inputs();
        if (logical.isEmpty() || logical.size() != inputs.size()) return;
        for (int i = 0; i < logical.size(); i++)
            if (!graph.value(logical.get(i)).descriptor().equals(inputs.get(i))) return;

        var reference = result.inputs().getFirst();
        var shape = graph.value(reference).descriptor().shape();
        long batch = shape.dimension(1).staticSize().orElseThrow();
        long hidden = graph.value(result.outputs().get(1)).descriptor().shape().dimension(1).staticSize().orElseThrow();
        if (!Long.toString(hidden).equals(attributes.get("hiddenSize"))) return;
        if (full) {
            var constant = privateFull(ports, result.inputs().get(1), consumers, declared, false);
            var value = ScalarValue.int64(shape.dimension(0).staticSize().orElseThrow());
            if (constant != null && fullOperation(constant).equals(new Operation.Full(Shape.of(batch), value)))
                recipes.put(constant.id(), new GraphEdit.DescriptorRecipe(reference, descriptor -> {
                    var next = recurrentShape(descriptor);
                    long time = next.dimension(0).staticSize().orElseThrow();
                    return capture(Tensor.full(Shape.ofDimensions(next.dimension(1)), ScalarValue.int64(time)));
                }));
        }
        if (zero) {
            int stateEnd = primitive.operation() instanceof StructuredOperation.Lstm ? 4 : 3;
            var expected = Shape.of(batch, hidden);
            for (int state = 2; state < stateEnd; state++) {
                var constant = privateFull(ports, result.inputs().get(state), consumers, declared, true);
                if (constant == null) continue;
                var fill = fullOperation(constant);
                var value = fill.value();
                if (fill.shape().equals(expected) && value.dataType().isFloating()
                        && value.equals(ScalarValue.zero(value.dataType())))
                    recipes.put(constant.id(), new GraphEdit.DescriptorRecipe(reference, descriptor -> {
                        long nextBatch = recurrentShape(descriptor).dimension(1).staticSize().orElseThrow();
                        return capture(Tensor.full(Shape.of(nextBatch, hidden), value));
                    }));
            }
        }
    }

    private static GraphNode privateFull(AuthoredPorts ports, ValueId operand, int[] consumers, BitSet declared, boolean cast) {
        while (consumers[operand.value()] == 1 && !declared.get(operand.value())) {
            var node = ports.producer(operand);
            if (node == null || !(node.operation() instanceof GraphOperation.Primitive primitive)) return null;
            if (primitive.operation() instanceof Operation.Full) return node;
            if (!cast || !(primitive.operation() instanceof Operation.Cast)) return null;
            operand = node.inputs().getFirst();
        }
        return null;
    }

    private static Operation.Full fullOperation(GraphNode node) {
        return (Operation.Full) ((GraphOperation.Primitive) node.operation()).operation();
    }

    private static Shape recurrentShape(TensorDescriptor descriptor) {
        var shape = descriptor.shape();
        if (!shape.isFullyStatic() || shape.rank() != 3)
            throw new IllegalArgumentException("Recurrence controls require a static time-major rank-three input");
        return shape;
    }

    private static void indexAnchors(ModelStructure use, Map<List<RegionStep>, BitSet> result) {
        use.anchor().ifPresent(anchor -> result.computeIfAbsent(anchor.region(), ignored -> new BitSet()).set(anchor.result().value()));
        for (var child : use.children()) indexAnchors(child, result);
    }

    private static int[] consumers(Graph graph) {
        var counts = new int[graph.values().size()];
        for (var output : graph.outputs()) counts[output.value()]++;
        for (var node : graph.nodes())
            for (var input : node.inputs()) counts[input.value()]++;
        return counts;
    }

    static Model.Source compact(Model.Source before, Model.Source edited, Map<List<RegionStep>, BitSet> stale) {
        var work = new ArrayDeque<ModelStructure>();
        work.add(before.structure());
        Map<Graph, AuthoredPorts> producerIndexes = new IdentityHashMap<>();
        Map<UUID, ModelStructure> revisedUses = null;
        while (!work.isEmpty()) {
            var use = work.removeFirst();
            work.addAll(use.children());
            if (!isFill(use)) continue;
            var anchor = use.anchor().orElseThrow();
            var desc = use.layer().outputs().getFirst();
            if (desc.encodedDataType().isEmpty() && desc.narrowInteger().isEmpty()) continue;
            var local = AuthoredModelEdit.region(before.graph(), anchor.region());
            var ports = producerIndexes.computeIfAbsent(local, AuthoredPorts::new);
            var prior = ingredient(ports, anchor.result());
            if (prior == null) continue;
            if (revisedUses == null) {
                revisedUses = new HashMap<>();
                indexUses(edited.structure(), revisedUses);
            }
            var revisedUse = revisedUses.get(use.useId().orElseThrow());
            if (revisedUse.layer().outputs().equals(use.layer().outputs())) continue;
            stale.computeIfAbsent(revisedUse.anchor().orElseThrow().region(), ignored -> new BitSet())
                    .set(prior.outputs().getFirst().value());
        }
        if (stale.isEmpty()) return edited;
        // A parent compaction can renumber the owner of a descendant scope, but not vice versa.
        var deepest = stale.keySet().stream().sorted(Comparator.comparingInt(List<RegionStep>::size).reversed()).toList();
        for (var path : deepest) edited = UnaryFragmentEdit.prune(edited, path, stale.get(path));
        return edited;
    }

    private static void indexUses(ModelStructure use, Map<UUID, ModelStructure> result) {
        use.useId().ifPresent(id -> result.put(id, use));
        for (var child : use.children()) indexUses(child, result);
    }

    static GraphNode ingredient(AuthoredPorts ports, ValueId fill) {
        var result = ports.producer(fill);
        if (result != null && result.operation() instanceof GraphOperation.Primitive primitive
                && (primitive.operation() instanceof IndexOperation.EncodedCast
                    || primitive.operation() instanceof IndexOperation.NarrowIntegerCast)) {
            var full = ports.producer(result.inputs().getFirst());
            if (full != null && full.operation() instanceof GraphOperation.Primitive p
                    && p.operation() instanceof Operation.Full) return full;
        }
        return null;
    }

    static List<GraphEdit.Region> scope(List<RegionStep> path) {
        return path.stream().map(step -> new GraphEdit.Region(step.enclosingNode(), step.regionName())).toList();
    }

    static Model.Source reconnect(Model.Source source, ModelStructure use, Anchor reference) {
        if (!isFill(use)) throw new IllegalArgumentException("Expected an authored descriptor-only fill");
        Objects.requireNonNull(reference, "reference");
        var marker = marker(use);
        var anchor = marker.anchor().orElseThrow();
        if (!anchor.region().equals(reference.region()))
            throw new IllegalArgumentException("Reference belongs to a different graph region");
        var inlet = AuthoredModelEdit.find(source, marker.useId().orElseThrow());
        if (!(inlet.node().operation() instanceof GraphOperation.Alias))
            throw new IllegalArgumentException("Missing descriptor reference alias");
        if (inlet.node().inputs().equals(List.of(reference.result()))) return source;
        return AuthoredModelEdit.replace(source, inlet, inlet.node().operation(), List.of(reference.result()));
    }

    static List<TensorDescriptor> inputs(ModelStructure use, Graph local) {
        return List.of(local.value(marker(use).anchor().orElseThrow().result()).descriptor());
    }

    private static ModelStructure marker(ModelStructure use) {
        return use.children().stream().filter(child -> child.layer().kind().equals("ScopeInput")).findFirst()
                .orElseThrow(() -> new IllegalArgumentException("Missing descriptor inlet for " + use.layer().name()));
    }

    private static Graph recipe(TensorDescriptor reference, boolean ones) {
        var abstractInput = Tensor.input(reference);
        var value = ones ? CreationOps.onesLike(abstractInput) : CreationOps.zerosLike(abstractInput);
        return capture(value);
    }

    private static Graph capture(Tensor value) {
        return GraphCapture.capture(CaptureRequest.forward(List.of(value))).graph();
    }
}
