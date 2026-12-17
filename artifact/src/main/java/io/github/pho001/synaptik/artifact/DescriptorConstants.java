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
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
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
        var pending = new ArrayDeque<ModelStructure>();
        pending.add(source.structure());
        while (!pending.isEmpty()) {
            var use = pending.removeFirst();
            pending.addAll(use.children());
            if (!isFill(use)) continue;
            if (recipes == null) {
                recipes = new HashMap<>();
                producerIndexes = new IdentityHashMap<>();
            }
            var anchor = use.anchor().orElseThrow();
            var graph = AuthoredModelEdit.region(source.graph(), anchor.region());
            var ports = producerIndexes.computeIfAbsent(graph, AuthoredPorts::new);
            var result = ports.producer(anchor.result());
            var marker = marker(use).anchor().orElseThrow();
            if (!anchor.region().equals(marker.region()) || result == null)
                throw new IllegalArgumentException("Invalid descriptor boundary for " + use.layer().name());
            boolean ones = use.layer().kind().equals("onesLike");
            recipes.computeIfAbsent(scope(anchor.region()), ignored -> new HashMap<>()).put(result.id(),
                    new GraphEdit.DescriptorRecipe(marker.result(), descriptor -> recipe(descriptor, ones)));
        }
        return recipes == null ? Map.of() : recipes;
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
        return GraphCapture.capture(CaptureRequest.forward(List.of(value))).graph();
    }
}
