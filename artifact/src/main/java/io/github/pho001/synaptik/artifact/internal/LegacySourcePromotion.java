package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ArtifactMigration.Archive;
import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.graph.capture.StatefulGraph;
import io.github.pho001.synaptik.graph.ir.Graph;
import io.github.pho001.synaptik.graph.ir.GraphOperation;
import io.github.pho001.synaptik.graph.ir.GraphRegion;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateSchema;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.trace.TraceContext;
import java.io.IOException;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

/** Promotes a reconstructed legacy definition without replacing the saved executable phases. */
public final class LegacySourcePromotion {
    private static final int MAX_EXPANDED_LAYERS = 65_536;
    private static final int MAX_LAYER_DEPTH = 256;
    private static final String WORKBENCH_DIRECTION = "workbench.direction";
    private static final String WORKBENCH_POSITION = "workbench.position/";
    private static final String WORKBENCH_LAYER = WORKBENCH_POSITION + "layer/";
    private static final String WORKBENCH_FEATURES = "workbench.features/";
    private static final String STUDIO_LOSS = "studio.training.loss";
    private static final String STUDIO_OUTPUT = "studio.training.output";

    private LegacySourcePromotion() {}

    public static ModelArtifact promote(Archive archive) throws IOException {
        var artifact = archive.model();
        var saved = artifact.program();
        var tree = archive.hierarchy().orElse(null);
        if (tree == null) return artifact;
        if (artifact.runSection().isPresent()) {
            throw new IOException("Promoting the definition changes the model identity; migrate its continuation through the runner");
        }
        var schema = saved.inference().schema();
        var precision = capturedPrecision(tree, schema);
        if (precision.isPresent()) {
            var captured = new ModelProgram(saved.tensorInference(), saved.training(), saved.dimensions(), saved.evaluation(),
                    saved.portNames(), saved.metadata(), saved.inputDefaults(), saved.annotations(),
                    saved.structuredInference(), saved.statefulTraining());
            return new ModelArtifact(CapturedPrecision.retain(captured, precision), artifact.state(), artifact.storedValues());
        }
        if (isCustomPlaceholder(tree, schema)) return artifact;
        try {
            expanded(tree, new IdentityHashMap<>(), MAX_EXPANDED_LAYERS, MAX_LAYER_DEPTH);
            var definition = RevisionModels.importDefinition(artifact, tree);
            var model = RevisionModels.buildForPromotion(definition);
            var authored = model.source().orElseThrow(() -> new IllegalArgumentException("no authored source for " + tree.layer().kind()));
            if (!matchesInference(model, saved.inference())) {
                throw new IllegalArgumentException("the authored source does not reproduce the saved inference");
            }
            var ports = new ArrayList<Model.DataInput>(authored.inputs().size());
            var inputNames = saved.inputNames();
            for (int i = 0; i < authored.inputs().size(); i++) {
                var port = authored.inputs().get(i);
                ports.add(new Model.DataInput(inputNames.get(i), port.graphInputIndex(), port.policy()));
            }
            var structure = RevisionInitialization.promote(model, definition, authored);
            var source = new Model.Source(authored.computation(), structure, authored.precision(), ports,
                    saved.outputNames(), authored.modeInputIndex(), authored.stateSlots());
            var metadata = promoteEditorMetadata(saved.metadata(), tree, source.structure());
            var promoted = new ModelProgram(saved.tensorInference(), saved.training(), saved.dimensions(), saved.evaluation(),
                    saved.portNames(), metadata, saved.inputDefaults(), saved.annotations(),
                    saved.structuredInference(), saved.statefulTraining(), Optional.of(source),
                    Optional.of(ProgramSections.phaseOrigins(saved, source)));
            return new ModelArtifact(promoted, artifact.state(), artifact.storedValues());
        } catch (IllegalArgumentException | UnsupportedOperationException | ArithmeticException | IndexOutOfBoundsException failure) {
            throw new IOException("Cannot promote legacy NN definition " + tree.layer().name() + ": " + failure.getMessage(), failure);
        }
    }

    private static boolean matchesInference(Model model, StatefulGraph saved) {
        if (!model.schema().equals(saved.schema())) return false;
        var actual = RevisionCapture.inferenceGraph(model, TraceContext.disabled());
        return actual.equals(saved) || actual.bindings().equals(saved.bindings())
                && actual.forwardOutputCount() == saved.forwardOutputCount()
                && actual.graph().forwardOutputs().equals(saved.graph().forwardOutputs())
                && actual.graph().gradients().equals(saved.graph().gradients())
                && sameStaticSelections(actual.graph().graph(), saved.graph().graph());
    }

    // A legacy LastTimeStep was saved with the absolute index. A demonstrably
    // equivalent negative index must not hide an otherwise reconstructible hierarchy.
    private static boolean sameStaticSelections(Graph first, Graph second) {
        if (first == second) return true;
        if (!first.values().equals(second.values()) || !first.inputs().equals(second.inputs())
                || !first.outputs().equals(second.outputs()) || first.nodes().size() != second.nodes().size()) return false;
        for (int i = 0; i < first.nodes().size(); i++) {
            var left = first.nodes().get(i);
            var right = second.nodes().get(i);
            if (left.equals(right)) continue;
            if (!left.inputs().equals(right.inputs()) || !left.outputs().equals(right.outputs())) return false;
            var prior = right.operation();
            switch (left.operation()) {
                case GraphOperation.Primitive p when p.operation() instanceof IndexOperation.Select a -> {
                    if (!(prior instanceof GraphOperation.Primitive q) || !(q.operation() instanceof IndexOperation.Select b)
                            || a.axis() != b.axis()) return false;
                    var shape = first.value(left.inputs().getFirst()).descriptor().shape();
                    if (!shape.isRanked()) return false;
                    int axis = shape.normalizeAxis(a.axis());
                    var extent = shape.dimension(axis);
                    if (!extent.isStatic() || IndexInference.normalizeSelectIndex(extent, axis, a.index())
                            != IndexInference.normalizeSelectIndex(extent, axis, b.index())) return false;
                }
                case GraphOperation.If a -> {
                    if (!(prior instanceof GraphOperation.If b) || !sameStaticSelections(a.whenTrue(), b.whenTrue())
                            || !sameStaticSelections(a.whenFalse(), b.whenFalse())) return false;
                }
                case GraphOperation.While a -> {
                    if (!(prior instanceof GraphOperation.While b) || a.carryCount() != b.carryCount()
                            || !sameStaticSelections(a.condition(), b.condition())
                            || !sameStaticSelections(a.body(), b.body())) return false;
                }
                case GraphOperation.Scan a -> {
                    if (!(prior instanceof GraphOperation.Scan b) || a.carryCount() != b.carryCount()
                            || a.sequenceCount() != b.sequenceCount() || a.invariantCount() != b.invariantCount()
                            || a.emissionCount() != b.emissionCount() || a.reverse() != b.reverse()
                            || a.lengthAware() != b.lengthAware() || a.rowCarryCount() != b.rowCarryCount()
                            || !a.sequenceRowAxes().equals(b.sequenceRowAxes()) || !a.activity().equals(b.activity())
                            || !sameStaticSelections(a.body(), b.body())) return false;
                }
                default -> { return false; }
            }
        }
        return true;
    }

    private static boolean sameStaticSelections(GraphRegion first, GraphRegion second) {
        return first.results().equals(second.results()) && first.residuals().equals(second.residuals())
                && sameStaticSelections(first.graph(), second.graph());
    }

    // Old editors stored their presentation and selected objective on the legacy root.
    private static Optional<ModelMetadata> promoteEditorMetadata(Optional<ModelMetadata> existing, ModelStructure legacy,
                                                                  ModelStructure authored) {
        var attributes = legacy.attributes();
        if (attributes.keySet().stream().noneMatch(key -> key.startsWith("workbench."))
                && !attributes.containsKey(STUDIO_LOSS) && !attributes.containsKey(STUDIO_OUTPUT)) return existing;
        var properties = new LinkedHashMap<String, String>();
        existing.ifPresent(metadata -> properties.putAll(metadata.properties()));
        int originalSize = properties.size();
        var names = new HashMap<String, UUID>();
        var ambiguous = new HashSet<String>();
        if (attributes.keySet().stream().anyMatch(key -> key.startsWith(WORKBENCH_LAYER))) {
            for (var use : authored.children()) {
                var id = use.useId().orElse(null);
                if (id == null) continue;
                var name = use.layer().name();
                if (names.putIfAbsent(name, id) != null) ambiguous.add(name);
            }
        }
        attributes.forEach((key, value) -> {
            if (key.startsWith(WORKBENCH_LAYER)) {
                var name = key.substring(WORKBENCH_LAYER.length());
                var id = names.get(name);
                if (id != null && !ambiguous.contains(name)) properties.putIfAbsent(WORKBENCH_POSITION + "use/" + id, value);
            } else if (key.equals(WORKBENCH_DIRECTION) || key.equals(WORKBENCH_POSITION + "input")
                    || key.equals(WORKBENCH_POSITION + "output") || key.startsWith(WORKBENCH_FEATURES)
                    || key.equals(STUDIO_LOSS) || key.equals(STUDIO_OUTPUT)) {
                properties.putIfAbsent(key, value);
            }
        });
        if (properties.size() == originalSize) return existing;
        if (existing.isEmpty()) return Optional.of(new ModelMetadata("", "", "", "", 0, "", properties, "", Map.of()));
        var saved = existing.orElseThrow();
        return Optional.of(new ModelMetadata(saved.graphName(), saved.producerName(), saved.producerVersion(),
                saved.sourceDomain(), saved.sourceVersion(), saved.document(), properties, saved.graphDocument(), saved.graphProperties()));
    }

    private static Optional<PrecisionPolicy> capturedPrecision(ModelStructure tree, StateSchema schema) {
        if (!tree.layer().kind().equals("Captured") || !tree.layer().name().equals("captured")
                || !isDescriptionLeaf(tree, schema)) return Optional.empty();
        // Pre-V23 output projection saved this synthetic scope only to retain its precision.
        var attributes = tree.attributes();
        int outputs = tree.layer().outputs().size();
        if (attributes.size() != outputs + 1) return Optional.empty();
        for (int i = 0; i < outputs; i++)
            if (!("captured:" + i).equals(attributes.get("output/" + i))) return Optional.empty();
        return CapturedPrecision.parse(attributes.get("precision"));
    }

    private static boolean isCustomPlaceholder(ModelStructure tree, StateSchema schema) {
        var layer = tree.layer();
        return layer.kind().equals("Custom") && layer.name().equals("model")
                && tree.attributes().isEmpty() && isDescriptionLeaf(tree, schema);
    }

    private static boolean isDescriptionLeaf(ModelStructure tree, StateSchema schema) {
        if (!tree.children().isEmpty() || !tree.stateUses().isEmpty() || tree.useId().isPresent() || tree.anchor().isPresent())
            return false;
        // Generated descriptions list all state slots in canonical order, not a caller's selection.
        var names = tree.layer().stateNames();
        var entries = schema.entries();
        if (names.size() != entries.size()) return false;
        for (int i = 0; i < entries.size(); i++)
            if (!names.get(i).equals(entries.get(i).name())) return false;
        return true;
    }

    private record Extent(int layers, int depth) {}

    private static Extent expanded(ModelStructure node, Map<ModelStructure, Extent> seen, int limit, int depth)
            throws IOException {
        if (depth < 1) throw new IOException("Legacy NN hierarchy exceeds the layer depth limit at " + node.layer().name());
        if (limit < 1) throw new IOException("Legacy NN hierarchy exceeds the expanded layer limit at " + node.layer().name());
        var extent = seen.get(node);
        if (extent != null) {
            if (extent.layers() > limit)
                throw new IOException("Legacy NN hierarchy exceeds the expanded layer limit at " + node.layer().name());
            if (extent.depth() > depth)
                throw new IOException("Legacy NN hierarchy exceeds the layer depth limit at " + node.layer().name());
            return extent;
        }
        int layers = 1;
        int height = 1;
        for (var child : node.children()) {
            var branch = expanded(child, seen, limit - layers, depth - 1);
            layers += branch.layers();
            height = Math.max(height, 1 + branch.depth());
        }
        if (node.layer().kind().equals("Repeat")) {
            var repeat = RevisionModels.repeatOptions(node, RevisionLayers.options(node));
            if (repeat.shared() && repeat.count() > 0) {
                int body = seen.get(node.children().getFirst()).layers();
                if (repeat.count() > (limit - 1) / body)
                    throw new IOException("Legacy NN hierarchy exceeds the expanded layer limit at " + node.layer().name());
                layers = Math.max(layers, 1 + repeat.count() * body);
            }
        }
        extent = new Extent(layers, height);
        seen.put(node, extent);
        return extent;
    }
}
