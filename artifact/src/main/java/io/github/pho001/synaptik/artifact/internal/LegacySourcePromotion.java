package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelMetadata;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import io.github.pho001.synaptik.state.StateSchema;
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

    private LegacySourcePromotion() {}

    public static ModelArtifact promote(ModelArtifact artifact) throws IOException {
        var saved = artifact.program();
        var tree = saved.structure().orElse(null);
        if (tree == null) return artifact;
        if (artifact.runSection().isPresent()) {
            throw new IOException("Promoting the definition changes the model identity; migrate its continuation through the runner");
        }
        var schema = saved.inference().schema();
        var precision = capturedPrecision(tree, schema);
        if (precision.isPresent() || isCustomPlaceholder(tree, schema)) {
            var captured = new ModelProgram(saved.tensorInference(), saved.training(), saved.dimensions(), saved.evaluation(),
                    Optional.empty(), saved.portNames(), saved.metadata(), saved.inputDefaults(), saved.annotations(),
                    saved.structuredInference(), saved.statefulTraining());
            return new ModelArtifact(CapturedPrecision.retain(captured, precision), artifact.state(), artifact.storedValues());
        }
        try {
            expanded(tree, new IdentityHashMap<>(), MAX_EXPANDED_LAYERS, MAX_LAYER_DEPTH);
            var definition = RevisionModels.importDefinition(artifact);
            var model = RevisionModels.buildForPromotion(definition);
            var authored = model.source().orElseThrow(() -> new IllegalArgumentException("no authored source for " + tree.layer().kind()));
            if (!RevisionCapture.matches(model, saved.inference())) {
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
            var metadata = workbenchMetadata(saved.metadata(), tree, source.structure());
            var promoted = new ModelProgram(saved.tensorInference(), saved.training(), saved.dimensions(), saved.evaluation(),
                    Optional.empty(), saved.portNames(), metadata, saved.inputDefaults(), saved.annotations(),
                    saved.structuredInference(), saved.statefulTraining(), Optional.of(source),
                    Optional.of(ProgramSections.phaseOrigins(saved, source)));
            return new ModelArtifact(promoted, artifact.state(), artifact.storedValues());
        } catch (IllegalArgumentException | UnsupportedOperationException | ArithmeticException | IndexOutOfBoundsException failure) {
            throw new IOException("Cannot promote legacy NN definition " + tree.layer().name() + ": " + failure.getMessage(), failure);
        }
    }

    // V22 Workbench stored presentation in the legacy root. V23 layout follows stable use IDs.
    private static Optional<ModelMetadata> workbenchMetadata(Optional<ModelMetadata> existing, ModelStructure legacy,
                                                             ModelStructure authored) {
        var attributes = legacy.attributes();
        if (attributes.keySet().stream().noneMatch(key -> key.startsWith("workbench."))) return existing;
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
                    || key.equals(WORKBENCH_POSITION + "output") || key.startsWith(WORKBENCH_FEATURES)) {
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
            var repeat = RevisionModels.repeatOptions(node, RevisionLayers.options(node), true);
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
