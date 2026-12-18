package io.github.pho001.synaptik.artifact.internal;

import io.github.pho001.synaptik.artifact.ModelArtifact;
import io.github.pho001.synaptik.artifact.ModelProgram;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.nn.model.ModelStructure;
import java.io.IOException;
import java.util.ArrayList;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.Optional;

/** Promotes a reconstructed legacy definition without replacing the saved executable phases. */
public final class LegacySourcePromotion {
    private static final int MAX_EXPANDED_LAYERS = 65_536;
    private static final int MAX_LAYER_DEPTH = 256;

    private LegacySourcePromotion() {}

    public static ModelArtifact promote(ModelArtifact artifact) throws IOException {
        var saved = artifact.program();
        var tree = saved.structure().orElse(null);
        if (tree == null) return artifact;
        if (artifact.runSection().isPresent()) {
            throw new IOException("Promoting the definition changes the model identity; migrate its continuation through the runner");
        }
        if (RevisionCapture.isCustomPlaceholder(tree, saved.inference().schema())) {
            var captured = new ModelProgram(saved.tensorInference(), saved.training(), saved.dimensions(), saved.evaluation(),
                    Optional.empty(), saved.portNames(), saved.metadata(), saved.inputDefaults(), saved.annotations(),
                    saved.structuredInference(), saved.statefulTraining());
            return new ModelArtifact(captured, artifact.state(), artifact.storedValues());
        }
        try {
            expanded(tree, new IdentityHashMap<>(), MAX_EXPANDED_LAYERS, MAX_LAYER_DEPTH);
            var model = RevisionModels.buildForPromotion(RevisionModels.importDefinition(artifact));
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
            var source = new Model.Source(authored.computation(), authored.structure(), authored.precision(), ports,
                    saved.outputNames(), authored.modeInputIndex(), authored.stateSlots());
            var promoted = new ModelProgram(saved.tensorInference(), saved.training(), saved.dimensions(), saved.evaluation(),
                    Optional.empty(), saved.portNames(), saved.metadata(), saved.inputDefaults(), saved.annotations(),
                    saved.structuredInference(), saved.statefulTraining(), Optional.of(source),
                    Optional.of(ProgramSections.phaseOrigins(saved, source)));
            return new ModelArtifact(promoted, artifact.state(), artifact.storedValues());
        } catch (IllegalArgumentException | UnsupportedOperationException | ArithmeticException | IndexOutOfBoundsException failure) {
            throw new IOException("Cannot promote legacy NN definition " + tree.layer().name() + ": " + failure.getMessage(), failure);
        }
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
