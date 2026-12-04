package io.github.pho001.synaptik.nn.model;

import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Immutable, ordered frontend inspection tree, not an inferred execution graph.
 * Opaque custom definitions remain leaves; attributes describe only explicitly declared structure.
 *
 * <p>Copies ordered children and descriptive attributes; no execution edges are inferred for custom leaves.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
 * @param layer captured layer boundary metadata; inspection never invokes the symbolic definition
 * @param children ordered declared child inspection nodes; opaque custom definitions need not expose internal operation edges
 * @param attributes descriptive string configuration metadata, not inferred executable wiring or runtime values
 */
public record ModelStructure(LayerInfo layer, List<ModelStructure> children, Map<String, String> attributes) {
    /**
     * Validates and snapshots this immutable declaration and its explicit configuration.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     */
    public ModelStructure {
        Objects.requireNonNull(layer, "layer");
        children = List.copyOf(children);
        attributes = Map.copyOf(attributes);
    }

    /**
     * Prefixes every layer name and resolves every state reference to its enclosing canonical name.
     * The prefix is used verbatim (include a trailing slash for a scope); attributes are unchanged.
     * Every referenced state must have an explicit mapping, including shared references.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     * @param prefix layer-name prefix used verbatim; include a trailing slash when creating a nested scope
     * @param stateNames complete old-to-new canonical state-name mapping, including every state referenced by this node or any child
     * @return the declared metadata or immutable result described above; obtaining it does not execute tensor expressions
     */
    public ModelStructure rebase(String prefix, Map<String, String> stateNames) {
        Objects.requireNonNull(prefix, "prefix");
        Objects.requireNonNull(stateNames, "stateNames");
        List<String> reboundNames = layer.stateNames().stream().map(name -> {
            String rebound = stateNames.get(name);
            if (rebound == null) throw new IllegalArgumentException("Missing canonical state mapping: " + name);
            return rebound;
        }).toList();
        LayerInfo rebound = new LayerInfo(prefix + layer.name(), layer.kind(), layer.inputs(), layer.outputs(),
                reboundNames);
        return new ModelStructure(rebound,
                children.stream().map(child -> child.rebase(prefix, stateNames)).toList(), attributes);
    }
}
