package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.graph.ir.NodeId;
import io.github.pho001.synaptik.graph.ir.ValueId;
import io.github.pho001.synaptik.state.StateEntry;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.UUID;

/**
 * Immutable, ordered description of named model uses, not a second execution graph.
 * In an authored source, supported uses refer to graph values through anchors.
 * A custom Java definition may supply a detached description without claiming executable edges.
 *
 * <p>Copies ordered children and descriptive attributes; no execution edges are inferred for custom leaves.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
 * @param layer captured layer boundary metadata; inspection never invokes the symbolic definition
 * @param children ordered declared child inspection nodes; opaque custom definitions need not expose internal operation edges
 * @param attributes descriptive string configuration metadata, not inferred executable wiring or runtime values
 * @param useId stable identity of an authored use or organizational group, absent on a detached description
 * @param stateUses local authored roles mapped to canonical state slots
 * @param anchor authored result, absent for organizational groups and detached descriptions
 */
public record ModelStructure(LayerInfo layer, List<ModelStructure> children, Map<String, String> attributes,
                             Optional<UUID> useId, List<StateUse> stateUses, Optional<Anchor> anchor) {
    /**
     * Validates and snapshots this immutable declaration and its explicit configuration.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     */
    public ModelStructure {
        Objects.requireNonNull(layer, "layer");
        children = List.copyOf(children);
        attributes = Map.copyOf(attributes);
        Objects.requireNonNull(useId, "useId");
        stateUses = List.copyOf(stateUses);
        Objects.requireNonNull(anchor, "anchor");
        if (useId.isEmpty() && (anchor.isPresent() || !stateUses.isEmpty()))
            throw new IllegalArgumentException("Authored metadata requires a use ID");
    }

    /**
     * Creates a detached description with no authored graph references.
     * @param layer declared layer boundary
     * @param children ordered child inspection nodes
     * @param attributes descriptive configuration metadata
     */
    public ModelStructure(LayerInfo layer, List<ModelStructure> children, Map<String, String> attributes) {
        this(layer, children, attributes, Optional.empty(), List.of(), Optional.empty());
    }

    /**
     * A use's local state role and its canonical slot in the source.
     * @param role local role of the state at this use
     * @param slot canonical name of the shared or owned slot
     */
    public record StateUse(String role, String slot) {
        /** Validates the local role and canonical name. */
        public StateUse {
            StateEntry.validateName(role);
            StateEntry.validateName(slot);
        }
    }

    /**
     * An anchored output within one graph region.
     * @param region ordered steps into nested regions, empty at the root
     * @param result value ID local to the addressed region
     */
    public record Anchor(List<RegionStep> region, ValueId result) {
        /** Freezes the region path. */
        public Anchor {
            region = List.copyOf(region);
            Objects.requireNonNull(result, "result");
        }
    }

    /**
     * One step from an enclosing operation to a named region.
     * @param enclosingNode node ID local to the enclosing graph
     * @param regionName name of the region, such as {@code whenTrue}
     */
    public record RegionStep(NodeId enclosingNode, String regionName) {
        /** Validates the enclosing node and region name. */
        public RegionStep {
            Objects.requireNonNull(enclosingNode, "enclosingNode");
            Objects.requireNonNull(regionName, "regionName");
        }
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
                children.stream().map(child -> child.rebase(prefix, stateNames)).toList(),
                AuthoredLinear.rebaseSlotRecipes(Model.withoutTrainableOrder(attributes), stateNames),
                useId, stateUses.stream().map(use -> {
                    String slot = stateNames.get(use.slot());
                    if (slot == null) throw new IllegalArgumentException("Missing canonical state mapping: " + use.slot());
                    return new StateUse(use.role(), slot);
                }).toList(), anchor);
    }
}
