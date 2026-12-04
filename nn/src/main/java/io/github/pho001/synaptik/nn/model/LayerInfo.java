package io.github.pho001.synaptik.nn.model;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.List;
import java.util.Objects;

/**
 * Immutable frontend metadata; names refer to canonical entries in the model state schema.
 *
 * <p>Captures the declared logical boundary and canonical state references; it owns no runtime buffers.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
 * @param name stable slash-separated layer/state path; imported children use this as their composition scope
 * @param kind human-readable declared layer family, not a backend kernel or compiler instruction name
 * @param inputs ordered logical input dtype/shape descriptors of this declared inspection boundary
 * @param outputs ordered logical output dtype/shape descriptors of this declared inspection boundary
 * @param stateNames canonical schema paths referenced by this layer, including shared entries; inspection does not create aliases or storage
 */
public record LayerInfo(String name, String kind, List<TensorDescriptor> inputs,
                        List<TensorDescriptor> outputs, List<String> stateNames) {
    /**
     * Validates and snapshots this immutable declaration and its explicit configuration.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="metadataInspection"}
     */
    public LayerInfo {
        Objects.requireNonNull(name, "name");
        Objects.requireNonNull(kind, "kind");
        inputs = List.copyOf(inputs);
        outputs = List.copyOf(outputs);
        stateNames = List.copyOf(stateNames);
    }
}
