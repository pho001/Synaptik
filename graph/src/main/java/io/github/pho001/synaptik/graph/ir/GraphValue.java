package io.github.pho001.synaptik.graph.ir;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.Objects;

/**
 * An immutable logical value without storage or frontend provenance. A descriptor
 * describes dtype and shape, not numerical contents.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
 *
 * @param id index in the owning graph, independent of node indices
 * @param descriptor logical dtype and possibly symbolic shape
 */
public record GraphValue(ValueId id, TensorDescriptor descriptor) {
    /**
     * Creates a logical value definition.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param id non-null local value index
     * @param descriptor non-null dtype and shape metadata
     * @throws NullPointerException if either argument is null
     */
    public GraphValue {
        Objects.requireNonNull(id, "id");
        Objects.requireNonNull(descriptor, "descriptor");
    }
}
