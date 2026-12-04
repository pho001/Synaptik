package io.github.pho001.synaptik.graph.ir;

/**
 * A dense, zero-based value index local to one {@link Graph}; not a node index,
 * runtime buffer ID or globally unique tensor identity. A region starts its own index space.
 * For example, {@code graph.value(new ValueId(0))} looks up local value zero.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
 *
 * @param value nonnegative position in the owning graph's value list
 */
public record ValueId(int value) {
    /**
     * Creates a graph-local value index.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param value nonnegative value-list position
     * @throws IllegalArgumentException if the index is negative
     */
    public ValueId {
        if (value < 0) throw new IllegalArgumentException("value ID must be nonnegative");
    }
}
