package io.github.pho001.synaptik.graph.ir;

/**
 * A dense, zero-based node index local to one {@link Graph}. Equal indices in
 * different graphs or nested regions do not identify the same computation.
 * For example, {@code new NodeId(0)} addresses the first node, not its first output.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
 *
 * @param value nonnegative position in the owning graph's node list
 */
public record NodeId(int value) {
    /**
     * Creates a graph-local node index.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="logicalGraph"}
     *
     * @param value nonnegative node-list position
     * @throws IllegalArgumentException if the index is negative
     */
    public NodeId {
        if (value < 0) throw new IllegalArgumentException("node ID must be nonnegative");
    }
}
