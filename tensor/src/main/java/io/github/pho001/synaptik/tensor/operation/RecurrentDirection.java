package io.github.pho001.synaptik.tensor.operation;

/** Traversal of each row's valid prefix; output time coordinates are unchanged.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="recurrentDirections"}
 */
public enum RecurrentDirection {
    /**
     * Visit each row valid prefix from time zero upward, leaving output positions in original time order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="recurrentDirections"}
     *
     */
    FORWARD,
    /**
     * Visit each row valid prefix from its final valid position downward; this changes recurrence traversal, not the output time-axis order.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="recurrentDirections"}
     *
     */
    REVERSE
}
