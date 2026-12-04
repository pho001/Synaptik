package io.github.pho001.synaptik.graph.capture;

import java.util.Objects;
import java.util.OptionalInt;

/**
 * Boundary positions for one entry in canonical state-schema order. For example,
 * {@code new StateBinding(2, OptionalInt.of(0))} reads graph input port 2 and takes
 * the update from forward publication 0, regardless of their ValueId numbers.
 * An absent update means the previous state is carried unchanged.
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="stateCapture"}
 *
 * @param inputIndex position in the logical graph input list, not a ValueId
 * @param updateIndex optional position in CapturedGraph.forwardOutputs(), not physical outputs
 */
public record StateBinding(int inputIndex, OptionalInt updateIndex) {
    /**
     * Creates a nonnegative positional state mapping.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="stateCapture"}
     *
     * @param inputIndex graph input port position
     * @param updateIndex optional forward-publication update position
     * @throws IllegalArgumentException if either supplied position is negative
     * @throws NullPointerException if updateIndex is null
     */
    public StateBinding {
        Objects.requireNonNull(updateIndex, "updateIndex");
        if (inputIndex < 0) throw new IllegalArgumentException("negative state input index");
        if (updateIndex.isPresent() && updateIndex.getAsInt() < 0) {
            throw new IllegalArgumentException("negative state update index");
        }
    }
}
