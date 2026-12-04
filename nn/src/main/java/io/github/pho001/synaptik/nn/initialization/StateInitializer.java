package io.github.pho001.synaptik.nn.initialization;

import io.github.pho001.synaptik.state.StateEntry;

/**
 * Cold host initialization only; implementations return native-order logical bytes, never storage.
 *
 * <p>See the initialized, shape-annotated consumer fragment:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="initializerInterfaces"}
 */
@FunctionalInterface
public interface StateInitializer {
    /**
     * Produces detached native-order host bytes for the exact declared state descriptor.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="initializerInterfaces"}
     * @param entry named state declaration supplying the exact logical dtype, shape and required byte count
     * @param seed explicit deterministic initialization input; no mutable global random stream is consumed
     * @return detached native-order logical bytes with the exact entry byte count
     */
    byte[] initialize(StateEntry entry, long seed);
}
