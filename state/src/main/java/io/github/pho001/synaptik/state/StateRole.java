package io.github.pho001.synaptik.state;

/**
 * Semantic state meaning, imposing neither storage placement nor dtype restriction.
 * For a complete declaration and exact persisted values:
 * {@snippet class="io.github.pho001.synaptik.examples.docs.DataPersistenceExamples" region="stateRoundTrip"}
 * @see StateEntry
 */
public enum StateRole {
    /** Model parameter declaration; optimizer selection is explicit rather than implied by role alone. */
    PARAMETER,
    /** Persistent nonparameter state; role does not prescribe a dtype or storage device. */
    BUFFER,
    /** Persistent graph RNG state, distinct from CPU dataset augmentation coordinates. */
    RNG
}
