package io.github.pho001.synaptik.tensor;

import java.util.Objects;

/**
 * Producer and output position from which a derived tensor originates.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
 *
 * @param producer operation occurrence owning the canonical output
 * @param outputIndex zero-based output port in that occurrence
 */
public record TensorProvenance(TensorProducer producer, int outputIndex) {
    /**
     * Identifies an existing producer port.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportProducer"}
     *
     * @param producer owning operation occurrence
     * @param outputIndex zero-based port index
     * @throws NullPointerException if producer is null
     * @throws IndexOutOfBoundsException if the port does not exist
     */
    public TensorProvenance {
        Objects.requireNonNull(producer, "producer");
        Objects.checkIndex(outputIndex, producer.outputDescriptors().size());
    }
}
