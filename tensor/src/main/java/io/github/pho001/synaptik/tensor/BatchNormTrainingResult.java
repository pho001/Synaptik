package io.github.pho001.synaptik.tensor;

import java.util.Objects;

/**
 * Public output and explicit next statistics from one training producer.
 * <p>Initialized call forms:</p>
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportBatchNormResult"}
 *
 * @param output normalized training output
 * @param nextRunningMean proposed running mean for explicit state publication
 * @param nextRunningVariance proposed running variance for explicit state publication
 */
public record BatchNormTrainingResult(Tensor output, Tensor nextRunningMean, Tensor nextRunningVariance) {
    /**
     * Groups output ports; does not update running statistics in place.
     * <p>Initialized call forms:</p>
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="supportBatchNormResult"}
     *
     * @param output normalized expression
     * @param nextRunningMean updated mean expression
     * @param nextRunningVariance updated variance expression
     * @throws NullPointerException if a component is null
     */
    public BatchNormTrainingResult {
        Objects.requireNonNull(output, "output");
        Objects.requireNonNull(nextRunningMean, "nextRunningMean");
        Objects.requireNonNull(nextRunningVariance, "nextRunningVariance");
    }
}
