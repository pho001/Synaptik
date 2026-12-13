package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.UnaryStep;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;

/**
 * Global spatial pooling for channels-first inputs.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="globalAveragePool2d"}
 */
public final class Pooling {
    private Pooling() {}

    /**
     * Reduces only the 1 spatial axes of channels-first rank 3 input to [B,C].
     * Uses {@link Tensor#mean(int[], boolean)} with dimensions removed, including its dtype and empty-domain rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="globalAveragePool1d"}
     * @param name layer inspection name
     * @param input complete channels-first [B,C,spatial...] descriptor, rank 3
     * @param policy model precision/autocast policy
     * @return one-output stateless [B,C] model
     * @throws IllegalArgumentException if input rank is not 3
     */
    public static Model globalAveragePool1d(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.GLOBAL_AVERAGE_POOL_1D);
    }

    /**
     * Reduces only the 2 spatial axes of channels-first rank 4 input to [B,C].
     * Uses {@link Tensor#mean(int[], boolean)} with dimensions removed, including its dtype and empty-domain rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="globalAveragePool2d"}
     * @param name layer inspection name
     * @param input complete channels-first [B,C,spatial...] descriptor, rank 4
     * @param policy model precision/autocast policy
     * @return one-output stateless [B,C] model
     * @throws IllegalArgumentException if input rank is not 4
     */
    public static Model globalAveragePool2d(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.GLOBAL_AVERAGE_POOL_2D);
    }

    /**
     * Reduces only the 3 spatial axes of channels-first rank 5 input to [B,C].
     * Uses {@link Tensor#mean(int[], boolean)} with dimensions removed, including its dtype and empty-domain rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="globalAveragePool3d"}
     * @param name layer inspection name
     * @param input complete channels-first [B,C,spatial...] descriptor, rank 5
     * @param policy model precision/autocast policy
     * @return one-output stateless [B,C] model
     * @throws IllegalArgumentException if input rank is not 5
     */
    public static Model globalAveragePool3d(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.GLOBAL_AVERAGE_POOL_3D);
    }

    /**
     * Reduces only the 1 spatial axes of channels-first rank 3 input to [B,C].
     * Uses {@link Tensor#max(int[], boolean)} with dimensions removed, including its dtype and empty-domain rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="globalMaxPool1d"}
     * @param name layer inspection name
     * @param input complete channels-first [B,C,spatial...] descriptor, rank 3
     * @param policy model precision/autocast policy
     * @return one-output stateless [B,C] model
     * @throws IllegalArgumentException if input rank is not 3
     */
    public static Model globalMaxPool1d(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.GLOBAL_MAX_POOL_1D);
    }

    /**
     * Reduces only the 2 spatial axes of channels-first rank 4 input to [B,C].
     * Uses {@link Tensor#max(int[], boolean)} with dimensions removed, including its dtype and empty-domain rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="globalMaxPool2d"}
     * @param name layer inspection name
     * @param input complete channels-first [B,C,spatial...] descriptor, rank 4
     * @param policy model precision/autocast policy
     * @return one-output stateless [B,C] model
     * @throws IllegalArgumentException if input rank is not 4
     */
    public static Model globalMaxPool2d(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.GLOBAL_MAX_POOL_2D);
    }

    /**
     * Reduces only the 3 spatial axes of channels-first rank 5 input to [B,C].
     * Uses {@link Tensor#max(int[], boolean)} with dimensions removed, including its dtype and empty-domain rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="globalMaxPool3d"}
     * @param name layer inspection name
     * @param input complete channels-first [B,C,spatial...] descriptor, rank 5
     * @param policy model precision/autocast policy
     * @return one-output stateless [B,C] model
     * @throws IllegalArgumentException if input rank is not 5
     */
    public static Model globalMaxPool3d(String name, TensorDescriptor input, PrecisionPolicy policy) {
        return LayerModels.unary(name, input, policy, UnaryStep.GLOBAL_MAX_POOL_3D);
    }
}
