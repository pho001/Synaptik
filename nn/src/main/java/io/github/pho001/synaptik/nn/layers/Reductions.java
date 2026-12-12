package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.internal.AxisReduction;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;

/**
 * Stateless reductions using the ordinary Tensor inference and gradient rules.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="mean"}
 */
public final class Reductions {
    private Reductions() {}

    private static Model model(String name, TensorDescriptor input, PrecisionPolicy policy, AxisReduction.Step step) {
        return LayerModels.unary(name, input, policy, step.kind(), step.attributes(), step.operation());
    }

    /**
     * Sum of entries over the selected axes. Dtype, empty-domain behavior and gradients follow {@link Tensor#sum(int[], boolean)}.
     * Empty axes select no axes; negative axes are normalized by the frontend.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="sum"}
     * @param name layer name used in inspection
     * @param input complete input descriptor
     * @param axes reduction axes, copied before capture
     * @param keepDimensions whether reduced dimensions remain with extent one
     * @param policy model precision/autocast policy, not an implicit input cast
     * @return one-output stateless model
     */
    public static Model sum(String name, TensorDescriptor input, int[] axes,
                            boolean keepDimensions, PrecisionPolicy policy) {
        return model(name, input, policy, AxisReduction.SUM.bind(axes, keepDimensions));
    }

    /**
     * Arithmetic mean over the selected axes. Dtype, empty-domain behavior and gradients follow {@link Tensor#mean(int[], boolean)}.
     * Empty axes select no axes; negative axes are normalized by the frontend.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="mean"}
     * @param name layer name used in inspection
     * @param input complete input descriptor
     * @param axes reduction axes, copied before capture
     * @param keepDimensions whether reduced dimensions remain with extent one
     * @param policy model precision/autocast policy, not an implicit input cast
     * @return one-output stateless model
     */
    public static Model mean(String name, TensorDescriptor input, int[] axes,
                            boolean keepDimensions, PrecisionPolicy policy) {
        return model(name, input, policy, AxisReduction.MEAN.bind(axes, keepDimensions));
    }

    /**
     * Minimum entry over the selected axes. Dtype, empty-domain behavior and gradients follow {@link Tensor#min(int[], boolean)}.
     * Empty axes select no axes; negative axes are normalized by the frontend.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="min"}
     * @param name layer name used in inspection
     * @param input complete input descriptor
     * @param axes reduction axes, copied before capture
     * @param keepDimensions whether reduced dimensions remain with extent one
     * @param policy model precision/autocast policy, not an implicit input cast
     * @return one-output stateless model
     */
    public static Model min(String name, TensorDescriptor input, int[] axes,
                            boolean keepDimensions, PrecisionPolicy policy) {
        return model(name, input, policy, AxisReduction.MIN.bind(axes, keepDimensions));
    }

    /**
     * Maximum entry over the selected axes. Dtype, empty-domain behavior and gradients follow {@link Tensor#max(int[], boolean)}.
     * Empty axes select no axes; negative axes are normalized by the frontend.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="max"}
     * @param name layer name used in inspection
     * @param input complete input descriptor
     * @param axes reduction axes, copied before capture
     * @param keepDimensions whether reduced dimensions remain with extent one
     * @param policy model precision/autocast policy, not an implicit input cast
     * @return one-output stateless model
     */
    public static Model max(String name, TensorDescriptor input, int[] axes,
                            boolean keepDimensions, PrecisionPolicy policy) {
        return model(name, input, policy, AxisReduction.MAX.bind(axes, keepDimensions));
    }

    /**
     * Product of entries over the selected axes. Dtype, empty-domain behavior and gradients follow {@link Tensor#prod(int[], boolean)}.
     * Empty axes select no axes; negative axes are normalized by the frontend.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="prod"}
     * @param name layer name used in inspection
     * @param input complete input descriptor
     * @param axes reduction axes, copied before capture
     * @param keepDimensions whether reduced dimensions remain with extent one
     * @param policy model precision/autocast policy, not an implicit input cast
     * @return one-output stateless model
     */
    public static Model prod(String name, TensorDescriptor input, int[] axes,
                            boolean keepDimensions, PrecisionPolicy policy) {
        return model(name, input, policy, AxisReduction.PROD.bind(axes, keepDimensions));
    }

    /**
     * Stable logarithm of the sum of exponentials over the selected axes. Dtype, empty-domain behavior and gradients follow {@link Tensor#logSumExp(int[], boolean)}.
     * Empty axes select no axes; negative axes are normalized by the frontend.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="logSumExp"}
     * @param name layer name used in inspection
     * @param input complete input descriptor
     * @param axes reduction axes, copied before capture
     * @param keepDimensions whether reduced dimensions remain with extent one
     * @param policy model precision/autocast policy, not an implicit input cast
     * @return one-output stateless model
     */
    public static Model logSumExp(String name, TensorDescriptor input, int[] axes,
                            boolean keepDimensions, PrecisionPolicy policy) {
        return model(name, input, policy, AxisReduction.LOG_SUM_EXP.bind(axes, keepDimensions));
    }

    /**
     * Population variance (correction zero) over the selected axes. Dtype, empty-domain behavior and gradients follow {@link Tensor#variance(int[], boolean)}.
     * Empty axes select no axes; negative axes are normalized by the frontend.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="variance"}
     * @param name layer name used in inspection
     * @param input complete input descriptor
     * @param axes reduction axes, copied before capture
     * @param keepDimensions whether reduced dimensions remain with extent one
     * @param policy model precision/autocast policy, not an implicit input cast
     * @return one-output stateless model
     */
    public static Model variance(String name, TensorDescriptor input, int[] axes,
                            boolean keepDimensions, PrecisionPolicy policy) {
        return model(name, input, policy, AxisReduction.VARIANCE.bind(axes, keepDimensions));
    }

    /**
     * Population standard deviation (correction zero) over the selected axes. Dtype, empty-domain behavior and gradients follow {@link Tensor#standardDeviation(int[], boolean)}.
     * Empty axes select no axes; negative axes are normalized by the frontend.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="standardDeviation"}
     * @param name layer name used in inspection
     * @param input complete input descriptor
     * @param axes reduction axes, copied before capture
     * @param keepDimensions whether reduced dimensions remain with extent one
     * @param policy model precision/autocast policy, not an implicit input cast
     * @return one-output stateless model
     */
    public static Model standardDeviation(String name, TensorDescriptor input, int[] axes,
                            boolean keepDimensions, PrecisionPolicy policy) {
        return model(name, input, policy, AxisReduction.STANDARD_DEVIATION.bind(axes, keepDimensions));
    }

    /**
     * Sum of absolute values over the selected axes. Dtype, empty-domain behavior and gradients follow {@link Tensor#l1Norm(int[], boolean)}.
     * Empty axes select no axes; negative axes are normalized by the frontend.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="l1Norm"}
     * @param name layer name used in inspection
     * @param input complete input descriptor
     * @param axes reduction axes, copied before capture
     * @param keepDimensions whether reduced dimensions remain with extent one
     * @param policy model precision/autocast policy, not an implicit input cast
     * @return one-output stateless model
     */
    public static Model l1Norm(String name, TensorDescriptor input, int[] axes,
                            boolean keepDimensions, PrecisionPolicy policy) {
        return model(name, input, policy, AxisReduction.L1_NORM.bind(axes, keepDimensions));
    }

    /**
     * Square root of the sum of squares over the selected axes. Dtype, empty-domain behavior and gradients follow {@link Tensor#l2Norm(int[], boolean)}.
     * Empty axes select no axes; negative axes are normalized by the frontend.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="l2Norm"}
     * @param name layer name used in inspection
     * @param input complete input descriptor
     * @param axes reduction axes, copied before capture
     * @param keepDimensions whether reduced dimensions remain with extent one
     * @param policy model precision/autocast policy, not an implicit input cast
     * @return one-output stateless model
     */
    public static Model l2Norm(String name, TensorDescriptor input, int[] axes,
                            boolean keepDimensions, PrecisionPolicy policy) {
        return model(name, input, policy, AxisReduction.L2_NORM.bind(axes, keepDimensions));
    }
}
