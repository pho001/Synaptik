package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import java.util.Arrays;
import java.util.Objects;

/**
 * Stateless reductions using the ordinary Tensor inference and gradient rules.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="mean"}
 */
public final class Reductions {
    private Reductions() {}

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
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "sum",
                LayerState.metadata("axes", Arrays.toString(selected), "keepDimensions", keepDimensions),
                value -> value.sum(selected, keepDimensions));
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
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "mean",
                LayerState.metadata("axes", Arrays.toString(selected), "keepDimensions", keepDimensions),
                value -> value.mean(selected, keepDimensions));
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
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "min",
                LayerState.metadata("axes", Arrays.toString(selected), "keepDimensions", keepDimensions),
                value -> value.min(selected, keepDimensions));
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
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "max",
                LayerState.metadata("axes", Arrays.toString(selected), "keepDimensions", keepDimensions),
                value -> value.max(selected, keepDimensions));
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
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "prod",
                LayerState.metadata("axes", Arrays.toString(selected), "keepDimensions", keepDimensions),
                value -> value.prod(selected, keepDimensions));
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
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "logSumExp",
                LayerState.metadata("axes", Arrays.toString(selected), "keepDimensions", keepDimensions),
                value -> value.logSumExp(selected, keepDimensions));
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
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "variance",
                LayerState.metadata("axes", Arrays.toString(selected), "keepDimensions", keepDimensions),
                value -> value.variance(selected, keepDimensions));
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
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "standardDeviation",
                LayerState.metadata("axes", Arrays.toString(selected), "keepDimensions", keepDimensions),
                value -> value.standardDeviation(selected, keepDimensions));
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
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "l1Norm",
                LayerState.metadata("axes", Arrays.toString(selected), "keepDimensions", keepDimensions),
                value -> value.l1Norm(selected, keepDimensions));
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
        int[] selected = Objects.requireNonNull(axes, "axes").clone();
        return LayerModels.unary(name, input, policy, "l2Norm",
                LayerState.metadata("axes", Arrays.toString(selected), "keepDimensions", keepDimensions),
                value -> value.l2Norm(selected, keepDimensions));
    }
}
