package io.github.pho001.synaptik.nn.layers;

import io.github.pho001.synaptik.nn.PrecisionPolicy;
import io.github.pho001.synaptik.nn.model.Model;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Channels-first window and global spatial pooling.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="globalAveragePool2d"}
 */
public final class Pooling {
    private Pooling() {}

    /**
     * Applies channels-first 1D max pooling to rank 3 input.
     * {@link Tensor#maxPool1d(MaxPool1dAttrs)} defines dtype, padding and gradient semantics.
     * Average windows divide by the fixed kernel count, including padding; maximum ties follow Tensor rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="maxPool1d"}
     * @param name layer inspection name
     * @param input complete channels-first input descriptor
     * @param geometry immutable kernel, stride, symmetric padding, dilation and ceil-mode attributes
     * @param policy model precision/autocast policy
     * @return one-output stateless pooling model preserving batch and channel axes
     */
    public static Model maxPool1d(String name, TensorDescriptor input, MaxPool1dAttrs geometry,
                                     PrecisionPolicy policy) {
        Objects.requireNonNull(geometry, "geometry");
        return LayerModels.unary(name, input, policy, "MaxPool1d",
                window(geometry.ceilMode(),
                        new WindowAxis(geometry.kernelWidth(), geometry.strideWidth(), geometry.paddingWidth(), geometry.dilationWidth())),
                value -> value.maxPool1d(geometry));
    }

    /**
     * Applies channels-first 2D max pooling to rank 4 input.
     * {@link Tensor#maxPool2d(MaxPool2dAttrs)} defines dtype, padding and gradient semantics.
     * Average windows divide by the fixed kernel count, including padding; maximum ties follow Tensor rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="maxPool2d"}
     * @param name layer inspection name
     * @param input complete channels-first input descriptor
     * @param geometry immutable kernel, stride, symmetric padding, dilation and ceil-mode attributes
     * @param policy model precision/autocast policy
     * @return one-output stateless pooling model preserving batch and channel axes
     */
    public static Model maxPool2d(String name, TensorDescriptor input, MaxPool2dAttrs geometry,
                                     PrecisionPolicy policy) {
        Objects.requireNonNull(geometry, "geometry");
        return LayerModels.unary(name, input, policy, "MaxPool2d",
                window(geometry.ceilMode(),
                        new WindowAxis(geometry.kernelHeight(), geometry.strideHeight(), geometry.paddingHeight(), geometry.dilationHeight()),
                        new WindowAxis(geometry.kernelWidth(), geometry.strideWidth(), geometry.paddingWidth(), geometry.dilationWidth())),
                value -> value.maxPool2d(geometry));
    }

    /**
     * Applies channels-first 3D max pooling to rank 5 input.
     * {@link Tensor#maxPool3d(MaxPool3dAttrs)} defines dtype, padding and gradient semantics.
     * Average windows divide by the fixed kernel count, including padding; maximum ties follow Tensor rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="maxPool3d"}
     * @param name layer inspection name
     * @param input complete channels-first input descriptor
     * @param geometry immutable kernel, stride, symmetric padding, dilation and ceil-mode attributes
     * @param policy model precision/autocast policy
     * @return one-output stateless pooling model preserving batch and channel axes
     */
    public static Model maxPool3d(String name, TensorDescriptor input, MaxPool3dAttrs geometry,
                                     PrecisionPolicy policy) {
        Objects.requireNonNull(geometry, "geometry");
        return LayerModels.unary(name, input, policy, "MaxPool3d",
                window(geometry.ceilMode(),
                        new WindowAxis(geometry.kernelDepth(), geometry.strideDepth(), geometry.paddingDepth(), geometry.dilationDepth()),
                        new WindowAxis(geometry.kernelHeight(), geometry.strideHeight(), geometry.paddingHeight(), geometry.dilationHeight()),
                        new WindowAxis(geometry.kernelWidth(), geometry.strideWidth(), geometry.paddingWidth(), geometry.dilationWidth())),
                value -> value.maxPool3d(geometry));
    }

    /**
     * Applies channels-first 1D average pooling to rank 3 input.
     * {@link Tensor#averagePool1d(AveragePool1dAttrs)} defines dtype, padding and gradient semantics.
     * Average windows divide by the fixed kernel count, including padding; maximum ties follow Tensor rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="averagePool1d"}
     * @param name layer inspection name
     * @param input complete channels-first input descriptor
     * @param geometry immutable kernel, stride, symmetric padding, dilation and ceil-mode attributes
     * @param policy model precision/autocast policy
     * @return one-output stateless pooling model preserving batch and channel axes
     */
    public static Model averagePool1d(String name, TensorDescriptor input, AveragePool1dAttrs geometry,
                                     PrecisionPolicy policy) {
        Objects.requireNonNull(geometry, "geometry");
        return LayerModels.unary(name, input, policy, "AveragePool1d",
                window(geometry.ceilMode(),
                        new WindowAxis(geometry.kernelWidth(), geometry.strideWidth(), geometry.paddingWidth(), geometry.dilationWidth())),
                value -> value.averagePool1d(geometry));
    }

    /**
     * Applies channels-first 2D average pooling to rank 4 input.
     * {@link Tensor#averagePool2d(AveragePool2dAttrs)} defines dtype, padding and gradient semantics.
     * Average windows divide by the fixed kernel count, including padding; maximum ties follow Tensor rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="averagePool2d"}
     * @param name layer inspection name
     * @param input complete channels-first input descriptor
     * @param geometry immutable kernel, stride, symmetric padding, dilation and ceil-mode attributes
     * @param policy model precision/autocast policy
     * @return one-output stateless pooling model preserving batch and channel axes
     */
    public static Model averagePool2d(String name, TensorDescriptor input, AveragePool2dAttrs geometry,
                                     PrecisionPolicy policy) {
        Objects.requireNonNull(geometry, "geometry");
        return LayerModels.unary(name, input, policy, "AveragePool2d",
                window(geometry.ceilMode(),
                        new WindowAxis(geometry.kernelHeight(), geometry.strideHeight(), geometry.paddingHeight(), geometry.dilationHeight()),
                        new WindowAxis(geometry.kernelWidth(), geometry.strideWidth(), geometry.paddingWidth(), geometry.dilationWidth())),
                value -> value.averagePool2d(geometry));
    }

    /**
     * Applies channels-first 3D average pooling to rank 5 input.
     * {@link Tensor#averagePool3d(AveragePool3dAttrs)} defines dtype, padding and gradient semantics.
     * Average windows divide by the fixed kernel count, including padding; maximum ties follow Tensor rules.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.ReductionSelectionExamples" region="averagePool3d"}
     * @param name layer inspection name
     * @param input complete channels-first input descriptor
     * @param geometry immutable kernel, stride, symmetric padding, dilation and ceil-mode attributes
     * @param policy model precision/autocast policy
     * @return one-output stateless pooling model preserving batch and channel axes
     */
    public static Model averagePool3d(String name, TensorDescriptor input, AveragePool3dAttrs geometry,
                                     PrecisionPolicy policy) {
        Objects.requireNonNull(geometry, "geometry");
        return LayerModels.unary(name, input, policy, "AveragePool3d",
                window(geometry.ceilMode(),
                        new WindowAxis(geometry.kernelDepth(), geometry.strideDepth(), geometry.paddingDepth(), geometry.dilationDepth()),
                        new WindowAxis(geometry.kernelHeight(), geometry.strideHeight(), geometry.paddingHeight(), geometry.dilationHeight()),
                        new WindowAxis(geometry.kernelWidth(), geometry.strideWidth(), geometry.paddingWidth(), geometry.dilationWidth())),
                value -> value.averagePool3d(geometry));
    }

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
        return global(name, input, policy, "globalAveragePool1d", 1, true);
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
        return global(name, input, policy, "globalAveragePool2d", 2, true);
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
        return global(name, input, policy, "globalAveragePool3d", 3, true);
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
        return global(name, input, policy, "globalMaxPool1d", 1, false);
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
        return global(name, input, policy, "globalMaxPool2d", 2, false);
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
        return global(name, input, policy, "globalMaxPool3d", 3, false);
    }

    private record WindowAxis(long kernel, long stride, long padding, long dilation) {}

    private static Map<String, String> window(boolean ceilMode, WindowAxis... axes) {
        var attributes = new LinkedHashMap<String, String>();
        attributes.put("ceilMode", Boolean.toString(ceilMode));
        var names = List.of("Depth", "Height", "Width");
        for (int i = 0; i < axes.length; i++) {
            String suffix = names.get(names.size() - axes.length + i);
            var axis = axes[i];
            attributes.put("kernel" + suffix, Long.toString(axis.kernel()));
            attributes.put("stride" + suffix, Long.toString(axis.stride()));
            attributes.put("padding" + suffix, Long.toString(axis.padding()));
            attributes.put("dilation" + suffix, Long.toString(axis.dilation()));
        }
        return attributes;
    }

    private static Model global(String name, TensorDescriptor input, PrecisionPolicy policy, String kind,
                                int spatialDimensions, boolean average) {
        requireRank(input, spatialDimensions + 2);
        return LayerModels.unary(name, input, policy, kind, LayerState.metadata("spatialDimensions", spatialDimensions),
                value -> PoolingOps.global(value, average, false));
    }

    private static void requireRank(TensorDescriptor input, int expected) {
        Objects.requireNonNull(input, "input");
        if (input.shape().rank() != expected)
            throw new IllegalArgumentException("Channels-first pooling requires rank " + expected
                    + "; actual=" + input.shape().rank());
    }
}
