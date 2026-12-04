package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.PoolPadding;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation.TransposedConvolution.Axis;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;

/** Shape rules for channel-first transposed convolution with weights [C_in, C_out/groups, K...]. */
public final class TransposedConvolutionInference {
    private TransposedConvolutionInference() {}

    static TensorDescriptor infer(TransposedConvolution operation, List<TensorDescriptor> inputs) {
        boolean hasBias = operation.bias();
        if (inputs.size() != (hasBias ? 3 : 2))
            throw new IllegalArgumentException("Transposed convolution requires input, weight and optionally bias");
        var input = inputs.get(0);
        var weight = inputs.get(1);
        var type = DataTypePromotion.promoteFloating(floating(input), floating(weight));
        var in = input.shape();
        var w = weight.shape();
        int rank = operation.axes().size() + 2;
        if (in.rank() != rank || w.rank() != rank)
            throw new IllegalArgumentException("Transposed convolution input and weight must both have rank " + rank);
        long groups = operation.groups();
        var inputChannels = in.dimension(1);
        var weightChannels = w.dimension(0);
        if (inputChannels instanceof StaticDimension ic && ic.size() % groups != 0
                || weightChannels instanceof StaticDimension wc && wc.size() % groups != 0)
            throw new IllegalArgumentException("Transposed convolution input channels must be divisible by groups");
        requireMatchingChannels(inputChannels, weightChannels, "weight input");
        var outputChannels = DimensionExpressions.multiply(w.dimension(1), groups);
        if (hasBias) {
            var bias = inputs.get(2);
            type = DataTypePromotion.promoteFloating(type, floating(bias));
            if (bias.shape().rank() != 1)
                throw new IllegalArgumentException("Transposed convolution bias must be rank one");
            requireMatchingChannels(outputChannels, bias.shape().dimension(0), "bias");
        }
        var dimensions = new Dimension[rank];
        dimensions[0] = in.dimension(0);
        dimensions[1] = outputChannels;
        for (int i = 2; i < rank; i++) {
            var axis = operation.axes().get(i - 2);
            var kernel = w.dimension(i);
            if (axis.kernel() > 0) {
                var declared = new StaticDimension(axis.kernel());
                if (kernel instanceof StaticDimension && !kernel.equals(declared))
                    throw new IllegalArgumentException("Transposed convolution declared kernel differs from weight at axis " + i);
                kernel = declared;
            }
            if (kernel instanceof StaticDimension fixed && fixed.size() == 0)
                throw new IllegalArgumentException("Transposed convolution kernel dimensions must be positive");
            dimensions[i] = outputDimension(axis, operation.padding(), in.dimension(i), kernel);
        }
        return new TensorDescriptor(type, Shape.ofDimensions(dimensions));
    }

    private static DataType floating(TensorDescriptor input) {
        if (!input.dataType().isFloating())
            throw new IllegalArgumentException("Transposed convolution requires floating-point operands");
        return input.dataType();
    }

    private static void requireMatchingChannels(Dimension expected, Dimension actual, String role) {
        if (expected instanceof StaticDimension e && actual instanceof StaticDimension a && e.size() != a.size())
            throw new IllegalArgumentException("Transposed convolution " + role + " channel count must be " + e.size());
    }

    private static Dimension outputDimension(Axis axis, PoolPadding padding, Dimension input, Dimension kernel) {
        long effective = kernel instanceof StaticDimension fixed ? effectiveKernel(fixed.size(), axis.dilation()) : 0;
        if (axis.outputSize() >= 0) return new StaticDimension(axis.outputSize());
        var stridedInput = DimensionExpressions.multiply(input, axis.stride());
        if (padding == PoolPadding.SAME_UPPER || padding == PoolPadding.SAME_LOWER) return stridedInput;
        long offset = Math.subtractExact(axis.outputPadding(), axis.stride());
        if (padding == PoolPadding.EXPLICIT) {
            offset = Math.subtractExact(offset, axis.before());
            offset = Math.subtractExact(offset, axis.after());
        }
        // (input - 1)*stride + (kernel - 1)*dilation + 1 + adjustment - before - after.
        if (effective != 0)
            return DimensionExpressions.addConstant(stridedInput, Math.addExact(offset, effective));
        var extent = DimensionExpressions.add(stridedInput, DimensionExpressions.multiply(kernel, axis.dilation()));
        return DimensionExpressions.addConstant(extent, Math.subtractExact(offset, axis.dilation() - 1));
    }

    private static long effectiveKernel(long kernel, long dilation) {
        return Math.incrementExact(Math.multiplyExact(kernel - 1, dilation));
    }

    /**
     * Resolves the signed crop at the beginning of a concrete output axis. A negative crop
     * places an empty interval before the first possible contribution.
     *
     * @param axis transposed convolution axis geometry
     * @param padding padding policy
     * @param input concrete input extent
     * @param kernel concrete kernel extent
     * @param output inferred concrete output extent
     * @return the signed leading crop used by the transposed convolution
     */
    public static long leadingCrop(Axis axis, PoolPadding padding, long input, long kernel, long output) {
        if (axis.outputSize() < 0) {
            if (padding == PoolPadding.EXPLICIT) return axis.before();
            if (padding == PoolPadding.VALID) return 0;
        }
        long span = effectiveKernel(kernel, axis.dilation());
        long total = axis.outputSize() >= 0
                ? Math.addExact(Math.subtractExact(Math.multiplyExact(input - 1, axis.stride()), output), span)
                : span - axis.stride();
        total = Math.addExact(total, axis.outputPadding());
        // With no explicit SAME_UPPER policy, ONNX output_shape puts the larger crop first.
        long half = Math.floorDiv(total, 2);
        return padding == PoolPadding.SAME_UPPER ? half : total - half;
    }
}
