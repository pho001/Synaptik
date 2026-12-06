package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Arrays;

/** Channel-first normalization built from differentiable tensor primitives. */
public final class ChannelNormalizationOps {
    private static final Dimension ONE = new StaticDimension(1);

    private ChannelNormalizationOps() {}

    /**
     * Normalizes each instance and channel over the trailing spatial dimensions, with per-channel affine vectors.
     * FLOAT16 and BFLOAT16 inputs use FLOAT32 intermediates and retain their original output dtype.
     *
     * @param input floating tensor of shape {@code [N, C, ...]}
     * @param scale floating scale vector of length C and the input dtype
     * @param bias floating bias vector of length C and the input dtype
     * @param epsilon value added to the variance
     * @return normalized tensor of the input shape and dtype
     */
    public static Tensor instanceNorm(Tensor input, Tensor scale, Tensor bias, float epsilon) {
        return Autocast.disabled().call(() -> {
            Shape shape = inputShape(input);
            DataType type = type(input);
            DataType work = type == DataType.FLOAT16 || type == DataType.BFLOAT16 ? DataType.FLOAT32 : type;
            Tensor x = cast(input, work);
            Tensor s = cast(affine(scale, type, shape.dimension(1), shape.rank()), work);
            Tensor b = cast(affine(bias, type, shape.dimension(1), shape.rank()), work);
            int[] axes = spatialAxes(shape.rank());
            Tensor centered = x.sub(x.mean(axes, true));
            Tensor variance = centered.mul(centered).mean(axes, true);
            return cast(s.mul(centered).div(variance.add(coefficient(work, epsilon)).sqrt()).add(b), type);
        });
    }

    /**
     * Normalizes each instance over equal channel groups, then applies per-channel affine vectors in the input dtype.
     * The variance is the mean squared deviation from the group mean.
     *
     * @param input floating tensor of shape {@code [N, C, ...]}
     * @param scale floating scale vector of length C and the input dtype
     * @param bias floating bias vector of length C and the input dtype
     * @param groups positive divisor of C
     * @param epsilon value added to the variance
     * @param stashType floating dtype for the normalization stage
     * @return normalized tensor of the input shape and dtype
     */
    public static Tensor groupNorm(Tensor input, Tensor scale, Tensor bias, long groups, float epsilon, DataType stashType) {
        return grouped(input, scale, bias, groups, epsilon, stashType, false, false);
    }

    /**
     * Applies per-channel group normalization using {@code mean(x*x) - mean(x)*mean(x)} in the stash
     * dtype, as in ONNX GroupNormalization from opset 21. Use {@link #groupNorm} for centered variance.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.NeuralExamples" region="groupNormRawMoments"}
     * @param input floating tensor of shape {@code [N, C, ...]}
     * @param scale floating scale vector of length C and the input dtype
     * @param bias floating bias vector of length C and the input dtype
     * @param groups positive divisor of C
     * @param epsilon value added to the variance
     * @param stashType floating dtype for the normalization stage
     * @return normalized tensor of the input shape and dtype
     */
    public static Tensor groupNormRawMoments(Tensor input, Tensor scale, Tensor bias, long groups, float epsilon, DataType stashType) {
        return grouped(input, scale, bias, groups, epsilon, stashType, false, true);
    }

    /**
     * Normalizes each instance over equal channel groups and applies one affine pair per group, all in the input dtype.
     *
     * @param input floating tensor of shape {@code [N, C, ...]}
     * @param scale floating scale vector of length groups and the input dtype
     * @param bias floating bias vector of length groups and the input dtype
     * @param groups positive divisor of C
     * @param epsilon value added to the variance
     * @return normalized tensor of the input shape and dtype
     */
    public static Tensor groupNormPerGroup(Tensor input, Tensor scale, Tensor bias, long groups, float epsilon) {
        return grouped(input, scale, bias, groups, epsilon, type(input), true, true);
    }

    private static Tensor grouped(Tensor input, Tensor scale, Tensor bias, long groups, float epsilon,
                                  DataType stashType, boolean perGroup, boolean rawMoments) {
        if (groups <= 0) throw new IllegalArgumentException("Group normalization requires a positive group count");
        if (!stashType.isFloating()) throw new IllegalArgumentException("Group normalization requires a floating stash dtype");
        return Autocast.disabled().call(() -> {
            Shape shape = inputShape(input);
            DataType type = type(input);
            Dimension channels = shape.dimension(1);
            Dimension groupCount = new StaticDimension(groups);
            Dimension spatial = ONE;
            for (int i = 2; i < shape.rank(); i++) spatial = DimensionExpressions.multiply(spatial, shape.dimension(i));
            // Keep C/groups separate from N and the spatial extent, which can both be zero.
            var grouped = Shape.ofDimensions(shape.dimension(0), groupCount,
                    DimensionExpressions.exactDivide(channels, groupCount), spatial);
            Tensor x = cast(input.reshape(grouped), stashType);
            int[] axes = {2, 3};
            Tensor mean = x.mean(axes, true);
            Tensor centered = x.sub(mean);
            Tensor variance = rawMoments ? x.mul(x).mean(axes, true).sub(mean.mul(mean))
                    : centered.mul(centered).mean(axes, true);
            Tensor normalized = cast(centered.div(variance.add(coefficient(stashType, epsilon)).sqrt()), type);
            Dimension affineExtent = perGroup ? groupCount : channels;
            if (!perGroup) normalized = normalized.reshape(shape);
            int rank = perGroup ? grouped.rank() : shape.rank();
            Tensor result = normalized.mul(affine(scale, type, affineExtent, rank))
                    .add(affine(bias, type, affineExtent, rank));
            return perGroup ? result.reshape(shape) : result;
        });
    }

    private static Shape inputShape(Tensor input) {
        Shape shape = input.descriptor().shape();
        if (shape.rank() < 2 || !type(input).isFloating()) {
            throw new IllegalArgumentException("Channel normalization requires a floating [N, C, ...] tensor");
        }
        return shape;
    }

    private static Tensor affine(Tensor value, DataType type, Dimension extent, int rank) {
        if (type(value) != type || value.descriptor().shape().rank() != 1) {
            throw new IllegalArgumentException("Normalization affine inputs must be rank-one vectors of the input dtype");
        }
        Dimension[] dims = new Dimension[rank];
        Arrays.fill(dims, ONE);
        dims[1] = extent;
        // Reshape enforces exact vector length when a channel or affine extent is symbolic.
        // Broadcasting the original extent could otherwise accept a length-one vector.
        return value.reshape(Shape.ofDimensions(dims));
    }

    private static int[] spatialAxes(int rank) {
        int[] axes = new int[rank - 2];
        for (int i = 0; i < axes.length; i++) axes[i] = i + 2;
        return axes;
    }

    private static DataType type(Tensor value) {
        return value.descriptor().dataType();
    }

    private static Tensor cast(Tensor value, DataType type) {
        return type(value) == type ? value : value.cast(type);
    }

    private static ScalarValue coefficient(DataType type, float value) {
        return switch (type) {
            case FLOAT16 -> ScalarValue.float16(value);
            case BFLOAT16 -> ScalarValue.bfloat16(value);
            case FLOAT32 -> ScalarValue.float32(value);
            case FLOAT64 -> ScalarValue.float64(value);
            default -> throw new IllegalArgumentException("Unsupported normalization dtype: " + type);
        };
    }
}
