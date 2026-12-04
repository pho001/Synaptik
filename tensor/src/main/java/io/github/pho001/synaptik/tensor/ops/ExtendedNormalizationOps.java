package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.SpatialOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import java.util.stream.IntStream;

/** Normalizations that compose floating reductions and native spatial windows. */
public final class ExtendedNormalizationOps {
    private ExtendedNormalizationOps() {}

    /**
     * Normalizes each vector along one axis, yielding zero for an all-zero vector.
     * @param input floating tensor
     * @param axis vector axis, counting from the end if negative
     * @param p norm order, either 1 or 2
     * @return normalized tensor with the input dtype and shape
     */
    public static Tensor lpNormalize(Tensor input, int axis, int p) {
        if (p != 1 && p != 2) throw new IllegalArgumentException("Normalization norm order must be 1 or 2");
        var work = floatingWork(input);
        var type = work.descriptor().dataType();
        int[] axes = {work.descriptor().shape().normalizeAxis(axis)};
        var zero = Tensor.scalar(ScalarValue.zero(type));
        var one = Tensor.scalar(ScalarValue.one(type));
        // Scale first so neither squaring a large value nor summing small squares changes its direction.
        var max = work.abs().max(axes, true);
        var finite = max.notEqualTo(Tensor.scalar(number(type, Double.POSITIVE_INFINITY)));
        var nonzero = max.notEqualTo(zero);
        var scaled = work.div(Tensor.where(finite.logicalAnd(nonzero), max, one));
        var norm = (p == 1 ? scaled.abs() : scaled.mul(scaled)).sum(axes, true);
        if (p == 2) norm = norm.sqrt();
        return Tensor.where(nonzero, scaled.div(Tensor.where(nonzero, norm, one)), zero)
                .cast(input.descriptor().dataType());
    }

    /**
     * Centers the input and divides by its population standard deviation plus epsilon.
     * @param input floating tensor
     * @param axes dimensions of each independent reduction; empty means all dimensions
     * @param epsilon additive term applied to the standard deviation, not to its square
     * @return normalized tensor with the input dtype and shape
     */
    public static Tensor meanVarianceNormalize(Tensor input, int[] axes, double epsilon) {
        var work = floatingWork(input);
        if (axes.length == 0) axes = IntStream.range(0, work.descriptor().shape().rank()).toArray();
        var centered = work.sub(work.mean(axes, true));
        var deviation = centered.mul(centered).mean(axes, true).sqrt();
        return centered.div(deviation.add(number(work.descriptor().dataType(), epsilon))).cast(input.descriptor().dataType());
    }

    /**
     * Normalizes channel responses using the sum of squares in a sliding window.
     * For even windows there is one more channel on the right than on the left.
     * @param input floating tensor in channel-first order, with rank at least two
     * @param size positive window size including the center
     * @param alpha multiplier applied to the average squared response
     * @param beta exponent of the denominator
     * @param bias constant added to the denominator before exponentiation
     * @return normalized tensor with the input dtype and shape
     */
    public static Tensor localResponseNormalize(Tensor input, long size, double alpha, double beta, double bias) {
        var x = floatingWork(input);
        var shape = x.descriptor().shape();
        if (shape.rank() < 2 || size < 1) throw new IllegalArgumentException("LRN needs a channel axis and a positive size");
        long left = (size - 1) / 2;
        Dimension spatial = new StaticDimension(1);
        for (int i = 2; i < shape.rank(); i++) spatial = DimensionExpressions.multiply(spatial, shape.dimension(i));
        var grouped = Shape.ofDimensions(shape.dimension(0), new StaticDimension(1), shape.dimension(1), spatial);
        var squares = x.reshape(grouped);
        squares = squares.mul(squares);
        var window = new SpatialOperation.DescriptorPool(List.of(new SpatialOperation.PoolAxis(size, 1, 1, left, size - 1 - left),
                new SpatialOperation.PoolAxis(1, 1, 1, 0, 0)), SpatialOperation.PoolPadding.EXPLICIT, false,
                SpatialOperation.PoolReduction.L1);
        var sum = new TensorProducer(window, List.of(squares)).output(0).reshape(shape);
        var type = x.descriptor().dataType();
        var denominator = sum.mul(number(type, alpha / size)).add(number(type, bias)).pow(number(type, beta));
        return x.div(denominator).cast(input.descriptor().dataType());
    }

    private static Tensor floatingWork(Tensor input) {
        var type = input.descriptor().dataType();
        if (!type.isFloating()) throw new IllegalArgumentException("Normalization requires a floating tensor");
        return type == DataType.FLOAT64 || type == DataType.FLOAT32 ? input : input.cast(DataType.FLOAT32);
    }

    private static ScalarValue number(DataType type, double value) {
        return type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value);
    }
}
