package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Arrays;
import java.util.Set;

/** Batch normalization with population variance and momentum weighting the old state. */
public final class PopulationBatchNormOps {
    private static final Dimension ONE = new StaticDimension(1);

    private PopulationBatchNormOps() {}

    /** Parameter layout for a batch-first input. */
    public enum Layout {
        /** One parameter per channel (axis 1); statistics reduce batch and spatial axes. */
        CHANNELS,
        /** One parameter per feature; statistics reduce only the batch axis. */
        FEATURES
    }

    /** Statistics optionally returned during training. */
    public enum Statistic { RUNNING_MEAN, RUNNING_VARIANCE, BATCH_MEAN, BATCH_VARIANCE }

    /** Training outputs; unrequested statistics are null. */
    public record TrainingResult(Tensor output, Tensor runningMean, Tensor runningVariance,
                                 Tensor batchMean, Tensor batchVariance) {}

    /** Normalizes with supplied statistics and applies the affine transform. */
    public static Tensor inference(Tensor input, Tensor scale, Tensor bias, Tensor mean, Tensor variance,
                                   Layout layout, float epsilon) {
        var shape = inputShape(input);
        var statistics = statisticShape(shape, layout);
        var parameters = new Tensor[]{scale, bias, mean, variance};
        checkParameterShapes(parameters, statistics);
        var xType = type(input);
        if (layout == Layout.CHANNELS && xType == type(scale) && xType == type(mean) && nativeEpsilon(xType, epsilon)) {
            return input.batchNormInference(1, scale, bias, mean, variance,
                    xType == DataType.FLOAT16 ? ScalarValue.float32(epsilon) : coefficient(xType, epsilon));
        }
        alignParameters(parameters, statistics);
        var broadcast = broadcastShape(shape, statistics, layout);
        var work = workingType(workingType(xType, type(scale)), type(mean));
        var centered = cast(input, work).sub(inShape(cast(parameters[2], work), broadcast));
        return normalize(centered, parameters[3], parameters[0], parameters[1], broadcast, work, xType, epsilon);
    }

    /**
     * Normalizes with the current population statistics. Running statistics combine the previous
     * value times momentum with the current value times (1 - momentum). This is distinct from
     * {@link NormalizationOps}, whose training operation updates running variance with an unbiased estimate.
     */
    public static TrainingResult training(Tensor input, Tensor scale, Tensor bias, Tensor previousMean,
                                          Tensor previousVariance, Layout layout, float epsilon, float momentum,
                                          Set<Statistic> outputs) {
        var shape = inputShape(input);
        var statistics = statisticShape(shape, layout);
        var parameters = new Tensor[]{scale, bias, previousMean, previousVariance};
        checkParameterShapes(parameters, statistics);
        alignParameters(parameters, statistics);
        var broadcast = broadcastShape(shape, statistics, layout);
        var xType = type(input);
        var reductionType = workingType(xType, xType);
        var work = workingType(xType, type(scale));
        var batch = cast(input, reductionType);
        var axes = new int[layout == Layout.CHANNELS ? shape.rank() - 1 : 1];
        for (int i = 1; i < axes.length; i++) axes[i] = i + 1;
        var mean = batch.mean(axes, false);
        var centered = batch.sub(inShape(mean, broadcast));
        var variance = centered.mul(centered).mean(axes, false);
        var output = normalize(centered, variance, parameters[0], parameters[1], broadcast, work, xType, epsilon);
        return new TrainingResult(output,
                outputs.contains(Statistic.RUNNING_MEAN) ? running(parameters[2], mean, statistics, momentum) : null,
                outputs.contains(Statistic.RUNNING_VARIANCE) ? running(parameters[3], variance, statistics, momentum) : null,
                outputs.contains(Statistic.BATCH_MEAN) ? cast(mean, xType) : null,
                outputs.contains(Statistic.BATCH_VARIANCE) ? cast(variance, xType) : null);
    }

    private static Shape inputShape(Tensor input) {
        var shape = input.descriptor().shape();
        if (!shape.isRanked() || shape.rank() < 2 || !type(input).isFloating()) {
            throw new IllegalArgumentException("Batch normalization requires a floating batch-first input of rank at least two");
        }
        return shape;
    }

    private static Shape statisticShape(Shape shape, Layout layout) {
        return switch (layout) {
            case CHANNELS -> Shape.ofDimensions(shape.dimension(1));
            case FEATURES -> Shape.ofDimensions(shape.dimensions().subList(1, shape.rank()).toArray(Dimension[]::new));
        };
    }

    private static Shape broadcastShape(Shape input, Shape statistics, Layout layout) {
        if (layout == Layout.FEATURES || input.rank() == 2) return statistics;
        var dimensions = new Dimension[input.rank() - 1];
        Arrays.fill(dimensions, ONE);
        dimensions[0] = statistics.dimension(0);
        return Shape.ofDimensions(dimensions);
    }

    private static void checkParameterShapes(Tensor[] parameters, Shape expected) {
        if (!type(parameters[0]).isFloating() || !type(parameters[2]).isFloating()
                || type(parameters[0]) != type(parameters[1]) || type(parameters[2]) != type(parameters[3])) {
            throw new IllegalArgumentException("Batch normalization expects matching floating affine and statistics pairs");
        }
        for (int i = 0; i < parameters.length; i++) {
            if (parameters[i].descriptor().shape().rank() != expected.rank()) {
                throw new IllegalArgumentException("BatchNormalization input " + (i + 1) + " must have parameter rank " + expected.rank());
            }
        }
        for (int axis = 0; axis < expected.rank(); axis++) {
            var dimension = expected.dimension(axis);
            for (int i = 0; i < parameters.length; i++) {
                if (parameters[i].descriptor().shape().dimension(axis) instanceof StaticDimension size) {
                    if (dimension instanceof StaticDimension fixed && !fixed.equals(size)) {
                        throw new IllegalArgumentException("BatchNormalization input " + (i + 1)
                                + " has an incompatible parameter extent at axis " + axis);
                    }
                    dimension = size;
                }
            }
        }
    }

    private static void alignParameters(Tensor[] parameters, Shape statistics) {
        for (int i = 0; i < parameters.length; i++) {
            var actual = parameters[i].descriptor().shape();
            if (actual.equals(statistics)) continue;
            var checked = new Dimension[actual.rank()];
            for (int axis = 0; axis < checked.length; axis++) {
                var expected = statistics.dimension(axis);
                var provided = actual.dimension(axis);
                checked[axis] = expected.equals(provided) ? expected
                        : DimensionExpressions.add(expected, DimensionExpressions.equalityCheck(expected, provided));
            }
            parameters[i] = parameters[i].reshape(Shape.ofDimensions(checked)).reshape(statistics);
        }
    }

    private static Tensor normalize(Tensor centered, Tensor variance, Tensor scale, Tensor bias, Shape broadcast,
                                    DataType work, DataType storage, float epsilon) {
        var deviation = inShape(cast(variance, work), broadcast).add(scalar(work, epsilon)).sqrt();
        var y = cast(centered, work).div(deviation)
                .mul(inShape(cast(scale, work), broadcast)).add(inShape(cast(bias, work), broadcast));
        return cast(y, storage);
    }

    private static Tensor running(Tensor previous, Tensor current, Shape shape, float momentum) {
        var work = workingType(type(previous), type(current));
        var prior = inShape(cast(previous, work), shape).mul(scalar(work, momentum));
        var update = cast(current, work).mul(scalar(work, 1.0 - momentum));
        return cast(prior.add(update), type(previous));
    }

    private static Tensor inShape(Tensor value, Shape shape) {
        return value.descriptor().shape().equals(shape) ? value : value.reshape(shape);
    }

    private static Tensor cast(Tensor value, DataType type) {
        return type(value) == type ? value : value.cast(type);
    }

    private static DataType type(Tensor value) {
        return value.descriptor().dataType();
    }

    private static boolean nativeEpsilon(DataType type, float epsilon) {
        if (!Float.isFinite(epsilon) || epsilon <= 0) return false;
        // Keep the FLOAT coefficient intact when the existing inference op works in a narrow type.
        return switch (type) {
            case FLOAT16 -> Float16Bits.toFloat(Float16Bits.fromFloat(epsilon)) == epsilon;
            case BFLOAT16 -> BFloat16Bits.toFloat(BFloat16Bits.fromFloat(epsilon)) == epsilon;
            default -> true;
        };
    }

    private static DataType workingType(DataType a, DataType b) {
        return a == DataType.FLOAT64 || b == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
    }

    private static ScalarValue scalar(DataType type, double value) {
        return type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value);
    }

    private static ScalarValue coefficient(DataType type, float value) {
        return switch (type) {
            case BFLOAT16 -> ScalarValue.bfloat16(value);
            case FLOAT32 -> ScalarValue.float32(value);
            case FLOAT64 -> ScalarValue.float64(value);
            default -> throw new IllegalArgumentException("Unsupported batch normalization dtype: " + type);
        };
    }
}
