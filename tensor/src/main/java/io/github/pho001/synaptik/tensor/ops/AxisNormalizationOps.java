package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.precision.Autocast;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeTransforms;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.List;
import java.util.function.UnaryOperator;

/** Composes trailing-axis normalization with explicit statistics and affine precision. */
public final class AxisNormalizationOps {
    private static final StaticDimension SINGLETON = new StaticDimension(1);

    private AxisNormalizationOps() {}

    /** Normalized values and saved statistics, with the reduced dimensions retained as ones. */
    public record LayerResult(Tensor output, Tensor mean, Tensor inverseStandardDeviation) {}

    /**
     * Computes centered population normalization in {@code stashType}, then applies a scale and
     * optional bias in the input dtype. The affine operands must broadcast to, not widen, the actual input.
     * Only FLOAT32 and BFLOAT16 are supported as the statistics dtype.
     */
    public static LayerResult layer(Tensor input, Tensor scale, Tensor bias, long axis,
                                    DataType stashType, float epsilon) {
        return Autocast.disabled().call(() -> layerCore(input, scale, bias, axis, stashType, epsilon));
    }

    private static LayerResult layerCore(Tensor input, Tensor scale, Tensor bias, long axis,
                                         DataType stashType, float epsilon) {
        var type = floatingType(input);
        if (floatingType(scale) != type || bias != null && floatingType(bias) != type) {
            throw new IllegalArgumentException("LayerNormalization X, Scale and B must have the same dtype");
        }
        if (stashType != DataType.FLOAT32 && stashType != DataType.BFLOAT16) {
            throw new IllegalArgumentException("LayerNormalization stash_type must be FLOAT or BFLOAT16");
        }
        var meanOf = suffixMean(input, axis);
        scale = affine(scale, input);
        if (bias != null) bias = affine(bias, input);

        var work = cast(input, stashType);
        var mean = meanOf.apply(work);
        var centered = work.sub(mean);
        var variance = meanOf.apply(centered.mul(centered));
        var inverseStandardDeviation = variance.add(coefficient(stashType, epsilon)).sqrt().reciprocal();
        var output = cast(centered.mul(inverseStandardDeviation), type).mul(scale);
        if (bias != null) output = output.add(bias);
        return new LayerResult(output, mean, inverseStandardDeviation);
    }

    /**
     * Computes root mean square normalization in {@code stashType}. Normalized values round to the
     * input dtype before conversion to the scale dtype; scaling and the output use that scale dtype.
     * The scale must broadcast to, not widen, the actual input.
     */
    public static Tensor rms(Tensor input, Tensor scale, long axis, DataType stashType, float epsilon) {
        return Autocast.disabled().call(() -> rmsCore(input, scale, axis, stashType, epsilon));
    }

    private static Tensor rmsCore(Tensor input, Tensor scale, long axis, DataType stashType, float epsilon) {
        var inputType = floatingType(input);
        var scaleType = floatingType(scale);
        var epsilonValue = coefficient(stashType, epsilon);
        var meanOf = suffixMean(input, axis);
        scale = affine(scale, input);

        var work = cast(input, stashType);
        var rms = meanOf.apply(work.mul(work)).add(epsilonValue).sqrt();
        return cast(cast(work.div(rms), inputType), scaleType).mul(scale);
    }

    private static Tensor affine(Tensor parameter, Tensor input) {
        var target = input.descriptor().shape();
        var source = parameter.descriptor().shape();
        if (source.equals(Shape.scalar())) return parameter;
        if (!source.isRanked() || !target.isRanked()) {
            var sourceSizes = RuntimeShapeOps.shape(parameter);
            var targetSizes = RuntimeShapeOps.shape(input);
            var gap = RuntimeShapeOps.extent(targetSizes, 0).sub(RuntimeShapeOps.extent(sourceSizes, 0));
            var zero = Tensor.scalar(ScalarValue.int64(0));
            var one = ScalarValue.int64(1);
            var padding = gap.add(IndexOps.checkedZero(gap.lessThan(zero)));
            var aligned = Tensor.concat(0, RuntimeShapeOps.full(padding.expandDims(0), one), sourceSizes);
            var different = aligned.notEqualTo(Tensor.scalar(one)).logicalAnd(aligned.notEqualTo(targetSizes));
            var invalid = different.cast(DataType.INT64).sum().greaterThan(zero);
            var checked = targetSizes.add(IndexOps.checkedZero(invalid));
            return new TensorProducer(new Operation.ExpandFromShape(target), List.of(parameter, checked)).output(0);
        }
        ShapeTransforms.expand(source, target);
        // Plain elementwise broadcasting is enough when every aligned extent is known compatible.
        // With unresolved extents, a directional Expand enforces the otherwise missing constraint
        // at specialization and preserves the input shape in the output descriptor.
        int offset = target.rank() - source.rank();
        for (int i = 0; i < source.rank(); i++) {
            var dimension = source.dimension(i);
            if (!dimension.equals(SINGLETON) && !dimension.equals(target.dimension(offset + i))) {
                return parameter.expand(target);
            }
        }
        return parameter;
    }

    private static UnaryOperator<Tensor> suffixMean(Tensor input, long axis) {
        var shape = input.descriptor().shape();
        if (shape.isRanked()) {
            var axes = trailingAxes(shape, axis);
            return value -> value.mean(axes, true);
        }
        var axes = RuntimeShapeOps.suffixAxes(input, axis);
        return value -> RuntimeShapeOps.reduce(value, axes, Operation.ReduceKind.MEAN, true, false);
    }

    private static int[] trailingAxes(Shape shape, long axis) {
        int rank = shape.rank();
        if (axis < -rank || axis >= rank) {
            throw new IllegalArgumentException("Normalization axis " + axis + " is out of range for rank " + rank);
        }
        int first = (int) (axis < 0 ? axis + rank : axis);
        var axes = new int[rank - first];
        for (int i = 0; i < axes.length; i++) axes[i] = first + i;
        return axes;
    }

    private static DataType floatingType(Tensor value) {
        var type = value.descriptor().dataType();
        return switch (type) {
            case FLOAT16, BFLOAT16, FLOAT32, FLOAT64 -> type;
            default -> throw new IllegalArgumentException("Unsupported normalization dtype: " + type);
        };
    }

    private static Tensor cast(Tensor value, DataType type) {
        return value.descriptor().dataType() == type ? value : value.cast(type);
    }

    private static ScalarValue coefficient(DataType stashType, float epsilon) {
        return switch (stashType) {
            case FLOAT16 -> ScalarValue.float16(epsilon);
            case BFLOAT16 -> ScalarValue.bfloat16(epsilon);
            case FLOAT32 -> ScalarValue.float32(epsilon);
            case FLOAT64 -> ScalarValue.float64(epsilon);
            default -> throw new IllegalArgumentException("Unsupported normalization stash_type: " + stashType);
        };
    }
}
