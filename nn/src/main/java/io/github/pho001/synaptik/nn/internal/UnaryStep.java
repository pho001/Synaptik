package io.github.pho001.synaptik.nn.internal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ActivationOps;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.PoolingOps;
import io.github.pho001.synaptik.tensor.ops.TransformOps;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.Arrays;
import java.util.Map;
import java.util.Objects;
import java.util.function.UnaryOperator;

/** A tensor operation and the metadata shared by its standalone and sequential forms. */
public record UnaryStep(String kind, UnaryOperator<Tensor> operation, Map<String, String> attributes) {
    public static final UnaryStep IDENTITY = new UnaryStep("identity", UnaryOperator.identity(), Map.of());
    public static final UnaryStep TANH = new UnaryStep("Tanh", Tensor::tanh, Map.of());
    public static final UnaryStep SIGMOID = new UnaryStep("Sigmoid", Tensor::sigmoid, Map.of());
    public static final UnaryStep GELU = new UnaryStep("gelu", Tensor::gelu, Map.of());
    public static final UnaryStep GELU_TANH_APPROXIMATION =
            new UnaryStep("geluTanhApproximation", Tensor::geluTanhApproximation, Map.of());
    public static final UnaryStep SILU = new UnaryStep("silu", Tensor::silu, Map.of());
    public static final UnaryStep SOFTPLUS = new UnaryStep("softplus", input -> {
        DataType type = input.descriptor().dataType();
        if (!type.isFloating()) throw new IllegalArgumentException("Activation requires a floating input, got " + type);
        return ActivationOps.softplus(input);
    }, Map.of());
    public static final UnaryStep ZEROS_LIKE = new UnaryStep("zerosLike", CreationOps::zerosLike, Map.of());
    public static final UnaryStep ONES_LIKE = new UnaryStep("onesLike", CreationOps::onesLike, Map.of());
    public static final UnaryStep GLOBAL_AVERAGE_POOL_1D = globalPool(1, true);
    public static final UnaryStep GLOBAL_MAX_POOL_1D = globalPool(1, false);
    public static final UnaryStep GLOBAL_AVERAGE_POOL_2D = globalPool(2, true);
    public static final UnaryStep GLOBAL_MAX_POOL_2D = globalPool(2, false);
    public static final UnaryStep GLOBAL_AVERAGE_POOL_3D = globalPool(3, true);
    public static final UnaryStep GLOBAL_MAX_POOL_3D = globalPool(3, false);

    public static UnaryStep leakyRelu(double negativeSlope) {
        return new UnaryStep("leakyRelu", input -> {
            DataType type = input.descriptor().dataType();
            ScalarValue slope = floatingCoefficient(type, negativeSlope, "negativeSlope");
            return Tensor.where(input.greaterOrEqual(Tensor.scalar(ScalarValue.zero(type))), input, input.mul(slope));
        }, Map.of("negativeSlope", Double.toString(negativeSlope)));
    }

    public static UnaryStep elu(double alpha) {
        return new UnaryStep("elu", input -> {
            DataType type = input.descriptor().dataType();
            ScalarValue scale = floatingCoefficient(type, alpha, "alpha");
            ScalarValue zero = ScalarValue.zero(type);
            return Tensor.where(input.greaterOrEqual(Tensor.scalar(zero)), input, input.minimum(zero).expm1().mul(scale));
        }, Map.of("alpha", Double.toString(alpha)));
    }

    private static ScalarValue floatingCoefficient(DataType type, double value, String name) {
        if (!Double.isFinite(value)) throw new IllegalArgumentException(name + " must be finite");
        return switch (type) {
            case FLOAT64 -> ScalarValue.float64(value);
            case FLOAT32 -> ScalarValue.float32((float) value);
            case FLOAT16 -> ScalarValue.float16((float) value);
            case BFLOAT16 -> ScalarValue.bfloat16((float) value);
            case FLOAT8_E4M3 -> ScalarValue.float8E4m3((float) value);
            case FLOAT8_E5M2 -> ScalarValue.float8E5m2((float) value);
            case INT32, INT64, BOOL -> throw new IllegalArgumentException("Activation requires a floating input, got " + type);
        };
    }

    public static UnaryStep softmax(int axis) {
        return new UnaryStep("softmax", input -> input.softmax(axis), Map.of("axis", Integer.toString(axis)));
    }

    public static UnaryStep logSoftmax(int axis) {
        return new UnaryStep("logSoftmax", input -> input.logSoftmax(axis), Map.of("axis", Integer.toString(axis)));
    }

    private static UnaryStep globalPool(int spatialDimensions, boolean average) {
        String kind = (average ? "globalAveragePool" : "globalMaxPool") + spatialDimensions + "d";
        int expectedRank = spatialDimensions + 2;
        return new UnaryStep(kind, input -> {
            int rank = input.descriptor().shape().rank();
            if (rank != expectedRank)
                throw new IllegalArgumentException("Channels-first pooling requires rank " + expectedRank + "; actual=" + rank);
            return PoolingOps.global(input, average, false);
        }, Map.of("spatialDimensions", Integer.toString(spatialDimensions)));
    }

    public static UnaryStep reshape(Shape shape) {
        Objects.requireNonNull(shape, "shape");
        return new UnaryStep("reshape", input -> input.reshape(shape), Map.of("shape", shape.toString()));
    }

    public static UnaryStep flatten(int startAxis, int endAxis) {
        return new UnaryStep("Flatten", input -> TransformOps.flattenRange(input, startAxis, endAxis),
                Map.of("startAxis", Integer.toString(startAxis), "endAxis", Integer.toString(endAxis)));
    }

    public static UnaryStep squeeze(int axis) {
        return new UnaryStep("squeeze", input -> input.squeeze(axis), Map.of("axis", Integer.toString(axis)));
    }

    public static UnaryStep expandDims(int axis) {
        return new UnaryStep("expandDims", input -> input.expandDims(axis), Map.of("axis", Integer.toString(axis)));
    }

    public static UnaryStep permute(int[] axes) {
        int[] order = Objects.requireNonNull(axes, "axes").clone();
        return new UnaryStep("permute", input -> input.permute(order), Map.of("axes", Arrays.toString(order)));
    }

    public static UnaryStep expand(Shape shape) {
        Objects.requireNonNull(shape, "shape");
        return new UnaryStep("expand", input -> input.expand(shape), Map.of("shape", shape.toString()));
    }

    public static UnaryStep tile(long[] repeats) {
        long[] counts = Objects.requireNonNull(repeats, "repeats").clone();
        return new UnaryStep("tile", input -> input.tile(counts), Map.of("repeats", Arrays.toString(counts)));
    }

    public static UnaryStep sliceAxis(int axis, long start, long end, long step) {
        return new UnaryStep("sliceAxis", input -> input.sliceAxis(axis, start, end, step),
                Map.of("axis", Integer.toString(axis), "start", Long.toString(start),
                        "end", Long.toString(end), "step", Long.toString(step)));
    }

    public static UnaryStep pad(long[] before, long[] after, ScalarValue value) {
        long[] low = Objects.requireNonNull(before, "before").clone();
        long[] high = Objects.requireNonNull(after, "after").clone();
        Objects.requireNonNull(value, "value");
        return new UnaryStep("pad", input -> input.pad(low, high, value),
                Map.of("before", Arrays.toString(low), "after", Arrays.toString(high), "value", value.toString()));
    }

    public static UnaryStep cast(DataType targetType) {
        Objects.requireNonNull(targetType, "targetType");
        return new UnaryStep("cast", input -> input.cast(targetType), Map.of("targetType", targetType.name()));
    }

    public static UnaryStep select(int axis, long index) {
        return new UnaryStep("select", input -> input.select(axis, index),
                Map.of("axis", Integer.toString(axis), "index", Long.toString(index)));
    }

    public static UnaryStep oneHot(long depth) {
        return new UnaryStep("oneHot", input -> input.oneHot(depth), Map.of("depth", Long.toString(depth)));
    }

    public static UnaryStep argMax(int axis, boolean keepDimensions) {
        return new UnaryStep("argMax", input -> input.argMax(axis, keepDimensions),
                extremaAttributes(axis, keepDimensions));
    }

    public static UnaryStep argMin(int axis, boolean keepDimensions) {
        return new UnaryStep("argMin", input -> input.argMin(axis, keepDimensions),
                extremaAttributes(axis, keepDimensions));
    }

    private static Map<String, String> extremaAttributes(int axis, boolean keepDimensions) {
        return Map.of("axis", Integer.toString(axis), "keepDimensions", Boolean.toString(keepDimensions));
    }

    public static UnaryStep topKValues(long k, int axis) {
        return new UnaryStep("topKValues", input -> input.topK(k, axis).values(), topKAttributes(k, axis));
    }

    public static UnaryStep topKIndices(long k, int axis) {
        return new UnaryStep("topKIndices", input -> input.topK(k, axis).indices(), topKAttributes(k, axis));
    }

    public static Map<String, String> topKAttributes(long k, int axis) {
        return Map.of("k", Long.toString(k), "axis", Integer.toString(axis));
    }

    public static UnaryStep full(Shape shape, ScalarValue value) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(value, "value");
        return new UnaryStep("full", ignored -> Tensor.full(shape, value),
                Map.of("shape", shape.toString(), "value", value.toString()));
    }

    public static UnaryStep iota(Shape shape, int axis, DataType type) {
        Objects.requireNonNull(shape, "shape");
        Objects.requireNonNull(type, "type");
        return new UnaryStep("iota", ignored -> Tensor.iota(shape, axis, type),
                Map.of("shape", shape.toString(), "axis", Integer.toString(axis), "type", type.name()));
    }
}
