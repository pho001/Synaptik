package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.BatchNormTrainingResult;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.BatchNormStatistics;
import io.github.pho001.synaptik.tensor.operation.NeuralInference;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.precision.AutocastRules;
import java.util.List;
import java.util.Objects;
import java.util.stream.IntStream;

/**
 * Constructs named normalization sites without replacing their stable numerical semantics.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSoftmax"}
 */
public final class NormalizationOps {
    private NormalizationOps() { }

    /**
     * Normalizes floating values along one axis using the named stable softmax operation. Retains the input shape and applies the active autocast policy. When the rank is unknown, the signed axis is checked against the actual rank.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSoftmax"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor softmax(Tensor input, int axis) {
        return softmax(input, axis, false);
    }

    /**
     * Computes log-softmax directly, avoiding a separate logarithm of rounded probabilities. Retains the input shape and applies the active autocast policy. When the rank is unknown, the signed axis is checked against the actual rank.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLogSoftmax"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor logSoftmax(Tensor input, int axis) {
        return softmax(input, axis, true);
    }

    /**
     * Applies softmax or log-softmax jointly over the selected axis and every trailing axis,
     * retaining the original shape. A negative axis counts from the end, including at runtime.
     * @param input floating input
     * @param axis first axis in the normalized suffix
     * @param logarithm whether to return log probabilities directly
     * @return normalized tensor with the original shape
     */
    public static Tensor softmaxSuffix(Tensor input, int axis, boolean logarithm) {
        var shape = input.descriptor().shape();
        if (shape.isRanked()) {
            int selected = shape.normalizeAxis(axis);
            for (int trailing = shape.rank() - 1; trailing > selected; trailing--)
                if (shape.dimension(trailing).staticSize().orElse(-1) != 1)
                    return softmax(RuntimeShapeOps.flatten(input, selected), 1, logarithm).reshape(shape);
            return softmax(input, selected, logarithm);
        }
        var matrix = RuntimeShapeOps.flatten(input, axis, false);
        return RuntimeShapeOps.reshape(softmax(matrix, 1, logarithm), RuntimeShapeOps.shape(input), true);
    }

    private static Tensor softmax(Tensor input, int axis, boolean logarithm) {
        Objects.requireNonNull(input, "input");
        NeuralInference.requireFloating(input.descriptor(), "input");
        var shape = input.descriptor().shape();
        Tensor sizes = null;
        if (shape.isRanked()) axis = shape.normalizeAxis(axis);
        else {
            sizes = RuntimeShapeOps.shape(input);
            // Keep the selected axis independent without changing the persisted named operation.
            input = RuntimeShapeOps.reshape(input, RuntimeShapeOps.partition(input, axis).matrixSizes(), true);
            axis = 1;
        }
        var operation = logarithm ? new NeuralOperation.LogSoftmax(axis) : new NeuralOperation.Softmax(axis);
        var normalized = AutocastRules.produce(operation, List.of(input)).output(0);
        return sizes == null ? normalized : RuntimeShapeOps.reshape(normalized, sizes, true);
    }

    /**
     * Normalizes each trailing normalizedShape block by its mean and variance, optionally applying scale and bias of that shape. Output retains input shape with promoted floating dtype subject to active autocast. Affine parameters must match the normalized block or channel vector. Epsilon must be positive, finite and use the required scalar metadata dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLayerNorm"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param normalizedShape nonempty trailing block shape to normalize
     * @param epsilon finite positive stabilizer; use FLOAT64/FLOAT32/BFLOAT16 matching the result dtype, and FLOAT32 metadata for FLOAT16/FP8 results
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor layerNorm(Tensor input, Shape normalizedShape, ScalarValue epsilon) {
        Objects.requireNonNull(input, "input");
        return AutocastRules.produce(new NeuralOperation.LayerNorm(normalizedShape, epsilon), List.of(input)).output(0);
    }

    /**
     * Normalizes each trailing normalizedShape block by its mean and variance, optionally applying scale and bias of that shape. Output retains input shape with promoted floating dtype subject to active autocast. Affine parameters must match the normalized block or channel vector. Epsilon must be positive, finite and use the required scalar metadata dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLayerNorm"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param normalizedShape nonempty trailing block shape to normalize
     * @param scale floating multiplicative coefficient whose exact shape equals normalizedShape
     * @param bias floating additive coefficient whose exact shape equals normalizedShape
     * @param epsilon finite positive stabilizer; use FLOAT64/FLOAT32/BFLOAT16 matching the promoted input/scale/bias result dtype, and FLOAT32 metadata for FLOAT16/FP8 results
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor layerNorm(Tensor input, Shape normalizedShape, Tensor scale, Tensor bias, ScalarValue epsilon) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(normalizedShape, "normalizedShape");
        Objects.requireNonNull(scale, "scale");
        Objects.requireNonNull(bias, "bias");
        return AutocastRules.produce(new NeuralOperation.AffineLayerNorm(normalizedShape, epsilon), List.of(input, scale, bias)).output(0);
    }

    /**
     * Normalizes each trailing normalizedShape block by its root mean square, without mean subtraction, optionally applying scale. Output retains input shape with promoted floating dtype subject to active autocast. Affine parameters must match the normalized block or channel vector. Epsilon must be positive, finite and use the required scalar metadata dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRmsNorm"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param normalizedShape nonempty trailing block shape to normalize
     * @param epsilon finite positive stabilizer; use FLOAT64/FLOAT32/BFLOAT16 matching the result dtype, and FLOAT32 metadata for FLOAT16/FP8 results
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor rmsNorm(Tensor input, Shape normalizedShape, ScalarValue epsilon) {
        Objects.requireNonNull(input, "input");
        return AutocastRules.produce(new NeuralOperation.RmsNorm(normalizedShape, epsilon), List.of(input)).output(0);
    }

    /**
     * Normalizes each trailing normalizedShape block by its root mean square, without mean subtraction, optionally applying scale. Output retains input shape with promoted floating dtype subject to active autocast. Affine parameters must match the normalized block or channel vector. Epsilon must be positive, finite and use the required scalar metadata dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opRmsNorm"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param normalizedShape nonempty trailing block shape to normalize
     * @param scale floating multiplicative coefficient whose exact shape equals normalizedShape
     * @param epsilon finite positive stabilizer; use FLOAT64/FLOAT32/BFLOAT16 matching the promoted input/scale result dtype, and FLOAT32 metadata for FLOAT16/FP8 results
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor rmsNorm(Tensor input, Shape normalizedShape, Tensor scale, ScalarValue epsilon) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(normalizedShape, "normalizedShape");
        Objects.requireNonNull(scale, "scale");
        return AutocastRules.produce(new NeuralOperation.AffineRmsNorm(normalizedShape, epsilon), List.of(input, scale)).output(0);
    }

    /**
     * Normalizes with supplied running statistics; no state is updated or mutated. Output retains input shape with promoted floating dtype subject to active autocast. Affine parameters must match the normalized block or channel vector. Epsilon must be positive, finite and use the required scalar metadata dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opBatchNormInference"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param channelAxis channel axis; negative values count from the end
     * @param scale rank-one floating multiplicative coefficient with one element per selected channel
     * @param bias rank-one floating additive coefficient with one element per selected channel
     * @param runningMean rank-one running channel means
     * @param runningVariance rank-one running channel variances
     * @param epsilon finite positive stabilizer; use FLOAT64/FLOAT32/BFLOAT16 matching the promoted input/affine/statistic result dtype, and FLOAT32 metadata for FLOAT16/FP8 results
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor batchNormInference(Tensor input, int channelAxis, Tensor scale, Tensor bias, Tensor runningMean, Tensor runningVariance, ScalarValue epsilon) {
        List<Tensor> inputs = batchInputs(input, scale, bias, runningMean, runningVariance);
        Objects.requireNonNull(epsilon, "epsilon");
        int axis = batchAxis(inputs, channelAxis, "batchNormInference");
        return AutocastRules.produce(new NeuralOperation.BatchNormInference(axis, epsilon), inputs).output(0);
    }

    /**
     * Normalizes with batch statistics over all non-channel axes and returns symbolic updated running mean and variance. Callers must explicitly retain the returned state. Output retains input shape with promoted floating dtype subject to active autocast. Affine parameters must match the normalized block or channel vector. Epsilon must be positive, finite and use the required scalar metadata dtype.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opBatchNormTraining"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param channelAxis channel axis; negative values count from the end
     * @param scale rank-one floating multiplicative coefficient with one element per selected channel
     * @param bias rank-one floating additive coefficient with one element per selected channel
     * @param runningMean rank-one running channel means
     * @param runningVariance rank-one running channel variances
     * @param momentum finite weight on the new running statistic in [0,1]; use FLOAT64/FLOAT32/BFLOAT16 matching the promoted result dtype, and FLOAT32 for FLOAT16/FP8 results
     * @param epsilon finite positive stabilizer; use FLOAT64/FLOAT32/BFLOAT16 matching the promoted input/affine/statistic result dtype, and FLOAT32 metadata for FLOAT16/FP8 results
     * @return normalized output and updated running mean and variance
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static BatchNormTrainingResult batchNormTraining(Tensor input, int channelAxis, Tensor scale, Tensor bias, Tensor runningMean, Tensor runningVariance, ScalarValue momentum, ScalarValue epsilon) {
        List<Tensor> inputs = batchInputs(input, scale, bias, runningMean, runningVariance);
        Objects.requireNonNull(momentum, "momentum");
        Objects.requireNonNull(epsilon, "epsilon");
        int axis = batchAxis(inputs, channelAxis, "batchNormTraining");
        TensorProducer producer = AutocastRules.produce(new NeuralOperation.BatchNormTraining(axis, momentum, epsilon), inputs);
        return new BatchNormTrainingResult(producer.output(0), producer.output(1), producer.output(2));
    }

    /**
     * Expands layer, RMS or batch normalization into ordinary tensor primitives.
     * A symbolic non-affine suffix must be bound by the input's own descriptor.
     */
    public static List<Tensor> composition(NeuralOperation operation, List<Tensor> inputs) {
        var output = NeuralInference.infer(operation, inputs.stream().map(Tensor::descriptor).toList()).getFirst().dataType();
        var work = output == DataType.FLOAT64 ? output : DataType.FLOAT32;
        return switch (operation) {
            case NeuralOperation.LayerNorm op -> List.of(suffix(inputs, op.normalizedShape(), op.epsilon(), work, false).cast(output));
            case NeuralOperation.AffineLayerNorm op -> List.of(suffix(inputs, op.normalizedShape(), op.epsilon(), work, false).cast(output));
            case NeuralOperation.RmsNorm op -> List.of(suffix(inputs, op.normalizedShape(), op.epsilon(), work, true).cast(output));
            case NeuralOperation.AffineRmsNorm op -> List.of(suffix(inputs, op.normalizedShape(), op.epsilon(), work, true).cast(output));
            case NeuralOperation.BatchNormInference op -> batch(inputs, op.channelAxis(), op.epsilon(), null, work, output);
            case NeuralOperation.BatchNormTraining op -> batch(inputs, op.channelAxis(), op.epsilon(), op.momentum(), work, output);
            default -> throw new IllegalArgumentException("Expected layer, RMS or batch normalization");
        };
    }

    private static Tensor suffix(List<Tensor> inputs, Shape normalized, ScalarValue epsilon, DataType work, boolean rms) {
        var x = inputs.getFirst();
        var shape = x.descriptor().shape();
        int start = shape.rank() - normalized.rank();
        int[] axes = IntStream.range(start, shape.rank()).toArray();
        Tensor invalid = null;
        boolean dynamic = !normalized.isFullyStatic();
        for (int axis : axes) dynamic |= shape.dimension(axis).isDynamic();
        if (dynamic) {
            var suffix = RuntimeShapeOps.shape(x, start, shape.rank());
            if (inputs.size() > 1) {
                for (int i = 1; i < inputs.size(); i++) {
                    var mismatch = suffix.notEqualTo(RuntimeShapeOps.shape(inputs.get(i)));
                    invalid = either(invalid, mismatch.cast(DataType.INT64).max(0).notEqualTo(index(0)));
                }
            } else {
                for (int i = 0; i < normalized.rank(); i++) {
                    var expected = normalized.dimension(i);
                    if (expected.equals(shape.dimension(start + i))) continue;
                    var extent = expected.staticSize();
                    if (extent.isEmpty()) {
                        // Do not erase an independent dimension constraint just because it has no tensor operand.
                        throw new IllegalArgumentException("Normalization suffix extent at axis " + i + " has no operand binding");
                    }
                    invalid = either(invalid, suffix.gather(index(i), 0).notEqualTo(index(extent.getAsLong())));
                }
            }
        }
        x = check(x, invalid).cast(work);
        var centered = rms ? x : x.sub(x.mean(axes, true));
        var inverse = centered.mul(centered).mean(axes, true).add(Tensor.scalar(epsilon).cast(work)).rsqrt();
        var y = centered.mul(inverse);
        if (inputs.size() > 1) y = y.mul(inputs.get(1).cast(work));
        if (inputs.size() > 2) y = y.add(inputs.get(2).cast(work));
        return y;
    }

    private static List<Tensor> batch(List<Tensor> inputs, int channel, ScalarValue epsilon, ScalarValue momentum,
                                      DataType work, DataType output) {
        var x = inputs.getFirst();
        var shape = x.descriptor().shape();
        int axis = shape.normalizeAxis(channel);
        int[] axes = IntStream.range(0, shape.rank()).filter(i -> i != axis).toArray();
        Tensor channels = null, invalid = null, samples = null;
        for (int i = 1; i < inputs.size(); i++) {
            var length = inputs.get(i).descriptor().shape().dimension(0);
            if (shape.dimension(axis).isDynamic() || length.isDynamic()) {
                if (channels == null) channels = RuntimeShapeOps.extent(x, axis);
                invalid = either(invalid, channels.notEqualTo(RuntimeShapeOps.extent(inputs.get(i), 0)));
            }
        }
        if (momentum != null) {
            if (shape.isFullyStatic()) {
                long count = 1;
                for (int i : axes) count = Math.multiplyExact(count, shape.dimension(i).staticSize().orElseThrow());
                samples = index(count);
            } else {
                if (channels == null) channels = RuntimeShapeOps.extent(x, axis);
                samples = Tensor.concat(0, RuntimeShapeOps.shape(x, 0, axis),
                        RuntimeShapeOps.shape(x, axis + 1, shape.rank())).prod(0);
                invalid = either(invalid, channels.greaterThan(index(0))
                        .logicalAnd(samples.lessThan(index(BatchNormStatistics.minimumSamples()))));
            }
        }
        x = check(x, invalid).cast(work);
        var runningMean = lift(inputs.get(3).cast(work), axes);
        var runningVariance = lift(inputs.get(4).cast(work), axes);
        var one = Tensor.scalar(ScalarValue.one(work));
        BatchNormStatistics.Training<Tensor> stats = null;
        if (momentum != null) {
            var count = samples;
            stats = BatchNormStatistics.training(new BatchArithmetic(axes), x, runningMean, runningVariance,
                    Tensor.scalar(momentum).cast(work), one,
                    correction -> (correction == 0 ? count : count.sub(index(correction))).cast(work));
        }
        var centered = stats == null ? x.sub(runningMean) : stats.centered();
        var variance = stats == null ? runningVariance : stats.variance();
        var inverse = one.div(variance.add(Tensor.scalar(epsilon).cast(work)).sqrt());
        var y = centered.mul(inverse).mul(lift(inputs.get(1).cast(work), axes)).add(lift(inputs.get(2).cast(work), axes));
        if (stats == null) return List.of(y.cast(output));
        return List.of(y.cast(output), channelVector(stats.nextMean(), axes).cast(output),
                channelVector(stats.nextVariance(), axes).cast(output), channelVector(stats.mean(), axes).cast(output),
                channelVector(inverse, axes).cast(output));
    }

    private record BatchArithmetic(int[] axes) implements BatchNormStatistics.Arithmetic<Tensor> {
        @Override public Tensor binary(BatchNormStatistics.Binary operation, Tensor left, Tensor right) {
            return switch (operation) {
                case ADD -> left.add(right);
                case DIVIDE -> left.div(right);
                case MULTIPLY -> left.mul(right);
                case SUBTRACT -> left.sub(right);
            };
        }

        @Override public Tensor sum(Tensor data) { return data.sum(axes, true); }
        @Override public Tensor broadcastChannels(Tensor channels) { return channels; }
    }

    private static Tensor lift(Tensor value, int[] axes) {
        for (int axis : axes) value = value.expandDims(axis);
        return value;
    }

    private static Tensor channelVector(Tensor value, int[] axes) {
        for (int i = axes.length - 1; i >= 0; i--) value = value.squeeze(axes[i]);
        return value;
    }

    private static Tensor either(Tensor previous, Tensor next) { return previous == null ? next : previous.logicalOr(next); }

    private static Tensor check(Tensor value, Tensor invalid) {
        if (invalid == null) return value;
        return RuntimeShapeOps.reshape(value, RuntimeShapeOps.shape(value).add(IndexOps.checkedZero(invalid)), true,
                value.descriptor().shape());
    }

    private static Tensor index(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    private static List<Tensor> batchInputs(Tensor input, Tensor scale, Tensor bias, Tensor mean, Tensor variance) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(scale, "scale");
        Objects.requireNonNull(bias, "bias");
        Objects.requireNonNull(mean, "runningMean");
        Objects.requireNonNull(variance, "runningVariance");
        return List.of(input, scale, bias, mean, variance);
    }

    private static int batchAxis(List<Tensor> inputs, int axis, String name) {
        String[] roles = {"input", "scale", "bias", "runningMean", "runningVariance"};
        for (int index = 0; index < 5; index++) NeuralInference.requireFloating(inputs.get(index).descriptor(), name + " " + roles[index]);
        Shape shape = inputs.getFirst().descriptor().shape();
        if (shape.rank() < 2) throw new IllegalArgumentException(name + " input rank must be at least 2, but was " + shape.rank());
        return shape.normalizeAxis(axis);
    }
}
