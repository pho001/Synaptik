package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** Pure descriptor rules for named neural operations. Unresolved equality obligations are deferred.
 * <p>Use this family-specific helper when the operation family is already known; {@link OperationInference} is the general entry point. Inference works on dtype/shape metadata and never evaluates tensor values. Symbolic dimensions retain deferred constraints where the operation permits them.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="neuralInference"}
 *
 */
public final class NeuralInference {
    private NeuralInference() { }

    /**
     * Validates ordered input descriptors and infers canonical output slots. Checks floating parameters, normalization domains, loss targets and attention batch/embedding compatibility. This method does not execute numerical values, allocate tensor storage or establish backend support.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
     * var outputs = NeuralInference.infer(new NeuralOperation.Softmax(1), List.of(input));
     * // One FLOAT32 [2,3] descriptor; no probabilities are evaluated.
     * }</pre>
     *
     * @param operation non-null immutable typed operation and its semantic parameters
     * @param inputs non-null descriptors in operation operand order, with no null elements
     * @return immutable descriptors in canonical output-slot order
     * @throws IllegalArgumentException if operand count, dtype category, shape or stored operation parameters are incompatible
     * @throws NullPointerException if the operation, input list or required descriptor metadata is null
     */
    public static List<TensorDescriptor> infer(NeuralOperation operation, List<TensorDescriptor> inputs) {
        Objects.requireNonNull(operation, "operation");
        inputs = List.copyOf(inputs);
        for (TensorDescriptor input : inputs) {
            if (input.narrowInteger().isPresent()) throw OperationInference.unsupportedNarrow(operation, input);
            if (input.encodedDataType().isPresent()) throw OperationInference.unsupportedEncoded(operation, input);
        }
        return switch (operation) {
            case NeuralOperation.Softmax op -> softmax(inputs, op.axis());
            case NeuralOperation.LogSoftmax op -> softmax(inputs, op.axis());
            case NeuralOperation.LayerNorm op -> norm(inputs, op.normalizedShape(), op.epsilon(), false, false);
            case NeuralOperation.AffineLayerNorm op -> norm(inputs, op.normalizedShape(), op.epsilon(), false, true);
            case NeuralOperation.RmsNorm op -> norm(inputs, op.normalizedShape(), op.epsilon(), true, false);
            case NeuralOperation.AffineRmsNorm op -> norm(inputs, op.normalizedShape(), op.epsilon(), true, true);
            case NeuralOperation.BatchNormInference op -> batch(inputs, op.channelAxis(), null, op.epsilon());
            case NeuralOperation.BatchNormTraining op -> batch(inputs, op.channelAxis(), op.momentum(), op.epsilon());
            case NeuralOperation.MeanSquaredError op -> squaredError(inputs, op.reduction());
            case NeuralOperation.DenseCategoricalCrossEntropyWithLogits op -> categorical(inputs, op.axis(), op.reduction(), null, false);
            case NeuralOperation.IndexCategoricalCrossEntropyWithLogits op -> categorical(inputs, op.axis(), op.reduction(), op.ignoreIndex().orElse(null), true);
            case NeuralOperation.ScaledDotProductAttention op -> attention(inputs, op);
        };
    }

    /** Shared pre-axis guard for factories, preserving dtype-before-axis failure ordering.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
     * var type = NeuralInference.requireFloating(input, "softmax input");
     * // type is FLOAT32; the [2,3] input metadata is unchanged.
     * }</pre>
     * @param descriptor non-null descriptor whose dtype is checked
     * @param role diagnostic name of the operand or parameter
     * @return the unchanged floating dtype
     * @throws IllegalArgumentException if the descriptor is not floating
     */
    public static DataType requireFloating(TensorDescriptor descriptor, String role) {
        DataType type = descriptor.dataType();
        if (!type.isFloating()) throw new IllegalArgumentException(role + " must have a floating data type, but was " + type);
        return type;
    }

    private static void count(List<TensorDescriptor> inputs, int expected) {
        if (inputs.size() != expected) throw new IllegalArgumentException("expected " + expected + " inputs, but got " + inputs.size());
    }

    private static List<TensorDescriptor> softmax(List<TensorDescriptor> inputs, int axis) {
        count(inputs, 1);
        TensorDescriptor input = inputs.getFirst();
        requireFloating(input, "input");
        input.shape().normalizeAxis(axis);
        return List.of(input);
    }

    private static List<TensorDescriptor> norm(List<TensorDescriptor> inputs, Shape normalized, ScalarValue epsilon, boolean rms, boolean affine) {
        count(inputs, affine ? (rms ? 2 : 3) : 1);
        String name = rms ? "rmsNorm" : "layerNorm";
        DataType type = requireFloating(inputs.getFirst(), name + " input");
        if (affine) {
            type = DataTypePromotion.promoteFloating(type, requireFloating(inputs.get(1), name + " scale"));
            if (!rms) type = DataTypePromotion.promoteFloating(type, requireFloating(inputs.get(2), name + " bias"));
        }
        Shape shape = inputs.getFirst().shape();
        if (normalized.rank() == 0) throw new IllegalArgumentException("normalizedShape rank must be positive");
        if (normalized.rank() > shape.rank()) throw new IllegalArgumentException(name + " normalized rank must not exceed input rank: normalizedRank=" + normalized.rank() + ", inputRank=" + shape.rank());
        for (int axis = 0; axis < normalized.rank(); axis++) {
            Dimension actual = shape.dimension(shape.rank() - normalized.rank() + axis);
            Dimension expected = normalized.dimension(axis);
            rejectStaticMismatch(actual, expected, name + " normalized dimension mismatch at normalized axis " + axis + ": input=" + actual + ", normalized=" + expected);
        }
        for (int index = 1; index < inputs.size(); index++) {
            String role = index == 1 ? "scale" : "bias";
            if (!inputs.get(index).shape().equals(normalized)) throw new IllegalArgumentException(name + " " + role + " Shape must equal normalizedShape: " + role + "=" + inputs.get(index).shape() + ", normalizedShape=" + normalized);
        }
        scalarType(epsilon, type, name, "epsilon");
        positive(epsilon, "epsilon");
        return List.of(new TensorDescriptor(type, shape));
    }

    private static List<TensorDescriptor> batch(List<TensorDescriptor> inputs, int axis, ScalarValue momentum, ScalarValue epsilon) {
        count(inputs, 5);
        boolean training = momentum != null;
        String name = training ? "batchNormTraining" : "batchNormInference";
        String[] roles = {"input", "scale", "bias", "runningMean", "runningVariance"};
        DataType type = requireFloating(inputs.getFirst(), name + " input");
        for (int index = 1; index < 5; index++) type = DataTypePromotion.promoteFloating(type, requireFloating(inputs.get(index), name + " " + roles[index]));
        Shape shape = inputs.getFirst().shape();
        if (shape.rank() < 2) throw new IllegalArgumentException(name + " input rank must be at least 2, but was " + shape.rank());
        shape.normalizeAxis(axis);
        for (int index = 1; index < 5; index++) {
            int rank = inputs.get(index).shape().rank();
            if (rank != 1) throw new IllegalArgumentException(name + " " + roles[index] + " rank must be one, but was " + rank);
        }
        Dimension channel = shape.dimension(axis);
        for (int index = 1; index < 5; index++) {
            Dimension dimension = inputs.get(index).shape().dimension(0);
            rejectStaticMismatch(channel, dimension, name + " " + roles[index] + " channel dimension mismatch: input=" + channel + ", " + roles[index] + "=" + dimension);
        }
        if (training) validateReductionDomain(shape, axis, channel);
        if (training) scalarType(momentum, type, name, "momentum");
        scalarType(epsilon, type, name, "epsilon");
        if (training) {
            double number = scalarNumber(momentum, "momentum");
            if (!Double.isFinite(number) || number < 0 || number > 1) throw new IllegalArgumentException("momentum must be finite and in [0, 1]: " + momentum);
        }
        positive(epsilon, "epsilon");
        TensorDescriptor output = new TensorDescriptor(type, shape);
        if (!training) return List.of(output);
        TensorDescriptor statistic = new TensorDescriptor(type, Shape.ofDimensions(channel));
        return List.of(output, statistic, statistic, statistic, statistic);
    }

    private static void validateReductionDomain(Shape shape, int channelAxis, Dimension channel) {
        if (!(channel instanceof StaticDimension fixed) || fixed.size() == 0) return;
        for (int axis = 0; axis < shape.rank(); axis++) {
            if (axis != channelAxis && shape.dimension(axis) instanceof StaticDimension dimension && dimension.size() == 0) rejectDomain(0);
        }
        long count = 1;
        for (int axis = 0; axis < shape.rank(); axis++) {
            if (axis == channelAxis) continue;
            if (!(shape.dimension(axis) instanceof StaticDimension dimension)) return;
            try { count = Math.multiplyExact(count, dimension.size()); }
            catch (ArithmeticException overflow) { return; }
        }
        if (count < BatchNormStatistics.minimumSamples()) rejectDomain(count);
    }

    private static void rejectDomain(long count) {
        throw new IllegalArgumentException("batchNormTraining reduction domain count " + count + " must be at least "
                + BatchNormStatistics.minimumSamples() + " when channel extent is non-zero");
    }

    private static List<TensorDescriptor> squaredError(List<TensorDescriptor> inputs, LossReduction reduction) {
        count(inputs, 2);
        DataType first = requireFloating(inputs.get(0), "meanSquaredError prediction");
        DataType second = requireFloating(inputs.get(1), "meanSquaredError target");
        exactShape(inputs.get(0).shape(), inputs.get(1).shape(), "meanSquaredError", "prediction");
        return List.of(new TensorDescriptor(DataTypePromotion.promoteFloating(first, second), reduction == LossReduction.NONE ? inputs.get(0).shape() : Shape.scalar()));
    }

    private static List<TensorDescriptor> categorical(List<TensorDescriptor> inputs, int axis, LossReduction reduction, ScalarValue ignoreIndex, boolean indexTarget) {
        count(inputs, 2);
        TensorDescriptor logits = inputs.get(0), target = inputs.get(1);
        DataType type = requireFloating(logits, "categoricalCrossEntropyWithLogits logits");
        if (indexTarget) {
            DataType targetType = target.dataType();
            if (targetType != DataType.INT32 && targetType != DataType.INT64) throw new IllegalArgumentException("categoricalCrossEntropyWithLogits target must have data type INT32 or INT64, but was " + targetType);
            if (ignoreIndex != null) {
                DataType ignoreType = ignoreIndex.dataType();
                if (ignoreType != DataType.INT32 && ignoreType != DataType.INT64) throw new IllegalArgumentException("ignoreIndex must have data type INT32 or INT64, but was " + ignoreType);
                if (targetType != ignoreType) throw new IllegalArgumentException("categoricalCrossEntropyWithLogits ignoreIndex data type must equal target data type: target=" + targetType + ", ignoreIndex=" + ignoreType);
            }
        } else requireFloating(target, "categoricalCrossEntropyWithLogits target");
        logits.shape().normalizeAxis(axis);
        Shape sampleShape = removeAxis(logits.shape(), axis);
        if (indexTarget) {
            if (target.shape().rank() != sampleShape.rank()) throw new IllegalArgumentException("categoricalCrossEntropyWithLogits index target rank must equal logits rank minus one: logits=" + logits.shape().rank() + ", target=" + target.shape().rank());
            for (int targetAxis = 0; targetAxis < sampleShape.rank(); targetAxis++) {
                int logitsAxis = targetAxis < axis ? targetAxis : targetAxis + 1;
                Dimension actual = sampleShape.dimension(targetAxis), expected = target.shape().dimension(targetAxis);
                rejectStaticMismatch(actual, expected, "categoricalCrossEntropyWithLogits index target dimension mismatch at target axis " + targetAxis + " (logits axis " + logitsAxis + "): logits=" + actual + ", target=" + expected);
            }
        } else exactShape(logits.shape(), target.shape(), "categoricalCrossEntropyWithLogits", "logits");
        if (ignoreIndex == null) validateClassExtent(logits.shape(), axis);
        if (!indexTarget) type = DataTypePromotion.promoteFloating(type, target.dataType());
        return List.of(new TensorDescriptor(type, reduction == LossReduction.NONE ? (indexTarget ? target.shape() : sampleShape) : Shape.scalar()));
    }

    private static void validateClassExtent(Shape shape, int classAxis) {
        if (!(shape.dimension(classAxis) instanceof StaticDimension fixed) || fixed.size() != 0) return;
        boolean known = true;
        for (int axis = 0; axis < shape.rank(); axis++) {
            if (axis == classAxis) continue;
            if (shape.dimension(axis) instanceof StaticDimension dimension) { if (dimension.size() == 0) return; }
            else known = false;
        }
        if (known) throw new IllegalArgumentException("categoricalCrossEntropyWithLogits class dimension must be positive when sample domain is non-empty: axis=" + classAxis + ", dimension=" + fixed);
    }

    private static void exactShape(Shape first, Shape second, String name, String role) {
        if (first.rank() != second.rank()) throw new IllegalArgumentException(name + " target rank must equal " + role + " rank: " + role + "=" + first.rank() + ", target=" + second.rank());
        for (int axis = 0; axis < first.rank(); axis++) rejectStaticMismatch(first.dimension(axis), second.dimension(axis), name + " target dimension mismatch at axis " + axis + ": " + role + "=" + first.dimension(axis) + ", target=" + second.dimension(axis));
    }

    private static List<TensorDescriptor> attention(List<TensorDescriptor> inputs, NeuralOperation.ScaledDotProductAttention operation) {
        if (inputs.size() != 3 && inputs.size() != 4) throw new IllegalArgumentException("attention requires three inputs and an optional mask");
        DataType type = requireFloating(inputs.get(0), "query");
        type = DataTypePromotion.promoteFloating(type, requireFloating(inputs.get(1), "key"));
        type = DataTypePromotion.promoteFloating(type, requireFloating(inputs.get(2), "value"));
        Shape query = inputs.get(0).shape(), key = inputs.get(1).shape(), value = inputs.get(2).shape();
        String[] roles = {"query", "key", "value"};
        for (int index = 0; index < 3; index++) if (inputs.get(index).shape().rank() < 2) throw new IllegalArgumentException(roles[index] + " rank must be at least 2: " + inputs.get(index).shape().rank());
        Dimension embedding = query.dimension(query.rank() - 1), keyEmbedding = key.dimension(key.rank() - 1);
        Dimension keySequence = key.dimension(key.rank() - 2), valueSequence = value.dimension(value.rank() - 2);
        if (embedding instanceof StaticDimension fixed && fixed.size() == 0) throw new IllegalArgumentException("attention embedding dimension must be positive: " + embedding);
        rejectStaticMismatch(embedding, keyEmbedding, "attention query/key embedding dimensions must match: query=" + embedding + ", key=" + keyEmbedding);
        rejectStaticMismatch(keySequence, valueSequence, "attention key/value sequence dimensions must match: key=" + keySequence + ", value=" + valueSequence);
        int batchRank = Math.max(query.rank(), Math.max(key.rank(), value.rank())) - 2;
        List<Dimension> dimensions = new ArrayList<>(batchRank + 2);
        for (int axis = 0; axis < batchRank; axis++) dimensions.add(batchDimension(aligned(query, batchRank, axis), aligned(key, batchRank, axis), aligned(value, batchRank, axis), axis));
        dimensions.add(query.dimension(query.rank() - 2));
        dimensions.add(keySequence);
        Shape score = Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
        dimensions.set(dimensions.size() - 1, value.dimension(value.rank() - 1));
        Shape output = Shape.ofDimensions(dimensions.toArray(Dimension[]::new));
        if (inputs.size() == 4) validateMask(inputs.get(3), score);
        DataType scalarType = low(type) ? DataType.FLOAT32 : type;
        operation.parameters().scale().ifPresent(scale -> {
            if (scale.dataType() != scalarType) throw new IllegalArgumentException("scale data type must match attention scalar metadata type: scale=" + scale.dataType() + ", expected=" + scalarType);
        });
        TensorDescriptor descriptor = new TensorDescriptor(type, output);
        return operation.includeWeights() ? List.of(descriptor, new TensorDescriptor(type, score)) : List.of(descriptor);
    }

    private static Dimension aligned(Shape shape, int batchRank, int axis) {
        int offset = batchRank - (shape.rank() - 2);
        return axis < offset ? null : shape.dimension(axis - offset);
    }

    private static Dimension batchDimension(Dimension query, Dimension key, Dimension value, int axis) {
        Dimension[] ordered = {query, key, value};
        Dimension selected = null;
        for (Dimension dimension : ordered) {
            if (dimension instanceof StaticDimension fixed && fixed.size() != 1) {
                if (selected != null && !selected.equals(dimension)) throw batchFailure(query, key, value, axis);
                if (selected == null) selected = dimension;
            }
        }
        if (selected != null) return selected;
        for (Dimension dimension : ordered) {
            if (dimension != null && !(dimension instanceof StaticDimension)) {
                selected = selected == null ? dimension : DimensionExpressions.broadcast(selected, dimension);
            }
        }
        if (selected != null) return selected;
        for (Dimension dimension : ordered) if (dimension != null) return dimension;
        throw new AssertionError("attention batch axis has no input dimension");
    }

    private static IllegalArgumentException batchFailure(Dimension query, Dimension key, Dimension value, int axis) {
        return new IllegalArgumentException("cannot broadcast attention batch dimensions at result batch axis " + axis
                + ": query=" + diagnostic(query) + ", key=" + diagnostic(key) + ", value=" + diagnostic(value));
    }

    private static String diagnostic(Dimension dimension) { return dimension == null ? "StaticDimension[size=1]" : dimension.toString(); }

    private static void validateMask(TensorDescriptor mask, Shape score) {
        if (mask.dataType() != DataType.BOOL) throw new IllegalArgumentException("mask must have BOOL data type, but was " + mask.dataType());
        Shape shape = mask.shape();
        if (shape.rank() > score.rank()) throw new IllegalArgumentException("mask rank must not exceed attention score rank: mask=" + shape.rank() + ", score=" + score.rank());
        int offset = score.rank() - shape.rank();
        for (int axis = offset; axis < score.rank(); axis++) {
            Dimension actual = shape.dimension(axis - offset), expected = score.dimension(axis);
            if (actual.equals(expected) || actual instanceof StaticDimension maskFixed && maskFixed.size() == 1 || !(actual instanceof StaticDimension) && expected instanceof StaticDimension scoreFixed && scoreFixed.size() != 1) continue;
            // The symbolic batch extent will be re-inferred and this directional check repeated at specialization.
            if (expected instanceof ExpressionDimension expression
                    && expression.expression() instanceof DimensionExpression.Broadcast) continue;
            throw new IllegalArgumentException("mask cannot broadcast exactly to attention score shape at axis " + axis + ": mask=" + actual + ", score=" + expected);
        }
    }

    /**
     * Removes exactly one already-normalized axis, retaining the order and identities of all other dimensions. For example, removing axis 1 from [2,3,4] produces [2,4].
     * <pre>{@code
     * var input = Shape.of(2, 3, 4);
     * var output = NeuralInference.removeAxis(input, 1);
     * // output is [2,4]; this shape-only helper has no dtype or values.
     * }</pre>
     *
     * @param shape non-null source shape
     * @param removedAxis valid non-negative axis strictly below the source rank
     * @return shape with the selected axis omitted
     */
    public static Shape removeAxis(Shape shape, int removedAxis) {
        Dimension[] dimensions = new Dimension[shape.rank() - 1];
        for (int axis = 0, index = 0; axis < shape.rank(); axis++) if (axis != removedAxis) dimensions[index++] = shape.dimension(axis);
        return Shape.ofDimensions(dimensions);
    }

    private static void rejectStaticMismatch(Dimension actual, Dimension expected, String message) {
        if (!actual.equals(expected) && actual instanceof StaticDimension && expected instanceof StaticDimension) throw new IllegalArgumentException(message);
    }

    private static boolean low(DataType type) { return type == DataType.FLOAT16 || type == DataType.FLOAT8_E4M3 || type == DataType.FLOAT8_E5M2; }

    private static void scalarType(ScalarValue value, DataType type, String name, String role) {
        if (value.dataType() != type && !(low(type) && value.dataType() == DataType.FLOAT32)) throw new IllegalArgumentException(name + " " + role + " data type must match result data type: " + role + "=" + value.dataType() + ", result=" + type);
    }

    private static double scalarNumber(ScalarValue value, String role) {
        if (!value.dataType().isFloating()) throw new IllegalArgumentException(role + " must have a floating data type, but was " + value.dataType());
        return switch (value.dataType()) {
            case FLOAT64 -> value.float64Value();
            case FLOAT32 -> value.float32Value();
            case BFLOAT16 -> BFloat16Bits.toFloat(value.bfloat16Bits());
            default -> Double.NaN;
        };
    }

    private static void positive(ScalarValue value, String role) {
        double number = scalarNumber(value, role);
        if (!Double.isFinite(number) || number <= 0) throw new IllegalArgumentException(role + " must be finite and positive: " + value);
    }
}
