package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.DataTypeRules;
import io.github.pho001.synaptik.tensor.ops.GridSampleOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpression;
import io.github.pho001.synaptik.tensor.shape.ExpressionDimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeBroadcast;
import io.github.pho001.synaptik.tensor.shape.ShapeReduction;
import io.github.pho001.synaptik.tensor.shape.ShapeTransforms;

import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.function.BinaryOperator;

/** Pure descriptor rules shared by expression construction and descriptor-only validation.
 * <p>The result describes mathematical output boundaries only. Successful inference is not compilation, evaluation or a guarantee that a selected backend implements the operation.</p>
 * <p>Semantic example (construction does not execute the described values):</p>
 * <pre>{@code
 * var input = new io.github.pho001.synaptik.tensor.TensorDescriptor(
 *         io.github.pho001.synaptik.tensor.dtype.DataType.FLOAT32,
 *         io.github.pho001.synaptik.tensor.shape.Shape.of(2, 3));
 * var outputs = OperationInference.infer(
 *         new Operation.Sum(java.util.List.of(1), true), java.util.List.of(input));
 * // outputs contains one FLOAT32 [2,1] descriptor; no values were evaluated.
 * }</pre>
 */
public final class OperationInference {
    private OperationInference() {
    }

    /**
     * Checks stored result descriptors against inference, allowing only consistent renaming
     * of the fresh anonymous axes introduced by an explicit permutation or the shape of an unranked operand.
     * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="bindAuthoredGraph"}
     * @param operation semantic operation and attributes
     * @param inputs ordered input descriptors
     * @param outputs stored result descriptors
     * @return whether the stored results match the operation semantics
     */
    public static boolean matchesResults(Operation operation, List<TensorDescriptor> inputs,
                                         List<TensorDescriptor> outputs) {
        var expected = infer(operation, inputs);
        if (expected.equals(outputs)) return true;
        if (!(operation instanceof IndexOperation.ShapeOf || operation instanceof IndexOperation.Permute)
                || inputs.getFirst().shape().isRanked() || outputs.size() != 1) return false;
        TensorDescriptor inferred = expected.getFirst(), actual = outputs.getFirst();
        Shape shape = inferred.shape(), authored = actual.shape();
        if (!inferred.hasSameElementType(actual)
                || !shape.isRanked() || !authored.isRanked() || shape.rank() != authored.rank()) return false;
        var seen = new HashSet<DimensionExpression.Unknown>();
        for (int axis = 0; axis < shape.rank(); axis++) {
            if (!(shape.dimension(axis) instanceof ExpressionDimension inferredAxis)
                    || !(inferredAxis.expression() instanceof DimensionExpression.Unknown a)
                    || !(authored.dimension(axis) instanceof ExpressionDimension authoredAxis)
                    || !(authoredAxis.expression() instanceof DimensionExpression.Unknown b)
                    || a.minimum() != b.minimum() || !a.maximum().equals(b.maximum()) || !seen.add(b)) return false;
        }
        return true;
    }

    /**
     * Validates an operation's inputs and infers all canonical output descriptors.
     * No tensors, producers, storage or graph identities are created or retained.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
     * var outputs = OperationInference.infer(
     *         new Operation.Sum(List.of(1), true), List.of(input));
     * // One FLOAT32 [2,1] descriptor; no tensor values are evaluated.
     * }</pre>
     *
     * @param operation non-null immutable operation and its typed parameters
     * @param inputs non-null ordered descriptors with no null elements; not retained or mutated
     * @return non-null immutable output descriptors in canonical output order
     * @throws NullPointerException if the operation, input list or an input descriptor is null
     * @throws IllegalArgumentException if input count, data types or shapes are incompatible
     * @throws IndexOutOfBoundsException if a selected or insertion axis exceeds the input's bounds
     * @throws ArithmeticException if a static reshape element count overflows
     */
    public static List<TensorDescriptor> infer(Operation operation, List<TensorDescriptor> inputs) {
        Objects.requireNonNull(operation, "operation");
        Objects.requireNonNull(inputs, "inputs");
        for (TensorDescriptor input : inputs) {
            Objects.requireNonNull(input, "input descriptor");
            if (input.encodedDataType().isPresent()) {
                switch (operation) {
                    case IndexOperation _, ElementwiseOperation.Where _,
                         Operation.Reshape _, Operation.Expand _, Operation.ExpandDims _,
                         Operation.Squeeze _, Operation.ReshapeFromShape _, Operation.ExpandFromShape _,
                         Operation.PadFromSizes _, Operation.ShapeTransformFrom _,
                         Operation.SliceFromBounds _, Operation.SliceByDescriptor _,
                         StructuredOperation.If _, StructuredOperation.While _, StructuredOperation.Scan _,
                         StructuredOperation.RuntimeIf _, StructuredOperation.RuntimeLoop _,
                         LinearOperation.Diagonal _, SpatialOperation.UnfoldAxis _ -> {}
                    default -> throw unsupportedEncoded(operation, input);
                }
            }
            if (input.narrowInteger().isPresent()) {
                switch (operation) {
                    case ElementwiseOperation _, ReductionOperation _, IndexOperation _, StructuredOperation _,
                         LinearOperation _, SpatialOperation _, NeuralOperation _,
                         Operation.Cast _, Operation.Reshape _, Operation.Expand _, Operation.ExpandDims _,
                         Operation.Squeeze _, Operation.ReshapeFromShape _, Operation.ExpandFromShape _,
                         Operation.PadFromSizes _, Operation.ShapeTransformFrom _, Operation.TopKFromK _,
                         Operation.RuntimeGridSample _,
                         Operation.SliceFromBounds _, Operation.SliceByDescriptor _ -> {}
                    default -> throw unsupportedNarrow(operation, input);
                }
            }
        }

        return switch (operation) {
            case ElementwiseOperation family -> ElementwiseInference.infer(family, inputs);
            case ReductionOperation family -> ReductionInference.infer(family, inputs);
            case IndexOperation family -> IndexInference.infer(family, inputs);
            case LinearOperation family -> LinearInference.infer(family, inputs);
            case SpatialOperation family -> SpatialInference.infer(family, inputs);
            case NeuralOperation family -> NeuralInference.infer(family, inputs);
            case StructuredOperation family -> StructuredInference.infer(family, inputs);
            case Operation.Full(var shape, var value) -> {
                requireInputCount(inputs, 0);
                if (!shape.isRanked()) throw new IllegalArgumentException("Full requires a ranked shape");
                yield List.of(new TensorDescriptor(value.dataType(), shape));
            }
            case Operation.Cast(var targetDataType) -> {
                requireInputCount(inputs, 1);
                yield List.of(new TensorDescriptor(targetDataType, inputs.getFirst().shape()));
            }
            case Operation.Neg() -> {
                requireInputCount(inputs, 1);
                TensorDescriptor input = inputs.getFirst();
                DataTypeRules.requireNumeric(input.dataType(), "input");
                yield List.of(new TensorDescriptor(input.dataType(), input.shape()));
            }
            case Operation.Reciprocal(), Operation.Exp(), Operation.Log(), Operation.Sqrt() -> {
                requireInputCount(inputs, 1);
                TensorDescriptor input = inputs.getFirst();
                DataTypeRules.requireFloating(input.dataType(), "input");
                yield List.of(new TensorDescriptor(input.dataType(), input.shape()));
            }
            case Operation.Sum(var axes, var keepDimensions) -> {
                requireInputCount(inputs, 1);
                TensorDescriptor input = inputs.getFirst();
                DataTypeRules.requireNumeric(input.dataType(), "input");
                yield List.of(new TensorDescriptor(input.dataType(),
                        ShapeReduction.reduce(input.shape(), axes, keepDimensions)));
            }
            case Operation.SumWithAxes(var outputShape, var keep, var noop) -> {
                requireInputCount(inputs, 2);
                var input = inputs.getFirst();
                DataTypeRules.requireNumeric(input.dataType(), "input");
                validateRuntimeReductionShape(input.shape(), inputs.get(1), outputShape, keep, noop);
                yield List.of(new TensorDescriptor(input.dataType(), outputShape));
            }
            case Operation.ReduceWithAxes(var outputShape, var kind, var keep, var noop) -> {
                requireInputCount(inputs, 2);
                var input = inputs.getFirst();
                ReductionInference.validateReduceInput(kind, input.dataType());
                validateRuntimeReductionShape(input.shape(), inputs.get(1), outputShape, keep, noop);
                yield List.of(new TensorDescriptor(input.dataType(), outputShape));
            }
            case Operation.CumulativeWithAxis _ -> {
                requireInputCount(inputs, 2);
                var input = inputs.getFirst();
                DataTypeRules.requireNumeric(input.dataType(), "input");
                var axis = inputs.get(1);
                requireInt64Vector(axis, "Cumulative axis");
                if (axis.shape().isRanked() && axis.shape().dimension(0).staticSize().orElse(1) != 1)
                    throw new IllegalArgumentException("Cumulative axis must be an INT64 vector of length one");
                if (input.shape().equals(Shape.scalar()))
                    throw new IllegalArgumentException("Cumulative input must have at least one dimension");
                yield List.of(input);
            }
            case Operation.RuntimeGridSample sample -> {
                requireInputCount(inputs, 2);
                var data = inputs.getFirst();
                var grid = inputs.getLast();
                if (!grid.dataType().isFloating())
                    throw new IllegalArgumentException("GridSample requires a floating grid");
                yield List.of(data.withShape(GridSampleOps.outputShape(data.shape(), grid.shape(), sample.padding())));
            }
            case Operation.RuntimeGridSampleVjp vjp -> {
                requireInputCount(inputs, 3);
                var data = inputs.getFirst();
                var grid = inputs.get(1);
                var cotangent = inputs.getLast();
                if (!data.dataType().isFloating() || !grid.dataType().isFloating() || !data.hasSameElementType(cotangent))
                    throw new IllegalArgumentException("GridSample pullback requires floating primals and a matching cotangent dtype");
                var expected = GridSampleOps.outputShape(data.shape(), grid.shape(), vjp.sampling().padding());
                if (expected.isRanked() && cotangent.shape().isRanked()) {
                    if (expected.rank() != cotangent.shape().rank())
                        throw new IllegalArgumentException("GridSample cotangent has the wrong rank");
                    for (int axis = 0; axis < expected.rank(); axis++) {
                        var known = expected.dimension(axis).staticSize();
                        if (known.isPresent() && cotangent.shape().dimension(axis).staticSize().orElse(known.getAsLong()) != known.getAsLong())
                            throw new IllegalArgumentException("GridSample cotangent extent differs at axis " + axis);
                    }
                }
                yield List.of(data, grid);
            }
            case Operation.ReshapeFromShape(var outputShape, _) -> {
                requireInputCount(inputs, 2);
                yield valueShaped(inputs.getFirst(), outputShape, shapeVectorLength(inputs.get(1)));
            }
            case Operation.ExpandFromShape(var outputShape) -> {
                requireInputCount(inputs, 2);
                int inputRank = rankOrUnknown(inputs.getFirst().shape()), requestRank = shapeVectorLength(inputs.get(1));
                int outputRank = rankOrUnknown(outputShape);
                if (!compatibleDrop(outputRank, inputRank) || !compatibleDrop(outputRank, requestRank))
                    throw new IllegalArgumentException("Expand output rank is smaller than an operand rank");
                int rank = inputRank < 0 || requestRank < 0 ? -1 : Math.max(inputRank, requestRank);
                yield valueShaped(inputs.getFirst(), outputShape, rank);
            }
            case Operation.FullFromShape(var outputShape, var value) -> {
                requireInputCount(inputs, 1);
                yield valueShaped(value.dataType(), outputShape, shapeVectorLength(inputs.getFirst()));
            }
            case Operation.IotaFromSize(var outputShape) -> {
                requireInputCount(inputs, 1);
                if (shapeVectorRank(inputs.getFirst()) != 1)
                    throw new IllegalArgumentException("Iota size must be INT64[1]");
                if (!outputShape.isRanked()) throw new IllegalArgumentException("Iota output must have rank one");
                yield valueShaped(DataType.INT64, outputShape, 1);
            }
            case Operation.PadFromSizes(var outputShape, var mode, var hasAxes) -> {
                boolean constant = mode == IndexOperation.PadMode.CONSTANT;
                int params = constant ? 2 : 1;
                requireInputCount(inputs, params + (hasAxes ? 2 : 1));
                var input = inputs.getFirst();
                if (constant && !inputs.get(1).equals(input.withShape(Shape.scalar())))
                    throw new IllegalArgumentException("Pad fill must be scalar and match the data dtype");
                int rank = input.shape().rank();
                var pads = inputs.get(params);
                if (pads.dataType() != DataType.INT64 || pads.hasLogicalFormat() || pads.shape().rank() != 1)
                    throw new IllegalArgumentException("Pad widths must be an INT64 vector");
                int axes = rank;
                if (hasAxes) {
                    var descriptor = inputs.getLast();
                    if (descriptor.dataType() != DataType.INT64 || descriptor.hasLogicalFormat() || descriptor.shape().rank() != 1)
                        throw new IllegalArgumentException("Pad axes must be an INT64 vector");
                    axes = Math.toIntExact(descriptor.shape().dimension(0).staticSize().orElse(-1));
                }
                long widths = pads.shape().dimension(0).staticSize().orElse(-1);
                if (axes > rank || widths > 2L * rank || widths >= 0 && ((widths & 1) != 0 || axes >= 0 && widths != 2L * axes))
                    throw new IllegalArgumentException("Pad requires twice as many widths as axes");
                if (!outputShape.isRanked()) throw new IllegalArgumentException("Pad output must be ranked");
                yield valueShaped(input, outputShape, rank);
            }
            case Operation.ShapeTransformFrom(var outputShape, var kind) -> {
                requireInputCount(inputs, kind == Operation.ShapeTransform.SQUEEZE_ALL ? 1 : 2);
                var input = inputs.getFirst();
                int rank = rankOrUnknown(input.shape()), resultRank = rankOrUnknown(outputShape);
                if (resultRank > 32) throw new IllegalArgumentException("Invalid result rank: " + resultRank);
                int length = kind == Operation.ShapeTransform.SQUEEZE_ALL ? -1 : shapeVectorLength(inputs.getLast());
                boolean compatible = switch (kind) {
                    case TILE -> compatibleRank(rank, resultRank) && compatibleRank(rank, length)
                            && compatibleRank(resultRank, length);
                    case SQUEEZE, SQUEEZE_ALL -> rank < 0 || resultRank < 0
                            ? compatibleDrop(rank, length) : resultRank <= rank && compatibleRank(rank - resultRank, length);
                    case UNSQUEEZE -> rank < 0 || resultRank < 0
                            ? compatibleDrop(resultRank, length) : rank <= resultRank && compatibleRank(resultRank - rank, length);
                };
                if (!compatible) throw new IllegalArgumentException("Incompatible " + kind + " ranks or vector length");
                yield List.of(input.withShape(outputShape));
            }
            case Operation.TopKFromK(var output, var axis, var largest, var sorted) -> {
                requireInputCount(inputs, 2);
                if (shapeVectorRank(inputs.get(1)) != 1)
                    throw new IllegalArgumentException("TopK K must be INT64[1]");
                var input = inputs.getFirst();
                // Reuse fixed TopK's axis, dtype and result-rank validation without constraining K.
                ReductionInference.infer(new ReductionOperation.TopK(axis, 0, largest, sorted), List.of(input));
                if (output.rank() != input.shape().rank())
                    throw new IllegalArgumentException("TopK must preserve rank");
                for (int i = 0; i < output.rank(); i++)
                    if (i != axis && !output.dimension(i).equals(input.shape().dimension(i)))
                        throw new IllegalArgumentException("TopK must preserve all non-selection extents");
                yield List.of(input.withShape(output), new TensorDescriptor(DataType.INT64, output));
            }
            case Operation.SliceFromBounds(var outputShape, var hasAxes, var hasSteps) -> {
                requireInputCount(inputs, 3 + (hasAxes ? 1 : 0) + (hasSteps ? 1 : 0));
                var input = inputs.getFirst();
                int rank = rankOrUnknown(input.shape()), length = shapeVectorLength(inputs.get(1));
                if (rank < 0) rank = rankOrUnknown(outputShape);
                if (!compatibleDrop(rank, length)) throw new IllegalArgumentException("Slice bounds exceed the input rank");
                for (int i = 2; i < inputs.size(); i++) {
                    int other = shapeVectorLength(inputs.get(i));
                    if (!compatibleDrop(rank, other) || !compatibleRank(length, other))
                        throw new IllegalArgumentException("Slice bounds, axes and steps must have the same length within the input rank");
                    if (length < 0) length = other;
                }
                yield valueShaped(input, outputShape, rank);
            }
            case Operation.SliceByDescriptor slice -> {
                boolean hasBounds = slice.hasBoundOperands();
                requireInputCount(inputs, hasBounds ? 3 : 1);
                var input = inputs.getFirst();
                var shape = input.shape();
                var output = slice.outputShape();
                if (hasBounds && (shapeVectorRank(inputs.get(1)) != slice.axes().size()
                        || shapeVectorRank(inputs.get(2)) != slice.axes().size()))
                    throw new IllegalArgumentException("Descriptor slice bounds must match the selected axis count");
                if (output.rank() != shape.rank())
                    throw new IllegalArgumentException("Descriptor slice must preserve rank");
                boolean[] selected = new boolean[shape.rank()];
                for (var axis : slice.axes()) selected[axis.axis()] = true;
                for (int axis = 0; axis < shape.rank(); axis++) {
                    if (!selected[axis] && !shape.dimension(axis).equals(output.dimension(axis)))
                        throw new IllegalArgumentException("Descriptor slice must preserve unselected axis " + axis);
                }
                yield List.of(input.withShape(output));
            }
            case Operation.Reshape(var target) -> {
                requireInputCount(inputs, 1);
                TensorDescriptor input = inputs.getFirst();
                yield List.of(input.withShape(ShapeTransforms.reshape(input.shape(), target)));
            }
            case Operation.Expand(var target) -> {
                requireInputCount(inputs, 1);
                TensorDescriptor input = inputs.getFirst();
                yield List.of(input.withShape(ShapeTransforms.expand(input.shape(), target)));
            }
            case Operation.SumToShape(var target) -> {
                requireInputCount(inputs, 1);
                TensorDescriptor input = inputs.getFirst();
                DataTypeRules.requireNumeric(input.dataType(), "input");
                yield List.of(new TensorDescriptor(input.dataType(), ShapeTransforms.sumToShape(input.shape(), target)));
            }
            case Operation.ExpandDims(var axis) -> {
                requireInputCount(inputs, 1);
                TensorDescriptor input = inputs.getFirst();
                yield List.of(input.withShape(ShapeTransforms.expandDims(input.shape(), axis)));
            }
            case Operation.Squeeze(var axis) -> {
                requireInputCount(inputs, 1);
                TensorDescriptor input = inputs.getFirst();
                yield List.of(input.withShape(ShapeTransforms.squeeze(input.shape(), axis)));
            }
            case Operation.Add(), Operation.Sub(), Operation.Mul() ->
                    inferBinary(inputs, DataTypePromotion::promoteNumeric);
            case Operation.Div() -> inferBinary(inputs, DataTypePromotion::promoteFloating);
        };
    }

    static IllegalArgumentException unsupportedNarrow(Operation operation, TensorDescriptor input) {
        return new IllegalArgumentException(operation + " does not support narrow integer " + input.narrowInteger().orElseThrow()
                + "; cast to an ordinary numeric type first");
    }

    static IllegalArgumentException unsupportedEncoded(Operation operation, TensorDescriptor input) {
        return new IllegalArgumentException(operation + " does not support encoded format " + input.encodedDataType().orElseThrow()
                + "; decode to an ordinary numeric type first");
    }

    private static int shapeVectorRank(TensorDescriptor vector) {
        int length = shapeVectorLength(vector);
        if (length < 0) throw new IllegalArgumentException("Expected an INT64 shape vector with fixed length up to 32");
        return length;
    }

    private static void requireInt64Vector(TensorDescriptor vector, String role) {
        if (vector.dataType() != DataType.INT64 || vector.hasLogicalFormat() || vector.shape().isRanked() && vector.shape().rank() != 1)
            throw new IllegalArgumentException(role + " must be a rank-one INT64 tensor");
    }

    private static int shapeVectorLength(TensorDescriptor vector) {
        requireInt64Vector(vector, "Shape operand");
        long length = vector.shape().isRanked() ? vector.shape().dimension(0).staticSize().orElse(-1) : -1;
        if (length > 32) throw new IllegalArgumentException("Shape vector length must not exceed 32");
        return (int) length;
    }

    private static int rankOrUnknown(Shape shape) {
        return shape.isRanked() ? shape.rank() : -1;
    }

    private static boolean compatibleRank(int left, int right) {
        return left < 0 || right < 0 || left == right;
    }

    private static boolean compatibleDrop(int rank, int count) {
        return rank < 0 || count < 0 || count <= rank;
    }

    private static void validateRuntimeReductionShape(Shape input, TensorDescriptor axes, Shape output,
                                                      boolean keepDimensions, boolean noopWithEmptyAxes) {
        requireInt64Vector(axes, "Reduction axes");
        int rank = rankOrUnknown(input), declaredRank = rankOrUnknown(output);
        long count = axes.shape().isRanked() ? axes.shape().dimension(0).staticSize().orElse(-1) : -1;
        if (rank >= 0 && count > rank)
            throw new IllegalArgumentException("Reduction axis count exceeds input rank");
        long resultRank = keepDimensions ? rank : count == 0 && !noopWithEmptyAxes ? 0
                : rank < 0 || count < 0 ? -1 : rank - count;
        if (!compatibleDrop(rank, declaredRank) || declaredRank >= 0 && resultRank >= 0 && declaredRank != resultRank)
            throw new IllegalArgumentException("Wrong output rank for reduction with runtime axes");
    }

    private static List<TensorDescriptor> valueShaped(DataType type, Shape shape, int rank) {
        if (!compatibleRank(rankOrUnknown(shape), rank))
            throw new IllegalArgumentException("Output rank differs from the shape vector");
        return List.of(new TensorDescriptor(type, shape));
    }

    private static List<TensorDescriptor> valueShaped(TensorDescriptor input, Shape shape, int rank) {
        if (!compatibleRank(rankOrUnknown(shape), rank))
            throw new IllegalArgumentException("Output rank differs from the shape vector");
        return List.of(input.withShape(shape));
    }

    private static List<TensorDescriptor> inferBinary(
            List<TensorDescriptor> inputs, BinaryOperator<DataType> promotion) {
        requireInputCount(inputs, 2);
        TensorDescriptor left = inputs.get(0);
        TensorDescriptor right = inputs.get(1);
        DataType dataType = promotion.apply(left.dataType(), right.dataType());
        Shape shape = ShapeBroadcast.broadcast(left.shape(), right.shape());
        return List.of(new TensorDescriptor(dataType, shape));
    }

    private static void requireInputCount(List<TensorDescriptor> inputs, int expected) {
        if (inputs.size() != expected) {
            throw new IllegalArgumentException(
                    "Expected " + expected + " inputs, got " + inputs.size());
        }
    }
}
