package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypeRules;
import io.github.pho001.synaptik.tensor.shape.*;
import java.util.List;
import java.util.Objects;

/** Pure descriptor semantics for reductions, scans and stable ordering.
 * <p>Use this family-specific helper when the operation family is already known; {@link OperationInference} is the general entry point. Inference works on dtype/shape metadata and never evaluates tensor values. Symbolic dimensions retain deferred constraints where the operation permits them.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="reductionInference"}
 *
 */
public final class ReductionInference {
    private ReductionInference() {}

    /** Shared dtype guard, also used before factories normalize caller axes.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
     * ReductionInference.validateInput(new ReductionOperation.Mean(List.of(1), false), input);
     * // FLOAT32 is admitted; input remains FLOAT32 [2,3].
     * // This guard alone does not validate axes or compute a reduction.
     * }</pre>
     * @param operation non-null reduction descriptor determining the required dtype category
     * @param input non-null descriptor of the tensor being reduced
     * @throws IllegalArgumentException if the dtype category is unsupported or the variance correction is negative
     */
    public static void validateInput(ReductionOperation operation, TensorDescriptor input) {
        if (input.encodedDataType().isPresent()) throw OperationInference.unsupportedEncoded(operation, input);
        if (input.narrowInteger().isPresent()) {
            switch (operation) {
                case ReductionOperation.Sort _, ReductionOperation.Argsort _, ReductionOperation.TopK _,
                     ReductionOperation.ArgMin _, ReductionOperation.ArgMax _ -> {}
                default -> throw OperationInference.unsupportedNarrow(operation, input);
            }
        }
        switch (operation) {
            case ReductionOperation.Reduce v -> validateReduceInput(v.kind(), input.dataType());
            case ReductionOperation.All _, ReductionOperation.Any _ -> {
                if (input.dataType() != DataType.BOOL) {
                    throw new IllegalArgumentException("input must have BOOL data type, but was " + input.dataType());
                }
            }
            case ReductionOperation.Sort _, ReductionOperation.Argsort _,
                    ReductionOperation.TopK _ -> {}
            case ReductionOperation.Mean _, ReductionOperation.LogSumExp _,
                    ReductionOperation.Variance _, ReductionOperation.StandardDeviation _,
                    ReductionOperation.L1Norm _, ReductionOperation.L2Norm _,
                    ReductionOperation.MaskedSum _, ReductionOperation.MaskedMean _ ->
                    DataTypeRules.requireFloating(input.dataType(), "input");
            default -> DataTypeRules.requireNumeric(input.dataType(), "input");
        }
        long correction = switch (operation) {
            case ReductionOperation.Variance v -> v.correction();
            case ReductionOperation.StandardDeviation v -> v.correction();
            default -> 0;
        };
        if (correction < 0) throw new IllegalArgumentException("correction must be non-negative: " + correction);
    }

    static void validateReduceInput(Operation.ReduceKind kind, DataType type) {
        if (!type.isBoolean() || kind != Operation.ReduceKind.MIN && kind != Operation.ReduceKind.MAX)
            DataTypeRules.requireNumeric(type, "input");
    }

    /**
     * Validates ordered input descriptors and infers canonical output slots. Checks reduction axes, variance contributor counts, masks and ordering output slots; index outputs are INT64. This method does not execute numerical values, allocate tensor storage or establish backend support.
     * <pre>{@code
     * var input = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
     * var outputs = ReductionInference.infer(
     *         new ReductionOperation.Mean(List.of(1), true), List.of(input));
     * // One FLOAT32 [2,1] descriptor; no mean values are evaluated.
     * }</pre>
     *
     * @param operation non-null immutable typed operation and its semantic parameters
     * @param inputs non-null descriptors in operation operand order, with no null elements
     * @return immutable descriptors in canonical output-slot order
     * @throws IllegalArgumentException if operand count, dtype category, shape or stored operation parameters are incompatible
     * @throws NullPointerException if the operation, input list or required descriptor metadata is null
     */
    public static List<TensorDescriptor> infer(ReductionOperation operation, List<TensorDescriptor> inputs) {
        Objects.requireNonNull(operation, "operation");
        Objects.requireNonNull(inputs, "inputs");
        for (TensorDescriptor input : inputs) Objects.requireNonNull(input, "input descriptor");
        boolean masked = operation instanceof ReductionOperation.MaskedSum || operation instanceof ReductionOperation.MaskedMean;
        int expected = masked ? 2 : 1;
        if (inputs.size() != expected) throw new IllegalArgumentException("Expected " + expected + " inputs, got " + inputs.size());
        TensorDescriptor input = inputs.getFirst();
        validateInput(operation, input);
        Shape shape = input.shape();
        if (masked && inputs.get(1).dataType() != DataType.BOOL) {
            throw new IllegalArgumentException("mask must have BOOL data type, but was " + inputs.get(1).dataType());
        }
        return switch (operation) {
            case ReductionOperation.Reduce v -> List.of(new TensorDescriptor(input.dataType(),
                    ShapeReduction.reduce(shape, v.axes(), v.keepDimensions())));
            case ReductionOperation.Mean v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.Prod v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.Min v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.Max v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.All v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.Any v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.LogSumExp v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.L1Norm v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.L2Norm v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.Variance v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                validateStaticDomainCount(shape, v.axes(), v.correction());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.StandardDeviation v -> {
                Shape result = ShapeReduction.reduce(shape, v.axes(), v.keepDimensions());
                validateStaticDomainCount(shape, v.axes(), v.correction());
                yield List.of(new TensorDescriptor(input.dataType(), result));
            }
            case ReductionOperation.MaskedSum v -> {
                int axis = canonicalAxis(shape, v.axis());
                if (!shape.isRanked() || !inputs.get(1).shape().isRanked())
                    yield List.of(new TensorDescriptor(input.dataType(), ShapeReduction.reduce(shape, List.of(axis), false)));
                Shape broadcast = ShapeBroadcast.broadcast(shape, inputs.get(1).shape());
                if (!broadcast.equals(shape)) throw new IllegalArgumentException("mask shape " + inputs.get(1).shape()
                        + " must broadcast exactly to input shape " + shape + ", but produced " + broadcast);
                yield List.of(new TensorDescriptor(input.dataType(), ShapeReduction.reduce(shape, List.of(axis), false)));
            }
            case ReductionOperation.MaskedMean v -> {
                int axis = canonicalAxis(shape, v.axis());
                if (!shape.isRanked() || !inputs.get(1).shape().isRanked())
                    yield List.of(new TensorDescriptor(input.dataType(), ShapeReduction.reduce(shape, List.of(axis), false)));
                Shape broadcast = ShapeBroadcast.broadcast(shape, inputs.get(1).shape());
                if (!broadcast.equals(shape)) throw new IllegalArgumentException("mask shape " + inputs.get(1).shape()
                        + " must broadcast exactly to input shape " + shape + ", but produced " + broadcast);
                yield List.of(new TensorDescriptor(input.dataType(), ShapeReduction.reduce(shape, List.of(axis), false)));
            }
            case ReductionOperation.ArgMin v -> {
                int axis = canonicalAxis(shape, v.axis());
                if (!shape.isRanked()) yield List.of(new TensorDescriptor(DataType.INT64, shape));
                if (shape.dimension(axis).staticSize().orElse(-1) == 0) throw new IllegalArgumentException(
                        "arg-extrema reduction axis must be non-empty, but axis " + axis + " has static extent 0");
                yield List.of(new TensorDescriptor(DataType.INT64, ShapeReduction.reduce(shape, List.of(axis), v.keepDimensions())));
            }
            case ReductionOperation.ArgMax v -> {
                int axis = canonicalAxis(shape, v.axis());
                if (!shape.isRanked()) yield List.of(new TensorDescriptor(DataType.INT64, shape));
                if (shape.dimension(axis).staticSize().orElse(-1) == 0) throw new IllegalArgumentException(
                        "arg-extrema reduction axis must be non-empty, but axis " + axis + " has static extent 0");
                yield List.of(new TensorDescriptor(DataType.INT64, ShapeReduction.reduce(shape, List.of(axis), v.keepDimensions())));
            }
            case ReductionOperation.CumSum v -> {
                canonicalAxis(shape, v.axis());
                yield List.of(new TensorDescriptor(input.dataType(), shape));
            }
            case ReductionOperation.CumProd v -> {
                canonicalAxis(shape, v.axis());
                yield List.of(new TensorDescriptor(input.dataType(), shape));
            }
            case ReductionOperation.Sort v -> {
                canonicalAxis(shape, v.axis());
                yield List.of(input, new TensorDescriptor(DataType.INT64, shape));
            }
            case ReductionOperation.Argsort v -> {
                canonicalAxis(shape, v.axis());
                yield List.of(new TensorDescriptor(DataType.INT64, shape));
            }
            case ReductionOperation.TopK v -> {
                int axis = canonicalAxis(shape, v.axis());
                if (v.k() < 0) throw new IllegalArgumentException("k must be non-negative: " + v.k());
                if (!shape.isRanked())
                    yield List.of(input, new TensorDescriptor(DataType.INT64, shape));
                var extent = shape.dimension(axis).staticSize();
                if (extent.isPresent() && v.k() > extent.getAsLong()) throw new IllegalArgumentException(
                        "k must not exceed selected static extent: k=" + v.k() + ", axis=" + axis + ", extent=" + extent.getAsLong());
                Dimension[] dimensions = shape.dimensions().toArray(Dimension[]::new);
                dimensions[axis] = new StaticDimension(v.k());
                Shape result = Shape.ofDimensions(dimensions);
                yield List.of(input.withShape(result), new TensorDescriptor(DataType.INT64, result));
            }
        };
    }

    private static int canonicalAxis(Shape shape, int axis) {
        if (!shape.isRanked()) return axis;
        if (axis < 0) throw new IllegalArgumentException("axis must be non-negative: " + axis);
        return Objects.checkIndex(axis, shape.rank());
    }

    private static void validateStaticDomainCount(Shape shape, List<Integer> axes, long correction) {
        if (!shape.isRanked()) return;
        for (int axis : axes) {
            if (shape.dimension(axis) instanceof StaticDimension d && d.size() == 0) rejectCount(0, correction);
        }
        long count = 1;
        for (int axis : axes) {
            if (!(shape.dimension(axis) instanceof StaticDimension d)) return;
            try { count = Math.multiplyExact(count, d.size()); }
            catch (ArithmeticException overflow) { return; }
        }
        if (count <= correction) rejectCount(count, correction);
    }

    private static void rejectCount(long count, long correction) {
        throw new IllegalArgumentException("reduction domain count " + count + " must be greater than correction " + correction);
    }
}
