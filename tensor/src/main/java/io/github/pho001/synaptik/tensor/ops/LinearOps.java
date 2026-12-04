package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.precision.AutocastRules;
import io.github.pho001.synaptik.tensor.precision.Autocast;

import java.util.List;
import java.util.Objects;

/**
 * Constructs logical matrix products and primitive-composed linear projections.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMatmul"}
 */
public final class LinearOps {
    private LinearOps() {
    }

    /**
     * Contracts the left final axis with the right penultimate axis, using vector special cases and broadcast batch axes. Scalar operands are invalid. Output uses numeric promotion subject to active autocast. Floating operands support differentiation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opMatmul"}
     * @param left ordered left operand
     * @param right ordered right operand
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor matmul(Tensor left, Tensor right) {
        Objects.requireNonNull(left, "left");
        Objects.requireNonNull(right, "right");
        return AutocastRules.produce(new LinearOperation.Matmul(), List.of(left, right)).output(0);
    }

    /**
     * Computes determinants over the last two axes.
     * @param input floating tensor with square trailing matrices
     * @return determinant per batch item, with the input dtype
     */
    public static Tensor determinant(Tensor input) {
        return new TensorProducer(new LinearOperation.Determinant(), List.of(input)).output(0);
    }

    /**
     * Masks the elements below or above the specified diagonal in each trailing matrix.
     * @param input tensor of rank at least two
     * @param diagonal INT64 scalar offset, positive above the main diagonal
     * @param upper whether to keep the upper triangle instead of the lower triangle
     * @return tensor of the same shape and type with the excluded elements set to zero
     */
    public static Tensor trilu(Tensor input, Tensor diagonal, boolean upper) {
        var shape = input.descriptor().shape();
        if (shape.rank() < 2 || diagonal.descriptor().dataType() != DataType.INT64 || diagonal.descriptor().shape().rank() != 0)
            throw new IllegalArgumentException("Trilu requires rank at least two and an INT64 scalar offset");
        var rows = Tensor.iota(Shape.ofDimensions(shape.dimension(-2)), 0, DataType.INT64).expandDims(1);
        var columns = Tensor.iota(Shape.ofDimensions(shape.dimension(-1)), 0, DataType.INT64).expandDims(0);
        var offsets = columns.sub(rows);
        var keep = upper ? offsets.greaterOrEqual(diagonal) : offsets.lessOrEqual(diagonal);
        return Tensor.where(keep, input, Tensor.scalar(ScalarValue.zero(input.descriptor().dataType())));
    }

    /** Draws ones on the given diagonal of a rank-two shape, using the input's element format. */
    public static Tensor eyeLike(Tensor input, long diagonal) {
        return eyeLike(input, diagonal, input.descriptor());
    }

    /** Draws ones on a diagonal of the input's shape; only the element format of {@code outputType} is used. */
    public static Tensor eyeLike(Tensor input, long diagonal, TensorDescriptor outputType) {
        var shape = input.descriptor().shape();
        if (!shape.isRanked() || shape.rank() != 2) throw new IllegalArgumentException("Eye requires a rank-two shape");
        var row = coordinates(input, 0).expandDims(1);
        var column = coordinates(input, 1).expandDims(0);
        // Both coordinates are nonnegative, so the difference is safe at any diagonal.
        var mask = column.sub(row).equalTo(Tensor.scalar(ScalarValue.int64(diagonal)));
        var encoded = outputType.encodedDataType().orElse(null);
        if (encoded != null) {
            if (!encoded.unsigned()) throw new IllegalArgumentException("Eye supports ordinary or integer logical formats");
            return EncodedOps.cast(mask, encoded, null, true, IndexOperation.CastRounding.UP);
        }
        var narrow = outputType.narrowInteger().orElse(null);
        if (narrow != null) return new TensorProducer(new IndexOperation.NarrowIntegerCast(narrow), List.of(mask)).output(0);
        return mask.cast(outputType.dataType());
    }

    private static Tensor coordinates(Tensor input, int axis) {
        var dimension = input.descriptor().shape().dimension(axis);
        var shape = Shape.ofDimensions(dimension);
        if (dimension.staticSize().isPresent()) return Tensor.iota(shape, 0, DataType.INT64);
        return new TensorProducer(new IndexOperation.DescriptorRange(shape, 1),
                List.of(Tensor.scalar(ScalarValue.int64(0)), RuntimeShapeOps.extent(input, axis))).output(0);
    }

    /**
     * Projects rank-at-least-one input using rank-two weight [outFeatures,inFeatures]; the final input dimension becomes outFeatures. Input and weight must both be floating or both signed integral; widths promote subject to active autocast. Floating operands support differentiation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLinear"}
     * @param input numeric source of rank at least one, with final extent inFeatures
     * @param weight rank-two [outFeatures,inFeatures] matrix in the same numeric category as input
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor linear(Tensor input, Tensor weight) {
        validateLinear(input, weight);
        return matmul(input, weight.transpose());
    }

    /**
     * Projects rank-at-least-one input using rank-two weight [outFeatures,inFeatures], then adds bias of exactly rank one and shape [outFeatures]. All operands must be in the same floating or signed-integral category; widths promote subject to active autocast. Floating operands support differentiation.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opLinear"}
     * @param input numeric source of rank at least one, with final extent inFeatures
     * @param weight rank-two [outFeatures,inFeatures] matrix in the same numeric category as input
     * @param bias numeric offset of exactly rank one and shape [outFeatures], in the same numeric category as input and weight; other broadcast-compatible shapes are rejected
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor linear(Tensor input, Tensor weight, Tensor bias) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        Objects.requireNonNull(bias, "bias");
        validateLinear(input, weight);
        var productType = DataTypePromotion.promoteNumeric(
                input.descriptor().dataType(), weight.descriptor().dataType());
        DataTypePromotion.promoteNumeric(productType, bias.descriptor().dataType());
        Shape biasShape = bias.descriptor().shape();
        if (biasShape.rank() != 1) {
            throw new IllegalArgumentException("bias rank must be exactly 1: " + biasShape.rank());
        }
        if (!biasShape.dimension(0).equals(weight.descriptor().shape().dimension(0))) {
            throw new IllegalArgumentException("linear bias dimension must match weight out-features dimension: bias="
                    + biasShape.dimension(0) + ", weight=" + weight.descriptor().shape().dimension(0));
        }
        if (!Autocast.isEnabled()) return matmul(input, weight.transpose()).add(bias);
        var operands = AutocastRules.lowPrecision(List.of(input, weight, bias));
        return new TensorProducer(new LinearOperation.Matmul(),
                List.of(operands.get(0), operands.get(1).transpose())).output(0).add(operands.get(2));
    }

    private static void validateLinear(Tensor input, Tensor weight) {
        Objects.requireNonNull(input, "input");
        Objects.requireNonNull(weight, "weight");
        DataTypePromotion.promoteNumeric(input.descriptor().dataType(), weight.descriptor().dataType());
        if (input.descriptor().shape().rank() < 1) {
            throw new IllegalArgumentException("input rank must be at least 1: " + input.descriptor().shape().rank());
        }
        Shape w = weight.descriptor().shape();
        if (w.rank() != 2) {
            throw new IllegalArgumentException("weight rank must be exactly 2: " + w.rank());
        }
        // Reuse the primitive's pure contraction rules before constructing the transpose.
        io.github.pho001.synaptik.tensor.operation.LinearInference.infer(new LinearOperation.Matmul(),
                List.of(input.descriptor(), new TensorDescriptor(weight.descriptor().dataType(),
                        Shape.ofDimensions(w.dimension(1), w.dimension(0)))));
    }
}
