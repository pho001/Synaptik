package io.github.pho001.synaptik.tensor.operation;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;

/** Pure contraction and vector/matrix/batch algebra shared by producers and descriptor clients.
 * <p>Use this family-specific helper when the operation family is already known; {@link OperationInference} is the general entry point. Inference works on dtype/shape metadata and never evaluates tensor values. Symbolic dimensions retain deferred constraints where the operation permits them.</p>
 *
 * {@snippet class="io.github.pho001.synaptik.examples.docs.GraphExamples" region="contractInference"}
 *
 */
public final class LinearInference {
    private LinearInference() {
    }

    /**
     * Validates ordered input descriptors and infers canonical output slots. Checks contraction pairs and matrix/vector rank rules, preserving the uncontracted axis order. This method does not execute numerical values, allocate tensor storage or establish backend support.
     * <pre>{@code
     * var left = new TensorDescriptor(DataType.FLOAT32, Shape.of(2, 3));
     * var right = new TensorDescriptor(DataType.FLOAT32, Shape.of(3, 4));
     * var outputs = LinearInference.infer(new LinearOperation.Matmul(), List.of(left, right));
     * // One FLOAT32 [2,4] descriptor; no matrix product is evaluated.
     * }</pre>
     *
     * @param operation non-null immutable typed operation and its semantic parameters
     * @param inputs non-null descriptors in operation operand order, with no null elements
     * @return immutable descriptors in canonical output-slot order
     * @throws IllegalArgumentException if operand count, dtype category, shape or stored operation parameters are incompatible
     */
    public static List<TensorDescriptor> infer(LinearOperation operation, List<TensorDescriptor> inputs) {
        int arity = operation instanceof LinearOperation.Matmul || operation instanceof LinearOperation.Contract ? 2 : 1;
        if (inputs.size() != arity) {
            throw new IllegalArgumentException("Expected " + arity + " inputs, got " + inputs.size());
        }
        if (!(operation instanceof LinearOperation.Diagonal))
            for (TensorDescriptor input : inputs) {
                if (input.narrowInteger().isPresent()) throw OperationInference.unsupportedNarrow(operation, input);
                if (input.encodedDataType().isPresent()) throw OperationInference.unsupportedEncoded(operation, input);
            }
        return switch (operation) {
            case LinearOperation.Fourier fft -> List.of(fourier(fft, inputs.getFirst()));
            case LinearOperation.Matmul _ -> List.of(matmul(inputs.get(0), inputs.get(1)));
            case LinearOperation.Contract contract -> List.of(contract(contract, inputs.get(0), inputs.get(1)));
            case LinearOperation.Determinant _ -> List.of(determinant(inputs.getFirst()));
            case LinearOperation.Diagonal diagonal -> List.of(diagonal(diagonal, inputs.getFirst()));
        };
    }

    private static TensorDescriptor fourier(LinearOperation.Fourier fft, TensorDescriptor input) {
        long bins = fft.length() / 2 + 1;
        boolean rfft = fft.onesided() && !fft.inverse(), irfft = fft.onesided() && fft.inverse();
        var shape = input.shape();
        if (input.dataType() != DataType.FLOAT64 || !shape.isRanked() || shape.rank() < 2)
            throw new IllegalArgumentException("FFT requires a packed FLOAT64 tensor");
        long width = shape.dimension(-1).staticSize().orElse(-1);
        if (shape.dimension(-2).staticSize().orElse(-1) != (irfft ? bins : fft.length())
                || width != 1 && width != 2 || rfft && width != 1 || irfft && width != 2)
            throw new IllegalArgumentException("Unexpected packed shape for " + fft + ": " + shape);
        var dimensions = shape.dimensions().toArray(Dimension[]::new);
        dimensions[dimensions.length - 2] = new StaticDimension(rfft ? bins : fft.length());
        dimensions[dimensions.length - 1] = new StaticDimension(irfft ? 1 : 2);
        return input.withShape(Shape.ofDimensions(dimensions));
    }

    private static TensorDescriptor determinant(TensorDescriptor input) {
        var shape = input.shape();
        if (!input.dataType().isFloating() || shape.rank() < 2)
            throw new IllegalArgumentException("Determinant requires a floating tensor of rank at least two");
        requireEqual(shape.dimension(-2), shape.dimension(-1), "Determinant requires square matrices");
        return new TensorDescriptor(input.dataType(), Shape.ofDimensions(
                shape.dimensions().subList(0, shape.rank() - 2).toArray(Dimension[]::new)));
    }

    private static TensorDescriptor diagonal(LinearOperation.Diagonal operation, TensorDescriptor input) {
        var shape = input.shape();
        int first = shape.normalizeAxis(operation.firstAxis()), second = shape.normalizeAxis(operation.secondAxis());
        if (first == second) throw new IllegalArgumentException("Diagonal axes must be distinct");
        requireEqual(shape.dimension(first), shape.dimension(second), "Diagonal axes must have equal extents");
        var extents = new Dimension[shape.rank() - 1];
        for (int from = 0, to = 0; from < shape.rank(); from++) {
            if (from != second) extents[to++] = shape.dimension(from);
        }
        return input.withShape(Shape.ofDimensions(extents));
    }

    private static void requireEqual(Dimension a, Dimension b, String context) {
        if (a instanceof StaticDimension left && b instanceof StaticDimension right && left.size() != right.size())
            throw new IllegalArgumentException(context + ": " + left + " versus " + right);
    }

    private static TensorDescriptor contract(LinearOperation.Contract operation,
                                             TensorDescriptor left, TensorDescriptor right) {
        DataType type = DataTypePromotion.promoteNumeric(left.dataType(), right.dataType());
        Shape l = left.shape();
        Shape r = right.shape();
        boolean[] leftContracted = new boolean[l.rank()];
        boolean[] rightContracted = new boolean[r.rank()];
        for (int pair = 0; pair < operation.leftAxes().size(); pair++) {
            int leftAxis = contractAxis(l, operation.leftAxes().get(pair), leftContracted, "left");
            int rightAxis = contractAxis(r, operation.rightAxes().get(pair), rightContracted, "right");
            Dimension leftSize = l.dimension(leftAxis);
            Dimension rightSize = r.dimension(rightAxis);
            if (leftSize instanceof StaticDimension ls && rightSize instanceof StaticDimension rs
                    && ls.size() != rs.size()) {
                throw new IllegalArgumentException("contract paired dimensions must match at pair "
                        + pair + ": left=" + leftSize + ", right=" + rightSize);
            }
        }
        Dimension[] dimensions = new Dimension[l.rank() + r.rank() - 2 * operation.leftAxes().size()];
        int resultAxis = 0;
        for (int axis = 0; axis < l.rank(); axis++) {
            if (!leftContracted[axis]) dimensions[resultAxis++] = l.dimension(axis);
        }
        for (int axis = 0; axis < r.rank(); axis++) {
            if (!rightContracted[axis]) dimensions[resultAxis++] = r.dimension(axis);
        }
        return new TensorDescriptor(type, Shape.ofDimensions(dimensions));
    }

    private static int contractAxis(Shape shape, int rawAxis, boolean[] contracted, String side) {
        int axis = shape.normalizeAxis(rawAxis);
        if (contracted[axis]) {
            throw new IllegalArgumentException("duplicate contract " + side + " axis: " + rawAxis);
        }
        contracted[axis] = true;
        return axis;
    }

    private static TensorDescriptor matmul(TensorDescriptor left, TensorDescriptor right) {
        DataType type = DataTypePromotion.promoteNumeric(left.dataType(), right.dataType());
        Shape l = left.shape();
        Shape r = right.shape();
        if (l.isRanked() && l.rank() == 0) throw new IllegalArgumentException("left rank must be at least 1: 0");
        if (r.isRanked() && r.rank() == 0) throw new IllegalArgumentException("right rank must be at least 1: 0");
        if (!l.isRanked() || !r.isRanked()) return new TensorDescriptor(type, Shape.unranked());
        Dimension leftInner = l.dimension(-1);
        Dimension rightInner = r.dimension(r.rank() == 1 ? 0 : r.rank() - 2);
        if (leftInner instanceof StaticDimension ls && rightInner instanceof StaticDimension rs
                && ls.size() != rs.size()) {
            throw new IllegalArgumentException("matmul inner dimensions must match: left="
                    + leftInner + ", right=" + rightInner);
        }
        int leftBatchRank = Math.max(0, l.rank() - 2);
        int rightBatchRank = Math.max(0, r.rank() - 2);
        int batchRank = Math.max(leftBatchRank, rightBatchRank);
        Dimension[] dimensions = new Dimension[batchRank + (l.rank() == 1 ? 0 : 1) + (r.rank() == 1 ? 0 : 1)];
        int leftOffset = batchRank - leftBatchRank;
        int rightOffset = batchRank - rightBatchRank;
        for (int axis = 0; axis < batchRank; axis++) {
            if (axis < leftOffset) {
                dimensions[axis] = r.dimension(axis - rightOffset);
            } else if (axis < rightOffset) {
                dimensions[axis] = l.dimension(axis - leftOffset);
            } else {
                dimensions[axis] = batchDimension(l.dimension(axis - leftOffset),
                        r.dimension(axis - rightOffset), axis);
            }
        }
        if (l.rank() != 1) {
            dimensions[batchRank] = l.dimension(-2);
        }
        if (r.rank() != 1) {
            dimensions[dimensions.length - 1] = r.dimension(-1);
        }
        return new TensorDescriptor(type, Shape.ofDimensions(dimensions));
    }

    private static Dimension batchDimension(Dimension left, Dimension right, int axis) {
        if (left.equals(right)) {
            return left;
        }
        if (left instanceof StaticDimension ls && ls.size() == 1) {
            return right;
        }
        if (right instanceof StaticDimension rs && rs.size() == 1) {
            return left;
        }
        if (left instanceof StaticDimension && right instanceof StaticDimension) {
            throw new IllegalArgumentException("cannot broadcast matmul batch dimensions at result batch axis "
                    + axis + ": left=" + left + ", right=" + right);
        }
        // An unresolved/static pair retains the static extent under a deferred singleton-or-equal check.
        if (left instanceof StaticDimension) {
            return left;
        }
        if (right instanceof StaticDimension) {
            return right;
        }
        return DimensionExpressions.broadcast(left, right);
    }
}
