package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Ordinary-operation VJPs for all four vector/matrix pairings; traversal normalizes broadcasts. */
final class LinearVjpRules {
    private LinearVjpRules() {
    }

    static Tensor fourier(LinearOperation.Fourier fft, Tensor input, Tensor gradient) {
        long n = fft.length();
        var reverse = new LinearOperation.Fourier(n, !fft.inverse(), fft.onesided());
        if (!fft.onesided()) {
            var transformed = new TensorProducer(reverse, List.of(gradient)).output(0);
            if (input.descriptor().shape().dimension(-1).staticSize().orElseThrow() == 1)
                transformed = transformed.sliceAxis(-1, 0, 1);
            return fft.inverse() ? transformed.div((double) n) : transformed.mul((double) n);
        }
        // Each interior frequency represents two conjugate bins. DC and even Nyquist represent one.
        var k = Tensor.iota(Shape.of(n / 2 + 1), 0, DataType.INT64);
        var paired = k.greaterThan(Tensor.scalar(ScalarValue.int64(0)));
        if (n % 2 == 0) paired = paired.logicalAnd(k.lessThan(Tensor.scalar(ScalarValue.int64(n / 2))));
        var multiplicity = paired.cast(DataType.FLOAT64).add(1).expandDims(-1);
        if (!fft.inverse())
            return new TensorProducer(reverse, List.of(gradient.div(multiplicity))).output(0).mul((double) n);
        var spectrum = new TensorProducer(reverse, List.of(gradient)).output(0);
        var imag = Tensor.where(paired, spectrum.select(-1, 1), Tensor.scalar(ScalarValue.float64(0)));
        return Tensor.stack(-1, spectrum.select(-1, 0), imag).mul(multiplicity).div((double) n);
    }

    static Tensor determinant(Tensor input, Tensor gradient) {
        var shape = input.descriptor().shape();
        int row = shape.rank() - 2;
        var n = shape.dimension(row);
        var matchingAxes = n.equals(shape.dimension(row + 1));
        var one = Tensor.scalar(ScalarValue.int64(1));
        var inner = Shape.ofDimensions(DimensionExpressions.clampedShift(n, -1));
        Tensor positions, kept;
        if (matchingAxes && n.isStatic()) {
            positions = Tensor.iota(Shape.ofDimensions(n), 0, DataType.INT64);
            kept = Tensor.iota(inner, 0, DataType.INT64);
        } else {
            var extent = RuntimeShapeOps.extent(input, row);
            if (!matchingAxes) extent = RuntimeShapeOps.requireMatchingExtents(extent.expandDims(0),
                    RuntimeShapeOps.extent(input, row + 1).expandDims(0)).squeeze(0);
            positions = RuntimeShapeOps.iota(extent, Shape.ofDimensions(n));
            kept = RuntimeShapeOps.iota(extent.sub(one).maximum(ScalarValue.int64(0)), inner);
        }
        kept = kept.expandDims(0);
        var omitted = positions.expandDims(1);
        var survivors = kept.add(kept.greaterOrEqual(omitted).cast(DataType.INT64));
        var minors = input.gather(survivors, row).gather(survivors, row + 2);
        int[] order = new int[row + 4];
        for (int i = 0; i < row; i++) order[i] = i;
        order[row] = row;
        order[row + 1] = row + 2;
        order[row + 2] = row + 1;
        order[row + 3] = row + 3;
        // Cofactors, unlike det(A) times inv(A), remain valid at singular matrices.
        var parity = new TensorProducer(ElementwiseOperation.NumericBinary.MOD,
                List.of(omitted.add(positions), one.add(one))).output(0);
        var type = input.descriptor().dataType();
        var sign = Tensor.where(parity.equalTo(Tensor.scalar(ScalarValue.int64(0))),
                Tensor.scalar(ScalarValue.one(type)), Tensor.scalar(ScalarValue.one(type)).neg());
        var result = minors.permute(order).determinant().mul(sign).mul(gradient.expandDims(row).expandDims(row + 1));
        return matchingAxes ? result : RuntimeShapeOps.reshape(result, RuntimeShapeOps.shape(input), true, shape);
    }

    static Tensor diagonal(LinearOperation.Diagonal operation, Tensor input, Tensor gradient) {
        var shape = input.descriptor().shape();
        int first = shape.normalizeAxis(operation.firstAxis()), second = shape.normalizeAxis(operation.secondAxis());
        var updates = gradient.expandDims(second);
        var indices = Tensor.iota(updates.descriptor().shape(), first, DataType.INT64);
        return Tensor.full(shape, ScalarValue.zero(gradient.descriptor().dataType()))
                .scatterElements(indices, updates, second, ScatterReduction.NONE);
    }

    static List<Tensor> matmul(Tensor left, Tensor right, Tensor gradient) {
        int leftRank = left.descriptor().shape().rank();
        int rightRank = right.descriptor().shape().rank();
        if (leftRank == 1 && rightRank == 1) {
            return List.of(gradient.mul(right), gradient.mul(left));
        }
        if (leftRank == 1) {
            int axis = gradient.descriptor().shape().rank() - 1;
            return List.of(
                    gradient.expandDims(axis).contiguous().matmul(swapLastTwo(right)).squeeze(axis).contiguous(),
                    left.expandDims(1).contiguous().matmul(gradient.expandDims(axis).contiguous()));
        }
        if (rightRank == 1) {
            int axis = gradient.descriptor().shape().rank();
            return List.of(
                    gradient.expandDims(axis).contiguous().matmul(right.expandDims(0).contiguous()),
                    swapLastTwo(left).matmul(gradient.expandDims(axis).contiguous()).squeeze(axis).contiguous());
        }
        if (rightRank == 2 && leftRank > 2) {
            List<Integer> leadingAxes = axes(0, leftRank - 1);
            // Sum every shared row directly, preserving explicit batch axes until contraction.
            Tensor rightGradient = swapLastTwo(contract(gradient, left, leadingAxes, leadingAxes));
            return List.of(gradient.matmul(swapLastTwo(right)), rightGradient);
        }
        // Keep genuine batched right adjoints width-first, rather than transposing the large left operand.
        Tensor rightGradient = rightRank > 2
                ? swapLastTwo(swapLastTwo(gradient).matmul(left))
                : swapLastTwo(left).matmul(gradient);
        return List.of(gradient.matmul(swapLastTwo(right)), rightGradient);
    }

    static List<Tensor> contract(LinearOperation.Contract operation, Tensor left, Tensor right,
                                 Tensor gradient) {
        Shape leftShape = left.descriptor().shape();
        Shape rightShape = right.descriptor().shape();
        int[] leftToRight = new int[leftShape.rank()];
        int[] rightToLeft = new int[rightShape.rank()];
        Arrays.fill(leftToRight, -1);
        Arrays.fill(rightToLeft, -1);
        for (int pair = 0; pair < operation.leftAxes().size(); pair++) {
            int leftAxis = leftShape.normalizeAxis(operation.leftAxes().get(pair));
            int rightAxis = rightShape.normalizeAxis(operation.rightAxes().get(pair));
            leftToRight[leftAxis] = rightAxis;
            rightToLeft[rightAxis] = leftAxis;
        }
        List<Integer> leftFree = freeAxes(leftToRight);
        List<Integer> rightFree = freeAxes(rightToLeft);
        Tensor leftGradient = contract(gradient, right,
                axes(leftFree.size(), leftFree.size() + rightFree.size()), rightFree);
        Tensor rightGradient = contract(left, gradient, leftFree, axes(0, leftFree.size()));

        // Contractions emit free axes in operand order, not in the descriptor's pairing order.
        int[] leftPermutation = new int[leftShape.rank()];
        int[] rightPermutation = new int[rightShape.rank()];
        for (int free = 0; free < leftFree.size(); free++) {
            leftPermutation[leftFree.get(free)] = free;
        }
        int contracted = 0;
        for (int axis = 0; axis < rightToLeft.length; axis++) {
            if (rightToLeft[axis] >= 0) {
                leftPermutation[rightToLeft[axis]] = leftFree.size() + contracted++;
            }
        }
        contracted = 0;
        for (int axis = 0; axis < leftToRight.length; axis++) {
            if (leftToRight[axis] >= 0) {
                rightPermutation[leftToRight[axis]] = contracted++;
            }
        }
        for (int free = 0; free < rightFree.size(); free++) {
            rightPermutation[rightFree.get(free)] = contracted + free;
        }
        return List.of(permute(leftGradient, leftPermutation), permute(rightGradient, rightPermutation));
    }

    private static Tensor contract(Tensor left, Tensor right,
                                   List<Integer> leftAxes, List<Integer> rightAxes) {
        return new TensorProducer(new LinearOperation.Contract(leftAxes, rightAxes),
                List.of(left, right)).output(0);
    }

    private static List<Integer> freeAxes(int[] pairedAxes) {
        var result = new ArrayList<Integer>();
        for (int axis = 0; axis < pairedAxes.length; axis++) {
            if (pairedAxes[axis] < 0) result.add(axis);
        }
        return result;
    }

    private static List<Integer> axes(int start, int end) {
        var result = new ArrayList<Integer>(end - start);
        for (int axis = start; axis < end; axis++) result.add(axis);
        return result;
    }

    private static Tensor permute(Tensor tensor, int[] axes) {
        for (int axis = 0; axis < axes.length; axis++) {
            if (axes[axis] != axis) return tensor.permute(axes);
        }
        return tensor;
    }

    private static Tensor swapLastTwo(Tensor input) {
        int rank = input.descriptor().shape().rank();
        int[] axes = new int[rank];
        for (int axis = 0; axis < rank; axis++) {
            axes[axis] = axis;
        }
        axes[rank - 2] = rank - 1;
        axes[rank - 1] = rank - 2;
        return input.permute(axes);
    }
}
