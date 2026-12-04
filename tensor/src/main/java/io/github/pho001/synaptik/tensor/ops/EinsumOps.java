package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.DataTypePromotion;
import io.github.pho001.synaptik.tensor.dtype.DataTypeRules;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

/** Constructs Einstein summation from differentiable tensor primitives. */
public final class EinsumOps {
    private static final int LETTERS = 52;
    private static final int ELLIPSIS = -1;
    private static final Dimension ONE = new StaticDimension(1);

    private EinsumOps() {}

    /**
     * Multiplies and sums operands according to an Einstein summation equation. Labels are
     * case-sensitive ASCII letters; shared axes broadcast, but repeated axes within one operand
     * form a diagonal and must match exactly. Ellipses are right-aligned across operands. An
     * implicit output starts with the ellipsis axes and keeps labels that occur once in ASCII
     * order. Explicit output labels may be reordered or omitted to sum over them.
     *
     * @param equation comma-separated input terms, optionally followed by {@code ->} and an output term
     * @param inputs one or more numeric operands; an empty term represents a scalar
     * @return lazy output in the promoted numeric type
     * @throws IllegalArgumentException if the equation, ranks, known extents or dtypes are incompatible
     */
    public static Tensor einsum(String equation, Tensor... inputs) {
        Objects.requireNonNull(equation, "equation");
        Objects.requireNonNull(inputs, "inputs");
        String compact = equation.replaceAll("\\p{javaWhitespace}+", "");
        int arrow = compact.indexOf("->");
        String[] terms = (arrow < 0 ? compact : compact.substring(0, arrow)).split(",", -1);
        if (terms.length != inputs.length) {
            throw new IllegalArgumentException("Einsum equation has " + terms.length + " terms for " + inputs.length + " inputs");
        }

        Term[] parsed = new Term[terms.length];
        int[] occurrences = new int[LETTERS];
        int ellipsisRank = 0;
        DataType type = null;
        for (int i = 0; i < inputs.length; i++) {
            Tensor input = Objects.requireNonNull(inputs[i], "input");
            DataType inputType = input.descriptor().dataType();
            type = i == 0 ? DataTypeRules.requireNumeric(inputType, "input") : DataTypePromotion.promoteNumeric(type, inputType);
            parsed[i] = parse(terms[i], shape(input).rank());
            ellipsisRank = Math.max(ellipsisRank, parsed[i].ellipsisRank());
            for (int label : parsed[i].labels()) {
                if (label != ELLIPSIS) occurrences[label]++;
            }
        }

        List<Integer> output = arrow < 0
                ? implicitOutput(occurrences, ellipsisRank)
                : expandEllipsis(parse(compact.substring(arrow + 2), -1, ellipsisRank), ellipsisRank);
        int[] uses = new int[LETTERS + ellipsisRank];
        for (int label : output) {
            if (uses[label] != 0 || (label < LETTERS && occurrences[label] == 0)) {
                throw new IllegalArgumentException("Einsum output labels must be distinct and present in an input");
            }
            uses[label] = 1;
        }
        List<Operand> operands = new ArrayList<>(inputs.length);
        for (int i = 0; i < inputs.length; i++) {
            Tensor value = inputs[i];
            if (value.descriptor().dataType() != type) value = value.cast(type);
            Operand operand = diagonal(value, expandEllipsis(parsed[i], ellipsisRank));
            for (int label : operand.labels()) uses[label]++;
            operands.add(operand);
        }
        // A label occurring in only one operand and absent from the output can be summed now.
        for (int i = 0; i < operands.size(); i++) operands.set(i, reduceLocal(operands.get(i), uses));
        Operand result = operands.getFirst();
        for (int next = 1; next < operands.size(); next++) {
            // Prefer a connected term to an outer product with an unrelated operand.
            int chosen = nextOperand(result, operands, next, uses, output);
            Operand right = operands.get(chosen);
            operands.set(chosen, operands.get(next));
            result = combine(result, right, uses);
        }
        return reorder(result, output);
    }

    private static Term parse(String term, int rank) {
        return parse(term, rank, 0);
    }

    private static Term parse(String term, int rank, int outputEllipsisRank) {
        List<Integer> labels = new ArrayList<>(term.length());
        boolean ellipsis = false;
        for (int i = 0; i < term.length(); i++) {
            char letter = term.charAt(i);
            if (letter >= 'A' && letter <= 'Z') {
                labels.add(letter - 'A');
            } else if (letter >= 'a' && letter <= 'z') {
                labels.add(letter - 'a' + 26);
            } else if (letter == '.' && !ellipsis && term.startsWith("...", i)) {
                labels.add(ELLIPSIS);
                ellipsis = true;
                i += 2;
            } else {
                throw new IllegalArgumentException("Invalid Einsum term: " + term);
            }
        }
        int fixed = labels.size() - (ellipsis ? 1 : 0);
        if (rank >= 0 && (fixed > rank || (!ellipsis && fixed != rank))) {
            throw new IllegalArgumentException("Einsum term '" + term + "' does not match rank " + rank);
        }
        return new Term(labels, !ellipsis ? 0 : rank < 0 ? outputEllipsisRank : rank - fixed);
    }

    private static List<Integer> expandEllipsis(Term term, int rank) {
        if (!term.labels().contains(ELLIPSIS)) return term.labels();
        List<Integer> result = new ArrayList<>(term.labels().size() - 1 + term.ellipsisRank());
        for (int label : term.labels()) {
            if (label == ELLIPSIS) {
                for (int axis = rank - term.ellipsisRank(); axis < rank; axis++) result.add(LETTERS + axis);
            } else {
                result.add(label);
            }
        }
        return result;
    }

    private static List<Integer> implicitOutput(int[] occurrences, int rank) {
        List<Integer> result = new ArrayList<>();
        for (int axis = 0; axis < rank; axis++) result.add(LETTERS + axis);
        for (int label = 0; label < LETTERS; label++) if (occurrences[label] == 1) result.add(label);
        return result;
    }

    private static Operand diagonal(Tensor value, List<Integer> labels) {
        for (int second = 1; second < labels.size(); second++) {
            int first = labels.indexOf(labels.get(second));
            if (first != second) {
                value = new TensorProducer(new LinearOperation.Diagonal(first, second), List.of(value)).output(0);
                labels.remove(second--);
            }
        }
        return new Operand(value, labels);
    }

    private static Operand reduceLocal(Operand input, int[] uses) {
        int count = 0;
        for (int label : input.labels()) if (uses[label] == 1) count++;
        if (count == 0) return input;
        int[] axes = new int[count];
        List<Integer> labels = new ArrayList<>(input.labels().size() - count);
        int index = 0;
        for (int axis = 0; axis < input.labels().size(); axis++) {
            int label = input.labels().get(axis);
            if (uses[label] == 1) axes[index++] = axis;
            else labels.add(label);
        }
        return new Operand(input.value().sum(axes), labels);
    }

    private static int nextOperand(Operand result, List<Operand> operands, int next, int[] uses, List<Integer> output) {
        boolean canConnect = false;
        for (int label : result.labels()) {
            if (uses[label] > (output.contains(label) ? 2 : 1)) {
                canConnect = true;
                break;
            }
        }
        if (canConnect) {
            for (int candidate = next; candidate < operands.size(); candidate++) {
                for (int label : operands.get(candidate).labels()) {
                    if (result.labels().contains(label)) return candidate;
                }
            }
        }
        return next;
    }

    private static Operand combine(Operand left, Operand right, int[] uses) {
        List<Integer> batch = new ArrayList<>();
        List<Integer> contracted = new ArrayList<>();
        List<Integer> leftFree = new ArrayList<>();
        List<Integer> rightFree = new ArrayList<>();
        for (int label : left.labels()) {
            if (!right.labels().contains(label)) {
                leftFree.add(label);
            } else if (--uses[label] == 1) {
                contracted.add(label);
            } else {
                batch.add(label);
            }
        }
        for (int label : right.labels()) if (!left.labels().contains(label)) rightFree.add(label);
        if (contracted.isEmpty()) {
            List<Integer> labels = join(left.labels(), rightFree);
            return new Operand(align(left, labels).mul(align(right, labels)), labels);
        }

        // Contract/MatMul require equal inner extents, so make any singleton contraction axes
        // explicitly broadcastable without expanding unrelated free or batch axes.
        List<Integer> leftAxes = new ArrayList<>(contracted.size());
        List<Integer> rightAxes = new ArrayList<>(contracted.size());
        Dimension[] leftDims = null;
        Dimension[] rightDims = null;
        for (int label : contracted) {
            int l = left.labels().indexOf(label);
            int r = right.labels().indexOf(label);
            leftAxes.add(l);
            rightAxes.add(r);
            Dimension a = shape(left.value()).dimension(l);
            Dimension b = shape(right.value()).dimension(r);
            Dimension extent = DimensionExpressions.broadcast(a, b);
            if (!a.equals(extent)) {
                if (leftDims == null) leftDims = dimensions(left.value());
                leftDims[l] = extent;
            }
            if (!b.equals(extent)) {
                if (rightDims == null) rightDims = dimensions(right.value());
                rightDims[r] = extent;
            }
        }
        if (leftDims != null) left = new Operand(left.value().expand(Shape.ofDimensions(leftDims)), left.labels());
        if (rightDims != null) right = new Operand(right.value().expand(Shape.ofDimensions(rightDims)), right.labels());
        if (batch.isEmpty()) {
            Tensor value = new TensorProducer(new LinearOperation.Contract(leftAxes, rightAxes),
                    List.of(left.value(), right.value())).output(0);
            return new Operand(value, join(leftFree, rightFree));
        }
        return batchedContract(left, right, batch, leftFree, rightFree, contracted);
    }

    private static Operand batchedContract(Operand left, Operand right, List<Integer> batch,
                                           List<Integer> leftFree, List<Integer> rightFree, List<Integer> contracted) {
        Tensor l = reorder(left, join(batch, leftFree, contracted));
        Tensor r = reorder(right, join(batch, contracted, rightFree));
        int batchRank = batch.size();
        int innerStart = batchRank + leftFree.size();
        int rightStart = batchRank + contracted.size();
        Shape leftShape = shape(l);
        Shape rightShape = shape(r);
        Dimension inner = product(leftShape, innerStart, leftShape.rank());
        Tensor product = LinearOps.matmul(matrix(l, batchRank, product(leftShape, batchRank, innerStart), inner),
                matrix(r, batchRank, inner, product(rightShape, rightStart, rightShape.rank())));
        Dimension[] result = new Dimension[batchRank + leftFree.size() + rightFree.size()];
        for (int axis = 0; axis < batchRank; axis++) result[axis] = shape(product).dimension(axis);
        for (int axis = batchRank; axis < innerStart; axis++) result[axis] = leftShape.dimension(axis);
        for (int axis = 0; axis < rightFree.size(); axis++) result[innerStart + axis] = rightShape.dimension(rightStart + axis);
        return new Operand(reshape(product, result), join(batch, leftFree, rightFree));
    }

    private static Tensor matrix(Tensor value, int batchRank, Dimension rows, Dimension columns) {
        Dimension[] dims = new Dimension[batchRank + 2];
        for (int axis = 0; axis < batchRank; axis++) dims[axis] = shape(value).dimension(axis);
        dims[batchRank] = rows;
        dims[batchRank + 1] = columns;
        return reshape(value, dims);
    }

    private static Dimension product(Shape shape, int start, int end) {
        Dimension result = ONE;
        for (int axis = start; axis < end; axis++) result = DimensionExpressions.multiply(result, shape.dimension(axis));
        return result;
    }

    private static Tensor align(Operand input, List<Integer> target) {
        if (input.labels().size() == target.size()) return reorder(input, target);
        List<Integer> present = new ArrayList<>(input.labels().size());
        for (int label : target) if (input.labels().contains(label)) present.add(label);
        Tensor value = reorder(input, present);
        for (int axis = 0; axis < target.size(); axis++) {
            if (!input.labels().contains(target.get(axis))) value = value.expandDims(axis);
        }
        return value;
    }

    private static Tensor reorder(Operand input, List<Integer> labels) {
        if (input.labels().equals(labels)) return input.value();
        int[] axes = new int[labels.size()];
        for (int axis = 0; axis < axes.length; axis++) axes[axis] = input.labels().indexOf(labels.get(axis));
        return TransformOps.permute(input.value(), axes);
    }

    @SafeVarargs
    private static List<Integer> join(List<Integer>... parts) {
        int size = 0;
        for (List<Integer> part : parts) size += part.size();
        List<Integer> result = new ArrayList<>(size);
        for (List<Integer> part : parts) result.addAll(part);
        return result;
    }

    private static Tensor reshape(Tensor value, Dimension[] dimensions) {
        Shape target = Shape.ofDimensions(dimensions);
        return shape(value).equals(target) ? value : value.reshape(target);
    }

    private static Dimension[] dimensions(Tensor value) {
        return shape(value).dimensions().toArray(Dimension[]::new);
    }

    private static Shape shape(Tensor value) {
        return value.descriptor().shape();
    }

    private record Term(List<Integer> labels, int ellipsisRank) {}
    private record Operand(Tensor value, List<Integer> labels) {}
}
