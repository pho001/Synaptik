package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.BFloat16Bits;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E4M3Bits;
import io.github.pho001.synaptik.tensor.dtype.Float8E5M2Bits;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.NeuralOperation;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.StructuredOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.Map;

/**
 * Small static-shape formula interpreter; not a backend or precision model.
 * Double arrays cannot represent arbitrary INT64 values; integral checks use exactly representable inputs.
 */
final class TensorEvaluator {
    private TensorEvaluator() {
    }

    static double[] evaluate(Tensor tensor, Map<Tensor, double[]> inputs) {
        return evaluate(tensor, inputs, new IdentityHashMap<>());
    }

    private static double[] evaluate(Tensor tensor, Map<Tensor, double[]> inputs, Map<Tensor, double[]> cache) {
        double[] cached = cache.get(tensor);
        if (cached != null) {
            return cached;
        }
        int count = Math.toIntExact(tensor.descriptor().shape().elementCount());
        double[] result;
        if (tensor.provenance().isEmpty()) {
            result = inputs.get(tensor);
            if (result == null || result.length != count) {
                throw new AssertionError("Missing or incorrectly sized test input: " + tensor.descriptor());
            }
        } else {
            var producer = tensor.provenance().orElseThrow().producer();
            result = switch (producer.operation()) {
                case StructuredOperation operation ->
                        StructuredEvaluator.evaluate(operation, tensor, source -> evaluate(source, inputs, cache));
                case ReductionOperation operation ->
                        ReductionEvaluator.evaluate(operation, tensor, source -> evaluate(source, inputs, cache));
                case ElementwiseOperation operation ->
                        ElementwiseEvaluator.evaluate(operation, tensor, source -> evaluate(source, inputs, cache));
                case Operation.Full(_, var constant) -> {
                    double[] values = new double[count];
                    Arrays.fill(values, numericValue(constant));
                    yield values;
                }
                case Operation.Cast(var target) -> {
                    Tensor source = producer.inputs().getFirst();
                    double[] values = evaluate(source, inputs, cache);
                    double[] converted = new double[count];
                    for (int index = 0; index < count; index++) {
                        converted[index] = numericValue(CastValueConversions.convert(
                                scalarValue(source.descriptor().dataType(), values[index]), target));
                    }
                    yield converted;
                }
                case Operation.Add(), Operation.Sub(), Operation.Mul(), Operation.Div() -> {
                    Tensor left = producer.inputs().get(0);
                    Tensor right = producer.inputs().get(1);
                    double[] a = evaluate(left, inputs, cache);
                    double[] b = evaluate(right, inputs, cache);
                    double[] values = new double[count];
                    for (int index = 0; index < count; index++) {
                        double x = a[projectIndex(index, tensor.descriptor().shape(), left.descriptor().shape())];
                        double y = b[projectIndex(index, tensor.descriptor().shape(), right.descriptor().shape())];
                        values[index] = switch (producer.operation()) {
                            case Operation.Add _ -> x + y;
                            case Operation.Sub _ -> x - y;
                            case Operation.Mul _ -> x * y;
                            case Operation.Div _ -> x / y;
                            default -> throw new AssertionError("Unexpected binary test operation");
                        };
                    }
                    yield values;
                }
                case Operation.Neg() -> {
                    double[] input = evaluate(producer.inputs().getFirst(), inputs, cache);
                    double[] values = new double[count];
                    for (int index = 0; index < count; index++) {
                        values[index] = switch (tensor.descriptor().dataType()) {
                            case INT32 -> -(int) input[index];
                            case INT64 -> -(long) input[index];
                            default -> -input[index];
                        };
                    }
                    yield values;
                }
                case Operation.Reciprocal() -> {
                    double[] input = evaluate(producer.inputs().getFirst(), inputs, cache);
                    double[] values = new double[count];
                    for (int index = 0; index < count; index++) {
                        values[index] = 1 / input[index];
                    }
                    yield values;
                }
                case Operation.Exp(), Operation.Log(), Operation.Sqrt() -> {
                    double[] input = evaluate(producer.inputs().getFirst(), inputs, cache);
                    double[] values = new double[count];
                    for (int index = 0; index < count; index++) {
                        values[index] = switch (producer.operation()) {
                            case Operation.Exp _ -> StrictMath.exp(input[index]);
                            case Operation.Log _ -> StrictMath.log(input[index]);
                            case Operation.Sqrt _ -> StrictMath.sqrt(input[index]);
                            default -> throw new AssertionError("Unexpected elementary test operation");
                        };
                    }
                    yield values;
                }
                case Operation.Reshape _, Operation.ExpandDims _, Operation.Squeeze _ ->
                        evaluate(producer.inputs().getFirst(), inputs, cache).clone();
                case Operation.Expand _ -> {
                    Tensor source = producer.inputs().getFirst();
                    double[] values = evaluate(source, inputs, cache);
                    double[] expanded = new double[count];
                    for (int index = 0; index < count; index++) {
                        expanded[index] = values[projectIndex(index, tensor.descriptor().shape(), source.descriptor().shape())];
                    }
                    yield expanded;
                }
                case Operation.SumToShape _ -> {
                    Tensor source = producer.inputs().getFirst();
                    double[] values = evaluate(source, inputs, cache);
                    double[] sums = new double[count];
                    for (int index = 0; index < values.length; index++) {
                        sums[projectIndex(index, source.descriptor().shape(), tensor.descriptor().shape())] += values[index];
                    }
                    yield sums;
                }
                case Operation.Sum(var axes, var keepDimensions) -> {
                    Tensor source = producer.inputs().getFirst();
                    double[] values = evaluate(source, inputs, cache);
                    long[] dimensions = source.descriptor().shape().toLongArray();
                    long[] target = tensor.descriptor().shape().toLongArray();
                    boolean[] selected = new boolean[dimensions.length];
                    axes.forEach(axis -> selected[axis] = true);
                    double[] sums = new double[count];
                    for (int index = 0; index < values.length; index++) {
                        long[] coordinates = coordinates(index, dimensions);
                        int outputAxis = 0;
                        long outputIndex = 0;
                        for (int axis = 0; axis < dimensions.length; axis++) {
                            if (!selected[axis]) {
                                outputIndex = outputIndex * target[outputAxis++] + coordinates[axis];
                            } else if (keepDimensions) {
                                outputIndex *= target[outputAxis++];
                            }
                        }
                        sums[Math.toIntExact(outputIndex)] += values[index];
                    }
                    yield sums;
                }
                case IndexOperation.Contiguous _ -> evaluate(producer.inputs().getFirst(), inputs, cache).clone();
                case IndexOperation.Permute(var axes) -> {
                    Tensor source = producer.inputs().getFirst();
                    double[] values = evaluate(source, inputs, cache);
                    long[] sourceShape = source.descriptor().shape().toLongArray();
                    double[] permuted = new double[count];
                    for (int index = 0; index < count; index++) {
                        long[] out = coordinates(index, tensor.descriptor().shape().toLongArray());
                        long[] in = new long[out.length];
                        for (int axis = 0; axis < axes.size(); axis++) {
                            in[source.descriptor().shape().normalizeAxis(axes.get(axis))] = out[axis];
                        }
                        long sourceIndex = 0;
                        for (int axis = 0; axis < in.length; axis++) {
                            sourceIndex = sourceIndex * sourceShape[axis] + in[axis];
                        }
                        permuted[index] = values[Math.toIntExact(sourceIndex)];
                    }
                    yield permuted;
                }
                case LinearOperation.Contract operation -> {
                    Tensor left = producer.inputs().get(0);
                    Tensor right = producer.inputs().get(1);
                    double[] a = evaluate(left, inputs, cache);
                    double[] b = evaluate(right, inputs, cache);
                    Shape leftShape = left.descriptor().shape(), rightShape = right.descriptor().shape();
                    int[] leftAxes = operation.leftAxes().stream().mapToInt(leftShape::normalizeAxis).toArray();
                    int[] rightAxes = operation.rightAxes().stream().mapToInt(rightShape::normalizeAxis).toArray();
                    long[] l = leftShape.toLongArray(), r = rightShape.toLongArray();
                    boolean[] contractedLeft = new boolean[l.length], contractedRight = new boolean[r.length];
                    long[] terms = new long[leftAxes.length];
                    int termCount = 1;
                    for (int axis = 0; axis < leftAxes.length; axis++) {
                        contractedLeft[leftAxes[axis]] = true;
                        contractedRight[rightAxes[axis]] = true;
                        terms[axis] = l[leftAxes[axis]];
                        termCount = Math.multiplyExact(termCount, Math.toIntExact(terms[axis]));
                    }
                    double[] values = new double[count];
                    for (int index = 0; index < count; index++) {
                        long[] out = coordinates(index, tensor.descriptor().shape().toLongArray());
                        long[] lc = new long[l.length], rc = new long[r.length];
                        int free = 0;
                        for (int axis = 0; axis < l.length; axis++)
                            if (!contractedLeft[axis]) lc[axis] = out[free++];
                        for (int axis = 0; axis < r.length; axis++)
                            if (!contractedRight[axis]) rc[axis] = out[free++];
                        for (int term = 0; term < termCount; term++) {
                            long[] contracted = coordinates(term, terms);
                            for (int axis = 0; axis < leftAxes.length; axis++) {
                                lc[leftAxes[axis]] = contracted[axis];
                                rc[rightAxes[axis]] = contracted[axis];
                            }
                            long li = 0, ri = 0;
                            for (int axis = 0; axis < l.length; axis++) li = li * l[axis] + lc[axis];
                            for (int axis = 0; axis < r.length; axis++) ri = ri * r[axis] + rc[axis];
                            values[index] += a[Math.toIntExact(li)] * b[Math.toIntExact(ri)];
                        }
                    }
                    yield values;
                }
                case LinearOperation.Matmul _ -> {
                    Tensor left = producer.inputs().get(0);
                    Tensor right = producer.inputs().get(1);
                    double[] a = evaluate(left, inputs, cache);
                    double[] b = evaluate(right, inputs, cache);
                    long[] l = left.descriptor().shape().toLongArray();
                    long[] r = right.descriptor().shape().toLongArray();
                    int leftBatch = Math.max(0, l.length - 2);
                    int rightBatch = Math.max(0, r.length - 2);
                    int batches = Math.max(leftBatch, rightBatch);
                    double[] values = new double[count];
                    for (int index = 0; index < count; index++) {
                        long[] c = coordinates(index, tensor.descriptor().shape().toLongArray());
                        for (long k = 0; k < l[l.length - 1]; k++) {
                            long li = 0;
                            for (int axis = 0; axis < leftBatch; axis++) {
                                li = li * l[axis] + (l[axis] == 1 ? 0 : c[batches - leftBatch + axis]);
                            }
                            if (l.length > 1) {
                                li = li * l[l.length - 2] + c[batches];
                            }
                            li = li * l[l.length - 1] + k;
                            long ri = 0;
                            for (int axis = 0; axis < rightBatch; axis++) {
                                ri = ri * r[axis] + (r[axis] == 1 ? 0 : c[batches - rightBatch + axis]);
                            }
                            ri = ri * r[r.length == 1 ? 0 : r.length - 2] + k;
                            if (r.length > 1) {
                                ri = ri * r[r.length - 1] + c[batches + (l.length == 1 ? 0 : 1)];
                            }
                            values[index] += a[Math.toIntExact(li)] * b[Math.toIntExact(ri)];
                        }
                    }
                    yield values;
                }
                default -> throw new AssertionError("Unsupported formula-test operation: " + producer.operation());
            };
        }
        if (result.length != count) {
            throw new AssertionError("Test interpreter output size mismatch");
        }
        cache.put(tensor, result);
        return result;
    }

    private static int projectIndex(int index, Shape expanded, Shape original) {
        long[] coordinates = coordinates(index, expanded.toLongArray());
        long[] dimensions = original.toLongArray();
        int offset = expanded.rank() - original.rank();
        long result = 0;
        for (int axis = 0; axis < dimensions.length; axis++) {
            result = result * dimensions[axis] + (dimensions[axis] == 1 ? 0 : coordinates[axis + offset]);
        }
        return Math.toIntExact(result);
    }

    private static long[] coordinates(int index, long[] dimensions) {
        long[] result = new long[dimensions.length];
        for (int axis = dimensions.length - 1; axis >= 0; axis--) {
            result[axis] = index % dimensions[axis];
            index /= Math.toIntExact(dimensions[axis]);
        }
        return result;
    }

    static double numericValue(ScalarValue value) {
        return switch (value.dataType()) {
            case FLOAT64 -> value.float64Value();
            case FLOAT32 -> value.float32Value();
            case BFLOAT16 -> BFloat16Bits.toFloat(value.bfloat16Bits());
            case FLOAT16 -> Float16Bits.toFloat(value.float16Bits());
            case FLOAT8_E4M3 -> Float8E4M3Bits.toFloat(value.float8E4m3Bits());
            case FLOAT8_E5M2 -> Float8E5M2Bits.toFloat(value.float8E5m2Bits());
            case INT32 -> value.int32Value();
            case INT64 -> value.int64Value();
            case BOOL -> value.booleanValue() ? 1 : 0;
        };
    }

    static ScalarValue scalarValue(DataType type, double value) {
        return switch (type) {
            case FLOAT64 -> ScalarValue.float64(value);
            case FLOAT32 -> ScalarValue.float32((float) value);
            case BFLOAT16 -> ScalarValue.bfloat16((float) value);
            case FLOAT16 -> ScalarValue.float16((float) value);
            case FLOAT8_E4M3 -> ScalarValue.float8E4m3((float) value);
            case FLOAT8_E5M2 -> ScalarValue.float8E5m2((float) value);
            case INT32 -> ScalarValue.int32((int) value);
            case INT64 -> ScalarValue.int64((long) value);
            case BOOL -> ScalarValue.bool(value != 0);
        };
    }
}
