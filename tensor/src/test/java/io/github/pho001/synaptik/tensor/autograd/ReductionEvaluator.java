package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import java.util.Arrays;
import java.util.List;
import java.util.function.Function;

/** Small double/static-shape interpreter for reduction formula tests, not a backend precision model. */
final class ReductionEvaluator {
    private ReductionEvaluator() {}

    static double[] evaluate(ReductionOperation operation, Tensor output, Function<Tensor, double[]> evaluate) {
        Tensor input = output.provenance().orElseThrow().producer().inputs().getFirst();
        double[] values = evaluate.apply(input);
        long[] dimensions = input.descriptor().shape().toLongArray();
        return switch (operation) {
            case ReductionOperation.CumSum v -> scan(values, dimensions, v.axis(), v.exclusive(), v.reverse(), false);
            case ReductionOperation.CumProd v -> scan(values, dimensions, v.axis(), v.exclusive(), v.reverse(), true);
            case ReductionOperation.Mean v -> reduce(operation, values, dimensions, v.axes());
            case ReductionOperation.Prod v -> reduce(operation, values, dimensions, v.axes());
            case ReductionOperation.Min v -> reduce(operation, values, dimensions, v.axes());
            case ReductionOperation.Max v -> reduce(operation, values, dimensions, v.axes());
            case ReductionOperation.LogSumExp v -> reduce(operation, values, dimensions, v.axes());
            case ReductionOperation.Variance v -> reduce(operation, values, dimensions, v.axes());
            case ReductionOperation.StandardDeviation v -> reduce(operation, values, dimensions, v.axes());
            case ReductionOperation.L1Norm v -> reduce(operation, values, dimensions, v.axes());
            case ReductionOperation.L2Norm v -> reduce(operation, values, dimensions, v.axes());
            default -> throw new AssertionError("Reduction test interpreter does not implement " + operation);
        };
    }

    private static double[] scan(double[] values, long[] dimensions, int axis,
            boolean exclusive, boolean reverse, boolean product) {
        int outer = 1;
        int inner = 1;
        int extent = Math.toIntExact(dimensions[axis]);
        for (int i = 0; i < axis; i++) outer = Math.multiplyExact(outer, Math.toIntExact(dimensions[i]));
        for (int i = axis + 1; i < dimensions.length; i++) inner = Math.multiplyExact(inner, Math.toIntExact(dimensions[i]));
        double[] result = new double[values.length];
        for (int o = 0; o < outer; o++) {
            for (int i = 0; i < inner; i++) {
                double accumulated = product ? 1 : 0;
                for (int step = 0; step < extent; step++) {
                    int position = reverse ? extent - 1 - step : step;
                    int index = (o * extent + position) * inner + i;
                    if (exclusive) result[index] = accumulated;
                    accumulated = product ? accumulated * values[index] : accumulated + values[index];
                    if (!exclusive) result[index] = accumulated;
                }
            }
        }
        return result;
    }

    private static double[] reduce(ReductionOperation operation, double[] values, long[] dimensions,
            List<Integer> axes) {
        boolean[] selected = new boolean[dimensions.length];
        axes.forEach(axis -> selected[axis] = true);
        int count = 1;
        for (int axis = 0; axis < dimensions.length; axis++) {
            if (!selected[axis]) count = Math.multiplyExact(count, Math.toIntExact(dimensions[axis]));
        }
        double identity = switch (operation) {
            case ReductionOperation.Prod _ -> 1;
            case ReductionOperation.Min _ -> Double.POSITIVE_INFINITY;
            case ReductionOperation.Max _, ReductionOperation.LogSumExp _ -> Double.NEGATIVE_INFINITY;
            default -> 0;
        };
        double[] result = new double[count];
        int[] counts = new int[count];
        Arrays.fill(result, identity);
        for (int index = 0; index < values.length; index++) {
            int target = bucket(index, dimensions, selected);
            double value = values[index];
            counts[target]++;
            result[target] = switch (operation) {
                case ReductionOperation.Prod _ -> result[target] * value;
                case ReductionOperation.Min _ -> Math.min(result[target], value);
                case ReductionOperation.Max _, ReductionOperation.LogSumExp _ -> Math.max(result[target], value);
                case ReductionOperation.L1Norm _ -> result[target] + Math.abs(value);
                case ReductionOperation.L2Norm _ -> result[target] + value * value;
                default -> result[target] + value;
            };
        }
        if (operation instanceof ReductionOperation.Variance || operation instanceof ReductionOperation.StandardDeviation) {
            double[] squares = new double[count];
            for (int index = 0; index < values.length; index++) {
                int target = bucket(index, dimensions, selected);
                double centered = values[index] - result[target] / counts[target];
                squares[target] += centered * centered;
            }
            long correction = switch (operation) {
                case ReductionOperation.Variance v -> v.correction();
                case ReductionOperation.StandardDeviation v -> v.correction();
                default -> throw new AssertionError(operation);
            };
            for (int index = 0; index < count; index++) {
                result[index] = squares[index] / (counts[index] - correction);
                if (operation instanceof ReductionOperation.StandardDeviation) result[index] = Math.sqrt(result[index]);
            }
        } else if (operation instanceof ReductionOperation.Mean) {
            for (int index = 0; index < count; index++) result[index] /= counts[index];
        } else if (operation instanceof ReductionOperation.L2Norm) {
            for (int index = 0; index < count; index++) result[index] = Math.sqrt(result[index]);
        } else if (operation instanceof ReductionOperation.LogSumExp) {
            double[] sums = new double[count];
            for (int index = 0; index < values.length; index++) {
                int target = bucket(index, dimensions, selected);
                sums[target] += Math.exp(values[index] - result[target]);
            }
            for (int index = 0; index < count; index++) {
                if (counts[index] != 1 && Double.isFinite(result[index])) result[index] += Math.log(sums[index]);
            }
        }
        return result;
    }

    private static int bucket(int index, long[] dimensions, boolean[] selected) {
        int result = 0;
        int stride = 1;
        for (int axis = dimensions.length - 1; axis >= 0; axis--) {
            int extent = Math.toIntExact(dimensions[axis]);
            int coordinate = index % extent;
            index /= extent;
            if (!selected[axis]) {
                result += coordinate * stride;
                stride = Math.multiplyExact(stride, extent);
            }
        }
        return result;
    }
}
