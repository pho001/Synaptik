package io.github.pho001.synaptik.graph.capture;

import io.github.pho001.synaptik.graph.ir.*;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.function.DoubleBinaryOperator;
import java.util.function.DoubleUnaryOperator;
import java.util.function.Function;
import java.util.function.IntFunction;

/** Static-shape double formulas for capture proofs, not a backend or a precision model. */
final class GraphEvaluator {
    private GraphEvaluator() {}

    static double[] evaluate(Graph graph, ValueId result, Map<ValueId, double[]> inputs) {
        return new Frame(graph, inputs::get, null, null).value(result);
    }

    private static final class Frame {
        private final Graph graph;
        private final Function<ValueId, double[]> bindings;
        private final GraphNode[] producers;
        private final double[][] values;
        private final IntFunction<double[]>[] executions;
        private final GraphScanActivity activity;
        private final boolean[] presence;

        @SuppressWarnings("unchecked")
        Frame(Graph graph, Function<ValueId, double[]> bindings, GraphScanActivity activity, boolean[] presence) {
            this.graph = graph;
            this.bindings = bindings;
            this.activity = activity;
            this.presence = presence;
            producers = new GraphNode[graph.values().size()];
            values = new double[graph.values().size()][];
            executions = (IntFunction<double[]>[]) new IntFunction<?>[graph.nodes().size()];
            for (GraphNode node : graph.nodes()) {
                for (ValueId output : node.outputs()) producers[output.value()] = node;
            }
        }

        double[] value(ValueId id) {
            if (values[id.value()] != null) return values[id.value()];
            GraphNode producer = producers[id.value()];
            double[] result;
            if (producer == null) {
                result = bindings.apply(id);
                if (result == null) throw new AssertionError("Unbound graph input: " + id);
            } else {
                int index = producer.id().value();
                if (executions[index] == null) executions[index] = execute(producer);
                result = executions[index].apply(producer.outputs().indexOf(id));
            }
            if (result.length != count(id)) throw new AssertionError("Incorrect value size: " + id);
            values[id.value()] = result;
            return result;
        }

        private int count(ValueId id) { return size(graph.value(id).descriptor().shape()); }
        private Shape shape(ValueId id) { return graph.value(id).descriptor().shape(); }

        private IntFunction<double[]> execute(GraphNode node) {
            if (activity != null) {
                GraphScanActivity.Merge merge = activity.merges().get(node.id());
                List<Integer> accumulator = activity.accumulators().get(node.id());
                List<Integer> scope = activity.operations().get(node.id());
                boolean left = merge != null && active(activity, merge.left(), presence);
                boolean right = merge != null && active(activity, merge.right(), presence);
                if (merge != null && left != right) {
                    double[] selected = value(node.inputs().get(left ? 0 : 1));
                    return _ -> selected;
                }
                if (accumulator != null && !active(activity, accumulator, presence)) {
                    double[] previous = value(node.inputs().getFirst());
                    return _ -> previous;
                }
                if (scope != null && !active(activity, scope, presence)) {
                    double[][] zeros = new double[node.outputs().size()][];
                    for (int i = 0; i < zeros.length; i++) zeros[i] = new double[count(node.outputs().get(i))];
                    return slot -> zeros[slot];
                }
            }
            return switch (node.operation()) {
                case GraphOperation.Alias ignored -> throw new IllegalArgumentException("Evaluate bound graphs only");
                case GraphOperation.Primitive(var operation) -> {
                    if (node.outputs().size() != 1) throw new AssertionError("Unsupported multioutput primitive: " + operation);
                    double[] result = primitive(node, operation);
                    yield _ -> result;
                }
                case GraphOperation.If conditional -> conditional(node, conditional);
                case GraphOperation.RuntimeIf _, GraphOperation.RuntimeLoop _ ->
                        throw new AssertionError("Runtime-directed regions use the device execution tests");
                case GraphOperation.While loop -> {
                    double[][] tuple = loop(node, loop);
                    yield slot -> tuple[slot];
                }
                case GraphOperation.Scan scan -> {
                    double[][] tuple = scan(node, scan);
                    yield slot -> tuple[slot];
                }
            };
        }

        private IntFunction<double[]> conditional(GraphNode node, GraphOperation.If operation) {
            boolean selectedTrue = value(node.inputs().getFirst())[0] != 0;
            GraphRegion selected = selectedTrue ? operation.whenTrue() : operation.whenFalse();
            Frame local = region(selected, position -> value(node.inputs().get(position + 1)), null, null);
            int publicCount = selected.results().size();
            int falseOffset = publicCount + operation.whenTrue().residuals().size();
            return slot -> {
                if (slot < publicCount) return local.value(selected.results().get(slot));
                if ((slot < falseOffset) != selectedTrue) return new double[count(node.outputs().get(slot))];
                int offset = selectedTrue ? publicCount : falseOffset;
                return local.value(selected.residuals().get(slot - offset));
            };
        }

        private double[][] loop(GraphNode node, GraphOperation.While operation) {
            int c = operation.carryCount();
            List<double[]> carry = new ArrayList<>();
            for (int i = 0; i < c; i++) carry.add(value(node.inputs().get(i)));
            while (true) {
                List<double[]> current = carry;
                IntFunction<double[]> actual = position -> position < c ? current.get(position) : value(node.inputs().get(position));
                Frame condition = region(operation.condition(), actual, null, null);
                if (condition.value(operation.condition().results().getFirst())[0] == 0) return carry.toArray(double[][]::new);
                Frame body = region(operation.body(), actual, null, null);
                List<double[]> next = new ArrayList<>();
                for (ValueId result : operation.body().results()) next.add(body.value(result));
                carry = next;
            }
        }

        private double[][] scan(GraphNode node, GraphOperation.Scan operation) {
            if (operation.lengthAware()) throw new AssertionError("Only all-valid scans are interpreted");
            int c = operation.carryCount(), s = operation.sequenceCount();
            int time = Math.toIntExact(dimensions(shape(node.inputs().get(c)))[0]);
            GraphRegion body = operation.body();
            List<double[]> carry = new ArrayList<>();
            for (int i = 0; i < c; i++) carry.add(value(node.inputs().get(i)));
            double[][] ports = new double[node.outputs().size()][];
            for (int i = c; i < ports.length; i++) ports[i] = new double[count(node.outputs().get(i))];
            GraphScanActivity control = operation.activity().orElse(null);
            boolean[] present = control == null ? null : new boolean[control.channelCount()];
            if (control != null) for (int i = 0; i < present.length; i++) present[i] = control.initialPresence().get(i);
            for (int iteration = 0; iteration < time; iteration++) {
                int t = operation.reverse() ? time - 1 - iteration : iteration;
                List<double[]> current = carry;
                Frame local = region(body, position -> {
                    if (position < c) return current.get(position);
                    if (position < c + s) {
                        int count = size(body.graph().value(body.graph().inputs().get(position)).descriptor().shape());
                        return Arrays.copyOfRange(value(node.inputs().get(position)), t * count, (t + 1) * count);
                    }
                    return value(node.inputs().get(position));
                }, control, present);
                List<double[]> next = new ArrayList<>();
                for (int i = 0; i < c; i++) next.add(local.value(body.results().get(i)));
                if (control != null) {
                    boolean[] following = new boolean[present.length];
                    for (int i = 0; i < following.length; i++) {
                        following[i] = active(control, control.nextCarryScopes().get(i), present);
                        if (!following[i]) next.set(i, new double[next.get(i).length]);
                    }
                    present = following;
                }
                List<ValueId> histories = new ArrayList<>(body.results().subList(c, body.results().size()));
                histories.addAll(body.residuals());
                for (int i = 0; i < histories.size(); i++) {
                    double[] history = local.value(histories.get(i));
                    System.arraycopy(history, 0, ports[c + i], t * history.length, history.length);
                }
                carry = next;
            }
            for (int i = 0; i < c; i++) ports[i] = carry.get(i);
            return ports;
        }

        private double[] primitive(GraphNode node, Operation operation) {
            ValueId output = node.outputs().getFirst();
            int count = count(output);
            return switch (operation) {
                case Operation.Full(_, var constant) -> {
                    double[] result = new double[count];
                    Arrays.fill(result, number(constant));
                    yield result;
                }
                case Operation.Add() -> binary(node, (x, y) -> x + y);
                case Operation.Sub() -> binary(node, (x, y) -> x - y);
                case Operation.Mul() -> binary(node, (x, y) -> x * y);
                case Operation.Div() -> binary(node, (x, y) -> x / y);
                case ElementwiseOperation.GreaterThan() -> binary(node, (x, y) -> x > y ? 1 : 0);
                case ElementwiseOperation.GreaterOrEqual() -> binary(node, (x, y) -> x >= y ? 1 : 0);
                case ElementwiseOperation.LessThan() -> binary(node, (x, y) -> x < y ? 1 : 0);
                case ElementwiseOperation.LessOrEqual() -> binary(node, (x, y) -> x <= y ? 1 : 0);
                case ElementwiseOperation.EqualTo() -> binary(node, (x, y) -> x == y ? 1 : 0);
                case ElementwiseOperation.NotEqualTo() -> binary(node, (x, y) -> x != y ? 1 : 0);
                case Operation.Neg() -> unary(node, x -> -x);
                case Operation.Reciprocal() -> unary(node, x -> 1 / x);
                case Operation.Exp() -> unary(node, StrictMath::exp);
                case Operation.Log() -> unary(node, StrictMath::log);
                case Operation.Sqrt() -> unary(node, StrictMath::sqrt);
                case ElementwiseOperation.ScalarAdd(var scalar) -> unary(node, x -> x + number(scalar));
                case ElementwiseOperation.ScalarSub(var scalar) -> unary(node, x -> x - number(scalar));
                case ElementwiseOperation.ScalarMul(var scalar) -> unary(node, x -> x * number(scalar));
                case ElementwiseOperation.ScalarDiv(var scalar) -> unary(node, x -> x / number(scalar));
                case Operation.Reshape _, Operation.ExpandDims _, Operation.Squeeze _, IndexOperation.Contiguous _ ->
                        value(node.inputs().getFirst()).clone();
                case Operation.Expand _ -> {
                    ValueId source = node.inputs().getFirst();
                    double[] input = value(source), result = new double[count];
                    for (int i = 0; i < count; i++) result[i] = input[project(i, shape(output), shape(source))];
                    yield result;
                }
                case Operation.SumToShape _ -> {
                    ValueId source = node.inputs().getFirst();
                    double[] input = value(source), result = new double[count];
                    for (int i = 0; i < input.length; i++) result[project(i, shape(source), shape(output))] += input[i];
                    yield result;
                }
                case Operation.Sum(var axes, var keepDimensions) -> {
                    ValueId source = node.inputs().getFirst();
                    double[] input = value(source), result = new double[count];
                    long[] from = dimensions(shape(source)), to = dimensions(shape(output));
                    for (int i = 0; i < input.length; i++) {
                        long[] coordinates = coordinates(i, from);
                        int outputAxis = 0, index = 0;
                        for (int axis = 0; axis < from.length; axis++) {
                            if (!axes.contains(axis)) index = Math.toIntExact(index * to[outputAxis++] + coordinates[axis]);
                            else if (keepDimensions) index = Math.toIntExact(index * to[outputAxis++]);
                        }
                        result[index] += input[i];
                    }
                    yield result;
                }
                case IndexOperation.Permute(var axes) -> {
                    ValueId source = node.inputs().getFirst();
                    double[] input = value(source), result = new double[count];
                    long[] from = dimensions(shape(source)), to = dimensions(shape(output));
                    for (int i = 0; i < count; i++) {
                        long[] out = coordinates(i, to), in = new long[from.length];
                        for (int axis = 0; axis < axes.size(); axis++) in[axes.get(axis)] = out[axis];
                        int index = 0;
                        for (int axis = 0; axis < from.length; axis++) index = Math.toIntExact(index * from[axis] + in[axis]);
                        result[i] = input[index];
                    }
                    yield result;
                }
                default -> throw new AssertionError("Unsupported graph formula operation: " + operation);
            };
        }

        private double[] unary(GraphNode node, DoubleUnaryOperator formula) {
            double[] input = value(node.inputs().getFirst()), result = new double[count(node.outputs().getFirst())];
            for (int i = 0; i < result.length; i++) result[i] = formula.applyAsDouble(input[i]);
            return result;
        }

        private double[] binary(GraphNode node, DoubleBinaryOperator formula) {
            ValueId left = node.inputs().get(0), right = node.inputs().get(1), output = node.outputs().getFirst();
            double[] a = value(left), b = value(right), result = new double[count(output)];
            for (int i = 0; i < result.length; i++) {
                result[i] = formula.applyAsDouble(a[project(i, shape(output), shape(left))], b[project(i, shape(output), shape(right))]);
            }
            return result;
        }
    }

    private static Frame region(GraphRegion region, IntFunction<double[]> actuals, GraphScanActivity activity, boolean[] presence) {
        return new Frame(region.graph(), id -> {
            int position = region.graph().inputs().indexOf(id);
            return position < 0 ? null : actuals.apply(position);
        }, activity, presence);
    }

    private static boolean active(GraphScanActivity activity, List<Integer> scope, boolean[] presence) {
        for (int root : scope) if (root == activity.channelCount() ? activity.emissionSeed() : presence[root]) return true;
        return false;
    }

    private static int size(Shape shape) {
        if (!shape.isFullyStatic()) throw new AssertionError("Only static shapes are interpreted: " + shape);
        return Math.toIntExact(shape.elementCount());
    }

    private static long[] dimensions(Shape shape) {
        if (!shape.isFullyStatic()) throw new AssertionError("Only static shapes are interpreted: " + shape);
        return shape.toLongArray();
    }

    private static int project(int index, Shape expanded, Shape original) {
        long[] coordinates = coordinates(index, dimensions(expanded)), dimensions = dimensions(original);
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

    private static double number(ScalarValue scalar) {
        return switch (scalar.dataType()) {
            case FLOAT64 -> scalar.float64Value();
            case FLOAT32 -> scalar.float32Value();
            case INT32 -> scalar.int32Value();
            case INT64 -> scalar.int64Value();
            case BOOL -> scalar.booleanValue() ? 1 : 0;
            default -> throw new AssertionError("Low-precision constants are outside the formula interpreter");
        };
    }
}
