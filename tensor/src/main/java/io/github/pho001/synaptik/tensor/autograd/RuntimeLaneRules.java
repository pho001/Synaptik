package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.LinearOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ReductionOperation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayDeque;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.function.IntFunction;
import java.util.function.IntUnaryOperator;

import static io.github.pho001.synaptik.tensor.autograd.RuntimeAdjointGraph.*;

/** Derivatives over runtime-ranked pointwise lanes and matrix contractions. */
final class RuntimeLaneRules {
    private RuntimeLaneRules() {}

    static List<Tensor> jacobian(Tensor target, List<Tensor> differentiated, IdentityHashMap<Tensor, Tensor> actuals,
                                 IntUnaryOperator outputRank, IntFunction<Shape> runtimeShape) {
        var reduction = laneReduction(target);
        var sum = reduction != null && reduction.kind() == Operation.ReduceKind.SUM ? reduction : null;
        var values = sum == null ? target : sum.operand();
        var closure = pointwiseInputs(values, actuals.keySet());
        if (closure == null)
            return RuntimeAdjointGraph.jacobian(target, differentiated, actuals, outputRank, runtimeShape);
        var matrix = closure.matrix();
        var chain = matrix != null && values != matrix;
        var evaluated = TensorExpressions.substitute(chain ? List.of(values, target, matrix) : List.of(values, target), actuals);
        var actualTarget = evaluated.getFirst();
        var targetShape = shape(actualTarget);
        var targetDims = dimensions(actualTarget);
        var reduced = evaluated.get(1);
        var reducedDims = sum == null ? targetDims : dimensions(reduced);
        boolean scalarSum = sum != null && shape(reduced).equals(Shape.scalar());
        var flatTarget = runtimeShape.apply(1);
        var flatTargetDims = targetDims.prod().expandDims(0);
        var used = closure.formals();
        var flatFormals = new IdentityHashMap<Tensor, Tensor>();
        var flatActuals = new IdentityHashMap<Tensor, Tensor>();
        for (var formal : actuals.keySet()) {
            if (!used.contains(formal)) continue;
            var flat = Tensor.input(formal.descriptor().withShape(flatTarget));
            flatFormals.put(formal, flat);
            var actual = actuals.get(formal);
            flatActuals.put(flat, reshape(broadcast(actual, targetDims, targetShape), flatTargetDims, flatTarget));
        }
        var actualMatrix = chain ? evaluated.getLast() : actualTarget;
        Tensor matrixFormal = null;
        if (chain) {
            matrixFormal = Tensor.input(matrix.descriptor().withShape(flatTarget));
            flatFormals.put(matrix, matrixFormal);
            flatActuals.put(matrixFormal, reshape(broadcast(actualMatrix, targetDims, targetShape), flatTargetDims, flatTarget));
        }
        var local = matrix != null && !chain ? Map.<Tensor, Tensor>of()
                : pointwisePartials(values, flatFormals, flatTarget, flatTargetDims);
        Tensor outputCount = null, outputOffsets = null;
        if (sum != null && !scalarSum) {
            outputCount = reducedDims.prod();
            outputOffsets = groupOffsets(sum, reduced, outputCount, actualTarget, targetDims, flatTargetDims, flatTarget, actuals, runtimeShape);
        }
        var weights = chain ? local.get(matrixFormal) : null;
        Tensor[] result;
        if (matrix != null && (!chain || weights != null)) {
            Tensor matrixLanes = null;
            var matrixDims = chain ? dimensions(actualMatrix) : targetDims;
            if (chain) {
                weights = TensorExpressions.substitute(List.of(weights), flatActuals).getFirst();
                if (used.stream().anyMatch(formal -> !shape(formal).equals(Shape.scalar()))) {
                    var size = matrixDims.prod().expandDims(0);
                    var flat = runtimeShape.apply(1);
                    var indices = iota(size, flat);
                    matrixLanes = broadcastLanes(actualMatrix, matrixDims, indices, targetDims, targetShape, flatTargetDims, flatTarget);
                    if (scalarSum) {
                        // Reduce the pointwise cotangent to the matrix product's lanes before its VJP.
                        var zero = ScalarValue.zero(weights.descriptor().dataType());
                        weights = full(size, flat, zero).scatterNd(matrixLanes.expandDims(1), weights, ScatterReduction.ADD);
                    }
                }
            }
            var operands = matrix.provenance().orElseThrow().producer().inputs();
            result = matmul(reduced, reducedDims, actualTarget, targetDims, matrixDims, matrixLanes,
                    outputOffsets, weights, operands, differentiated, actuals, scalarSum, outputRank, runtimeShape);
        } else {
            result = new Tensor[differentiated.size()];
        }
        for (int i = 0; i < result.length; i++) {
            var formal = flatFormals.get(differentiated.get(i));
            var partial = formal == null ? null : local.get(formal);
            if (partial == null && result[i] != null) continue;
            var actual = actuals.get(differentiated.get(i));
            var inputDims = dimensions(actual);
            var combinedDims = scalarSum ? inputDims : Tensor.concat(0, reducedDims, inputDims);
            var output = resultShape(outputRank.applyAsInt(i), shape(actual), shape(reduced), runtimeShape);
            var zero = ScalarValue.zero(actual.descriptor().dataType());
            if (partial == null) {
                result[i] = full(combinedDims, output, zero);
                continue;
            }
            partial = TensorExpressions.substitute(List.of(partial), flatActuals).getFirst();
            var inputCount = inputDims.prod();
            var inputSize = inputCount.expandDims(0);
            var flatInput = runtimeShape.apply(1);
            var inputIndex = iota(inputSize, flatInput);
            var mapped = broadcastLanes(actual, inputDims, inputIndex, targetDims, targetShape, flatTargetDims, flatTarget);
            Tensor derivative;
            if (scalarSum) {
                derivative = full(inputSize, flatInput, zero).scatterNd(mapped.expandDims(1), partial, ScatterReduction.ADD);
            } else if (sum != null) {
                var indices = outputOffsets.mul(inputCount).add(mapped);
                var length = outputCount.mul(inputCount).expandDims(0);
                derivative = full(length, runtimeShape.apply(1), zero)
                        .scatterNd(indices.expandDims(1), partial, ScatterReduction.ADD);
            } else {
                var sameLane = mapped.expandDims(1).equalTo(inputIndex.expandDims(0));
                derivative = Tensor.where(sameLane, partial.expandDims(1), Tensor.scalar(zero));
            }
            var direct = reshape(derivative, combinedDims, output);
            result[i] = result[i] == null ? direct : result[i].add(direct);
        }
        return List.of(result);
    }

    private static Map<Tensor, Tensor> pointwisePartials(Tensor values, IdentityHashMap<Tensor, Tensor> formals,
                                                       Shape flat, Tensor flatDims) {
        var expanded = evaluateRegion(order(List.of(values), formals.keySet()), formals).get(values);
        if (shape(expanded).equals(Shape.scalar())) return Map.of();
        var seed = full(flatDims, flat, ScalarValue.one(expanded.descriptor().dataType()));
        return Autograd.vjp(expanded, seed).asMap();
    }

    private static Tensor broadcastLanes(Tensor input, Tensor inputDims, Tensor indices,
                                         Tensor targetDims, Shape target, Tensor flatDims, Shape flat) {
        var lanes = reshape(indices, inputDims, shape(input));
        return reshape(broadcast(lanes, targetDims, target), flatDims, flat);
    }

    private static Tensor groupOffsets(LaneReduction sum, Tensor reduced, Tensor count, Tensor target, Tensor targetDims, Tensor flatDims,
                                       Shape flat, IdentityHashMap<Tensor, Tensor> actuals, IntFunction<Shape> runtimeShape) {
        var kept = sum.keepDimensions() ? reduced : sum.keep(target, actuals, runtimeShape);
        var rows = iota(count.expandDims(0), runtimeShape.apply(1));
        var groups = reshape(rows, dimensions(kept), shape(kept));
        return reshape(broadcast(groups, targetDims, shape(target)), flatDims, flat);
    }

    private static Tensor[] matmul(Tensor reduced, Tensor reducedDims, Tensor target, Tensor targetDims,
                                   Tensor matrixDims, Tensor matrixLanes, Tensor outputRows, Tensor weights,
                                   List<Tensor> operands, List<Tensor> differentiated,
                                       IdentityHashMap<Tensor, Tensor> actuals, boolean scalarSum,
                                       IntUnaryOperator outputRank, IntFunction<Shape> runtimeShape) {
        var one = ScalarValue.int64(1);
        var left = matrix(actuals.get(operands.getFirst()), false);
        var right = matrix(actuals.get(operands.getLast()), true);
        var batchRank = left.batchRank().maximum(right.batchRank());
        var batchDims = prefix(matrixDims, batchRank, runtimeShape);
        var batches = batchDims.prod();
        Tensor aLane = null, bLane = null, row = null, count = null;
        if (!scalarSum) {
            // Each contracted coordinate contributes one coefficient to each operand's Jacobian.
            var contracted = left.columns();
            var columns = right.columns();
            var targetCount = targetDims.prod();
            var terms = iota(targetCount.mul(contracted).expandDims(0), runtimeShape.apply(1));
            var outputLane = divide(terms, contracted.maximum(one));
            var k = terms.sub(outputLane.mul(contracted));
            var productLane = matrixLanes == null ? outputLane : matrixLanes.gather(outputLane, 0);
            var rowGroup = divide(productLane, columns.maximum(one));
            var j = productLane.sub(rowGroup.mul(columns));
            var batch = divide(rowGroup, left.rows().maximum(one));
            aLane = rowGroup.mul(contracted).add(k);
            bLane = batch.mul(contracted).add(k).mul(columns).add(j);
            row = outputRows == null ? outputLane : outputRows.gather(outputLane, 0);
            count = reduced == target ? targetCount : reducedDims.prod();
            if (weights != null) weights = weights.gather(outputLane, 0);
        } else if (weights != null) {
            weights = reshape(weights, Tensor.stack(0, batches, left.rows(), right.columns()), runtimeShape.apply(3));
        }
        var result = new Tensor[differentiated.size()];
        for (int i = 0; i < result.length; i++) {
            boolean da = operands.getFirst() == differentiated.get(i), db = operands.getLast() == differentiated.get(i);
            if (!da && !db) continue;
            var actual = actuals.get(differentiated.get(i));
            var inputDims = dimensions(actual);
            var combinedDims = scalarSum ? inputDims : Tensor.concat(0, reducedDims, inputDims);
            var output = resultShape(outputRank.applyAsInt(i), shape(actual), shape(reduced), runtimeShape);
            var zero = ScalarValue.zero(actual.descriptor().dataType());
            var inputCount = inputDims.prod();
            var size = (scalarSum ? inputCount : count.mul(inputCount)).expandDims(0);
            var partial = full(size, runtimeShape.apply(1), zero);
            var base = scalarSum ? null : row.mul(inputCount);
            if (da) partial = matmulUpdates(partial, left, right, true, aLane, bLane, base, weights, batchDims, batches, runtimeShape);
            if (db) partial = matmulUpdates(partial, right, left, false, bLane, aLane, base, weights, batchDims, batches, runtimeShape);
            result[i] = reshape(partial, combinedDims, output);
        }
        return result;
    }

    private static Tensor matmulUpdates(Tensor accumulator, Matrix input, Matrix coefficient, boolean left,
                                        Tensor addresses, Tensor coefficients, Tensor rowOffset, Tensor weights, Tensor batchDims,
                                        Tensor batches, IntFunction<Shape> runtimeShape) {
        var indices = input.indices(batchDims, batches, runtimeShape);
        var values = coefficient.expand(coefficient.value(), batchDims, batches, runtimeShape);
        if (rowOffset != null) {
            indices = rowOffset.add(indices.gather(addresses, 0));
            values = values.gather(coefficients, 0);
            if (weights != null) values = values.mul(weights);
        } else {
            // Summing the whole product factors out its free row or column before
            // broadcasting; no (batch, row, column, contract) update tensor is needed.
            var shape = runtimeShape.apply(3);
            var matrixDims = Tensor.stack(0, batches, coefficient.rows(), coefficient.columns());
            var blocks = reshape(values, matrixDims, shape);
            Tensor derivative;
            if (weights == null) {
                int axis = left ? 2 : 1;
                var sums = blocks.sum(new int[]{axis}, false).expandDims(left ? 1 : 2);
                var expandedDims = Tensor.stack(0, batches, input.rows(), input.columns());
                derivative = broadcast(sums, expandedDims, runtimeShape.apply(3));
            } else {
                var transposed = blocks.permute(0, 2, 1);
                derivative = left ? weights.matmul(transposed) : transposed.matmul(weights);
            }
            values = reshape(derivative, batches.mul(input.rows()).mul(input.columns()).expandDims(0), runtimeShape.apply(1));
        }
        return accumulator.scatterNd(indices.expandDims(1), values.cast(accumulator.descriptor().dataType()), ScatterReduction.ADD);
    }

    record Matrix(Tensor value, Tensor dims, Tensor rows, Tensor columns, Tensor batchRank) {
        Tensor expand(Tensor lanes, Tensor batchDims, Tensor batches, IntFunction<Shape> runtimeShape) {
            var tail = Tensor.stack(0, rows, columns);
            var ownDims = Tensor.concat(0, prefix(dims, batchRank, runtimeShape), tail);
            var targetDims = Tensor.concat(0, batchDims, tail);
            var own = reshape(lanes, ownDims, Shape.unranked());
            var expanded = broadcast(own, targetDims, Shape.unranked());
            return reshape(expanded, batches.mul(rows).mul(columns).expandDims(0), runtimeShape.apply(1));
        }

        Tensor indices(Tensor batchDims, Tensor batches, IntFunction<Shape> runtimeShape) {
            return expand(iota(dims.prod().expandDims(0), runtimeShape.apply(1)), batchDims, batches, runtimeShape);
        }
    }

    static Matrix matrix(Tensor input, boolean right) {
        var dims = dimensions(input);
        var rank = extent(dims);
        var one = Tensor.scalar(ScalarValue.int64(1));
        var padded = Tensor.concat(0, Tensor.full(Shape.of(2), ScalarValue.int64(1)), dims);
        var penultimate = padded.gather(rank, 0);
        var last = padded.gather(rank.add(one), 0);
        var vector = right ? rank.equalTo(one) : null;
        var rows = right ? Tensor.where(vector, last, penultimate) : penultimate;
        var columns = right ? Tensor.where(vector, one, last) : last;
        return new Matrix(input, dims, rows, columns, rank.sub(ScalarValue.int64(2)).maximum(ScalarValue.int64(0)));
    }

    static Tensor divide(Tensor numerator, Tensor divisor) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(numerator, divisor)).output(0);
    }

    static Tensor prefix(Tensor dims, Tensor size, IntFunction<Shape> runtimeShape) {
        return dims.gather(iota(size.expandDims(0), runtimeShape.apply(1)), 0);
    }

    static LaneReduction laneReduction(Tensor target) {
        var producer = target.provenance().map(p -> p.producer()).orElse(null);
        if (producer == null) return null;
        var inputs = producer.inputs();
        return switch (producer.operation()) {
            case Operation.Sum s ->
                    new LaneReduction(inputs.getFirst(), s.axes(), null, s.keepDimensions(), false, Operation.ReduceKind.SUM);
            case ReductionOperation.Mean m ->
                    new LaneReduction(inputs.getFirst(), m.axes(), null, m.keepDimensions(), false, Operation.ReduceKind.MEAN);
            case ReductionOperation.Min m ->
                    new LaneReduction(inputs.getFirst(), m.axes(), null, m.keepDimensions(), false, Operation.ReduceKind.MIN);
            case ReductionOperation.Max m ->
                    new LaneReduction(inputs.getFirst(), m.axes(), null, m.keepDimensions(), false, Operation.ReduceKind.MAX);
            case ReductionOperation.Prod p ->
                    new LaneReduction(inputs.getFirst(), p.axes(), null, p.keepDimensions(), false, Operation.ReduceKind.PROD);
            case ReductionOperation.L1Norm n ->
                    new LaneReduction(inputs.getFirst(), n.axes(), null, n.keepDimensions(), false, Operation.ReduceKind.L1);
            case ReductionOperation.L2Norm n ->
                    new LaneReduction(inputs.getFirst(), n.axes(), null, n.keepDimensions(), false, Operation.ReduceKind.L2);
            case ReductionOperation.LogSumExp r ->
                    new LaneReduction(inputs.getFirst(), r.axes(), null, r.keepDimensions(), false, Operation.ReduceKind.LOG_SUM_EXP);
            case ReductionOperation.Reduce r ->
                    new LaneReduction(inputs.getFirst(), r.axes(), null, r.keepDimensions(), false, r.kind());
            case Operation.ReduceWithAxes r ->
                    new LaneReduction(inputs.getFirst(), null, inputs.get(1), r.keepDimensions(), r.noopWithEmptyAxes(), r.kind());
            case Operation.SumWithAxes s ->
                    new LaneReduction(inputs.getFirst(), null, inputs.get(1), s.keepDimensions(), s.noopWithEmptyAxes(), Operation.ReduceKind.SUM);
            default -> null;
        };
    }

    record LaneReduction(Tensor operand, List<Integer> fixedAxes, Tensor axes, boolean keepDimensions,
                         boolean noopWithEmptyAxes, Operation.ReduceKind kind) {
        boolean extrema() { return kind == Operation.ReduceKind.MIN || kind == Operation.ReduceKind.MAX; }

        Tensor keep(Tensor input, IdentityHashMap<Tensor, Tensor> actuals, IntFunction<Shape> runtimeShape) {
            var actualAxes = axes == null ? null : TensorExpressions.substitute(List.of(axes), actuals).getFirst();
            int rank = shape(input).isRanked() ? shape(input).rank() : -1;
            return reduce(input, actualAxes, kind, true, runtimeShape.apply(rank));
        }

        Tensor reduce(Tensor input, Tensor actualAxes, Operation.ReduceKind law, boolean keep, Shape result) {
            return axes == null
                    ? new TensorProducer(new ReductionOperation.Reduce(fixedAxes, law, keep), List.of(input)).output(0)
                    : RuntimeShapeOps.reduce(input, actualAxes, law, keep, noopWithEmptyAxes, result);
        }
    }

    private record PointwiseClosure(Set<Tensor> formals, Tensor matrix) {}

    private static PointwiseClosure pointwiseInputs(Tensor root, Set<Tensor> formals) {
        var used = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        var seen = Collections.newSetFromMap(new IdentityHashMap<Tensor, Boolean>());
        var work = new ArrayDeque<Tensor>();
        Tensor matrix = null;
        work.push(root);
        while (!work.isEmpty()) {
            var current = work.pop();
            if (!seen.add(current)) continue;
            if (formals.contains(current)) {
                used.add(current);
                continue;
            }
            var producer = current.provenance().orElseThrow().producer();
            var operation = producer.operation();
            if (operation instanceof LinearOperation.Matmul) {
                if (matrix != null || !producer.inputs().stream().allMatch(formals::contains)) return null;
                matrix = current;
                continue;
            }
            if (!(pointwise(operation) || operation instanceof Operation.Full && shape(current).equals(Shape.scalar())))
                return null;
            producer.inputs().forEach(work::push);
        }
        return new PointwiseClosure(used, matrix);
    }

    static Shape resultShape(int declared, Shape input, Shape target, IntFunction<Shape> runtimeShape) {
        if (!input.isRanked() || !target.isRanked()) return runtimeShape.apply(declared);
        if (target.rank() == 0) return input;
        if (input.rank() == 0) return target;
        var dimensions = new Dimension[target.rank() + input.rank()];
        for (int axis = 0; axis < target.rank(); axis++) dimensions[axis] = target.dimension(axis);
        for (int axis = 0; axis < input.rank(); axis++) dimensions[target.rank() + axis] = input.dimension(axis);
        return Shape.ofDimensions(dimensions);
    }

    static Tensor broadcast(Tensor input, Tensor sizes, Shape target) {
        if (target.isRanked() && shape(input).equals(target)) return input;
        return new TensorProducer(new Operation.ExpandFromShape(target), List.of(input, sizes)).output(0);
    }

    static Tensor reshape(Tensor input, Tensor sizes, Shape target) {
        return RuntimeShapeOps.reshape(input, sizes, true, target);
    }

    static Tensor full(Tensor sizes, Shape target, ScalarValue value) {
        return RuntimeShapeOps.full(sizes, value, target);
    }

    static Tensor iota(Tensor size, Shape target) {
        return new TensorProducer(new Operation.IotaFromSize(target), List.of(size)).output(0);
    }

    static Tensor dimensions(Tensor input) { return RuntimeShapeOps.shape(input); }

    private static Tensor extent(Tensor vector) {
        var fixed = shape(vector).dimension(0).staticSize();
        return fixed.isPresent() ? integer(fixed.getAsLong()) : RuntimeShapeOps.shape(vector).squeeze(0);
    }

    static boolean pointwise(Operation operation) {
        return operation instanceof ElementwiseOperation || operation instanceof IndexOperation.Contiguous
                || operation instanceof Operation.Add || operation instanceof Operation.Sub || operation instanceof Operation.Mul
                || operation instanceof Operation.Div || operation instanceof Operation.Neg || operation instanceof Operation.Reciprocal
                || operation instanceof Operation.Exp || operation instanceof Operation.Log || operation instanceof Operation.Sqrt
                || operation instanceof Operation.Cast;
    }

    static Shape shape(Tensor tensor) { return tensor.descriptor().shape(); }
}
