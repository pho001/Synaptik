package io.github.pho001.synaptik.tensor.autograd;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.SliceSpec;
import io.github.pho001.synaptik.tensor.ops.CreationOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeControlOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.ops.TransformOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Index and logical movement derivatives composed only from ordinary forward operations. */
final class IndexVjpRules {
    private IndexVjpRules() {}

    /** Slice is rank preserving. Transpose its actual selected addresses without a graph-wide lane pass. */
    static List<Tensor> runtimeSlice(Operation operation, List<Tensor> inputs, Tensor gradient) {
        var input = inputs.getFirst();
        var shape = input.descriptor().shape();
        var extents = RuntimeShapeOps.shape(input);
        var count = extents.prod();
        var ordinals = RuntimeShapeOps.iota(count);
        var operands = new ArrayList<>(inputs);
        operands.set(0, RuntimeShapeOps.reshape(ordinals, extents, true, shape));
        var selected = new TensorProducer(operation, operands).output(0);
        var indices = RuntimeShapeOps.flatten(selected, 0).squeeze(0);
        var updates = RuntimeShapeOps.flatten(gradient, 0).squeeze(0);
        var scratch = RuntimeShapeOps.full(count.expandDims(0), ScalarValue.zero(gradient.descriptor().dataType()),
                ordinals.descriptor().shape());
        var result = scratch.scatterNd(indices.expandDims(1), updates, ScatterReduction.ADD);
        var contributions = new Tensor[inputs.size()];
        contributions[0] = RuntimeShapeOps.reshape(result, extents, true, shape);
        return Arrays.asList(contributions);
    }

    static List<Tensor> apply(IndexOperation operation, List<Tensor> inputs, List<Tensor> outputs,
            int outputIndex, Tensor gradient) {
        Tensor output = outputs.get(outputIndex);
        Tensor input = inputs.isEmpty() ? null : inputs.getFirst();
        return switch (operation) {
            case IndexOperation.Iota ignored -> List.of();
            case IndexOperation.DescriptorRange ignored -> Arrays.asList(null, null);
            case IndexOperation.ShapeOf ignored -> Arrays.asList((Tensor) null);
            case IndexOperation.NarrowIntegerCast ignored -> Arrays.asList((Tensor) null);
            case IndexOperation.EncodedCast ignored -> Arrays.asList((Tensor) null);
            case IndexOperation.LogicalBitCast ignored -> Arrays.asList((Tensor) null);
            case IndexOperation.UnsignedBinary _ -> Arrays.asList(null, null);
            case IndexOperation.TupleWidth ignored -> Arrays.asList((Tensor) null);
            case IndexOperation.ExpandChecked ignored -> Arrays.asList(gradient.sumToShape(input.descriptor().shape()), null);
            case IndexOperation.ReshapeChecked ignored -> List.of(gradient.reshape(input.descriptor().shape()));
            case IndexOperation.Contiguous ignored -> List.of(gradient);
            case IndexOperation.Permute p -> List.of(gradient.permute(inversePermutation(p)));
            case IndexOperation.Slice p -> List.of(sliceAdjoint(input, gradient, p.slice()));
            case IndexOperation.Crop p -> List.of(zero(input).sliceUpdate(gradient, p.prefixShape()));
            case IndexOperation.SliceUpdate p -> List.of(
                    TransformOps.sliceUpdate(gradient, zero(inputs.get(1)), p.slice()),
                    TransformOps.slice(gradient, p.slice()));
            case IndexOperation.PrefixUpdate p -> List.of(
                    gradient.sliceUpdate(zero(inputs.get(1)), p.prefixShape()),
                    gradient.cropToShape(inputs.get(1).descriptor().shape(), p.prefixShape()));
            case IndexOperation.Select p -> {
                Shape shape = input.descriptor().shape();
                int axis = shape.normalizeAxis(p.axis());
                long index = IndexInference.normalizeSelectIndex(shape.dimension(axis), axis, p.index());
                Dimension[] prefix = new Dimension[shape.rank()];
                for (int i = 0; i < prefix.length; i++) prefix[i] = new StaticDimension(i == axis ? index : 0);
                yield List.of(zero(input).sliceUpdate(gradient.expandDims(axis), Shape.ofDimensions(prefix)));
            }
            case IndexOperation.Pad p -> List.of(gradient.cropToShape(input.descriptor().shape(), Shape.of(longs(p.before()))));
            case IndexOperation.BoundaryPad p -> padDerivative(input, gradient, p);
            case IndexOperation.ReverseSequence p ->
                    Arrays.asList(new TensorProducer(p, List.of(gradient, inputs.get(1))).output(0), null);
            case IndexOperation.Tile p -> {
                Shape shape = input.descriptor().shape();
                if (shape.rank() == 0) yield List.of(gradient);
                if (p.repeats().contains(0L)) yield List.of(zero(input));
                Dimension[] interleaved = new Dimension[Math.multiplyExact(shape.rank(), 2)];
                int[] repeatAxes = new int[shape.rank()];
                for (int i = 0; i < shape.rank(); i++) {
                    interleaved[2 * i] = new StaticDimension(p.repeats().get(i));
                    interleaved[2 * i + 1] = shape.dimension(i);
                    repeatAxes[i] = 2 * i;
                }
                yield List.of(gradient.reshape(Shape.ofDimensions(interleaved)).sum(repeatAxes, false).reshape(shape));
            }
            case IndexOperation.Concat p -> {
                int axis = input.descriptor().shape().normalizeAxis(p.axis());
                var contributions = new ArrayList<Tensor>(inputs.size());
                Dimension offset = new StaticDimension(0);
                for (Tensor value : inputs) {
                    Shape shape = value.descriptor().shape();
                    Dimension[] prefix = new Dimension[shape.rank()];
                    for (int i = 0; i < prefix.length; i++) prefix[i] = i == axis ? offset : new StaticDimension(0);
                    contributions.add(gradient.cropToShape(shape, Shape.ofDimensions(prefix)));
                    offset = DimensionExpressions.add(offset, shape.dimension(axis));
                }
                yield List.copyOf(contributions);
            }
            case IndexOperation.Stack p -> {
                int rank = input.descriptor().shape().rank();
                int axis = p.axis() < 0 ? p.axis() + rank + 1 : p.axis();
                var contributions = new ArrayList<Tensor>(inputs.size());
                for (int i = 0; i < inputs.size(); i++) contributions.add(gradient.select(axis, i));
                yield List.copyOf(contributions);
            }
            case IndexOperation.Gather p -> Arrays.asList(zero(input).contiguous().scatterAdd(inputs.get(1), gradient, p.axis()), null);
            case IndexOperation.GatherElements p -> Arrays.asList(zero(input).scatterElements(inputs.get(1), gradient, p.axis(), ScatterReduction.ADD), null);
            case IndexOperation.GatherNd p -> Arrays.asList(zero(input).scatterNd(inputs.get(1), gradient, ScatterReduction.ADD, p.batchDimensions()), null);
            case IndexOperation.ScatterAdd p -> Arrays.asList(gradient, null, gradient.gather(inputs.get(1), p.axis()));
            case IndexOperation.ScatterElements p -> scatter(output, gradient, input, inputs.get(2), new ElementsGeometry(inputs.get(1), p.axis()), p.reduction());
            case IndexOperation.ScatterNd p -> scatter(output, gradient, input, inputs.get(2), new NdGeometry(inputs.get(1), p.batchDimensions()), p.reduction());
            case IndexOperation.OneHot ignored -> Arrays.asList((Tensor) null);
        };
    }

    static int[] inversePermutation(IndexOperation.Permute permutation) {
        var axes = permutation.axes();
        int rank = axes.size();
        // The unranked reverse-all-axes form is its own inverse.
        if (rank == 1 && axes.getFirst() == Integer.MIN_VALUE) return new int[]{Integer.MIN_VALUE};
        var inverse = new int[rank];
        for (int i = 0; i < rank; i++) {
            int axis = axes.get(i);
            inverse[axis < 0 ? rank + axis : axis] = i;
        }
        return inverse;
    }

    private static Tensor sliceAdjoint(Tensor input, Tensor gradient, SliceSpec slice) {
        var shape = input.descriptor().shape();
        var seed = gradient;
        var before = new Long[shape.rank()];
        var after = new Long[shape.rank()];
        Arrays.fill(before, 0L);
        Arrays.fill(after, 0L);
        boolean padding = false;
        for (int i = 0; i < slice.axes().size(); i++) {
            int axis = slice.axes().get(i);
            long step = slice.steps().get(i);
            if ((step != 1 && step != -1) || !(shape.dimension(axis) instanceof StaticDimension size))
                return TransformOps.sliceUpdate(zero(input), seed, slice);
            long length = slice.lengths().get(i);
            if (length == 0) return zero(input);
            long start = slice.starts().get(i);
            if (step < 0) {
                start -= length - 1;
                if (length > 1) gradient = gradient.sliceAxis(axis, Long.MAX_VALUE, Long.MIN_VALUE, -1);
            }
            before[axis] = start;
            after[axis] = size.size() - start - length;
            padding |= before[axis] != 0 || after[axis] != 0;
        }
        if (!padding) return gradient;
        var pad = new IndexOperation.BoundaryPad(List.of(before), List.of(after), IndexOperation.PadMode.CONSTANT);
        return new TensorProducer(pad, List.of(gradient, Tensor.scalar(ScalarValue.zero(input.descriptor().dataType())))).output(0);
    }

    private static List<Tensor> padDerivative(Tensor data, Tensor gradient, IndexOperation.BoundaryPad pad) {
        var shape = data.descriptor().shape();
        if (pad.mode() == IndexOperation.PadMode.CONSTANT) {
            var inverse = new IndexOperation.BoundaryPad(pad.before().stream().map(Math::negateExact).toList(),
                    pad.after().stream().map(Math::negateExact).toList(), pad.mode());
            var dataGradient = new TensorProducer(inverse, List.of(gradient,
                    Tensor.scalar(ScalarValue.zero(gradient.descriptor().dataType())))).output(0);
            var original = Tensor.full(shape, ScalarValue.bool(true));
            var core = new TensorProducer(pad, List.of(original, Tensor.scalar(ScalarValue.bool(false)))).output(0);
            return List.of(dataGradient, Tensor.where(core, zero(gradient), gradient).sum());
        }
        Tensor source = gradient;
        for (int axis = shape.rank() - 1; axis >= 0; axis--) {
            long before = pad.before().get(axis), after = pad.after().get(axis);
            if (before == 0 && after == 0) continue;
            var lane = Tensor.iota(Shape.ofDimensions(shape.dimension(axis)), 0, DataType.INT64);
            var address = new TensorProducer(new IndexOperation.BoundaryPad(List.of(before), List.of(after), pad.mode()),
                    List.of(lane)).output(0);
            var dims = source.descriptor().shape().dimensions().toArray(Dimension[]::new);
            dims[axis] = shape.dimension(axis);
            var base = Tensor.full(Shape.ofDimensions(dims), ScalarValue.zero(source.descriptor().dataType()));
            source = base.scatterAdd(address, source, axis);
        }
        return List.of(source);
    }

    private static List<Tensor> scatter(Tensor output, Tensor gradient, Tensor data, Tensor updates, Geometry geometry, ScatterReduction reduction) {
        return switch (reduction) {
            case NONE -> Arrays.asList(geometry.scatter(gradient, zero(updates), reduction), null,
                    alignUpdate(geometry.gather(gradient), updates.descriptor().shape()));
            case ADD -> Arrays.asList(gradient, null, alignUpdate(geometry.gather(gradient), updates.descriptor().shape()));
            case MUL -> multiplication(data, updates, gradient, geometry);
            case MIN, MAX -> extrema(output, data, updates, gradient, geometry);
        };
    }

    private static List<Tensor> multiplication(Tensor data, Tensor updates, Tensor gradient, Geometry geometry) {
        Shape updateShape = updates.descriptor().shape();
        Tensor gradientAtUpdate = geometry.gather(gradient);
        updates = alignUpdate(updates, gradientAtUpdate.descriptor().shape());
        var isZero = updates.equalTo(zero(updates));
        var safeUpdates = Tensor.where(isZero, one(updates), updates);
        var countType = ExtendedReductionVjpRules.countType(updateShape, false);
        var updateZeroCount = geometry.scatter(zero(data).cast(countType), isZero.cast(countType), ScatterReduction.ADD);
        var unitBase = one(data);
        var updateSafeProduct = geometry.scatter(unitBase, safeUpdates, ScatterReduction.MUL);
        var allUpdateProduct = geometry.scatter(unitBase, updates, ScatterReduction.MUL);
        var factors = new ProductFactors(geometry.gather(updateSafeProduct), safeUpdates, geometry.gather(updateZeroCount), isZero);
        var updatesGradient = factors.pullback(gradientAtUpdate, geometry.gather(data));
        return Arrays.asList(gradient.mul(allUpdateProduct), null, reshapeIfNeeded(updatesGradient, updateShape));
    }

    record ProductFactors(Tensor nonzeroProduct, Tensor safeDivisor, Tensor zeroCount, Tensor isZero) {
        Tensor pullback(Tensor gradient, Tensor data) {
            var countType = zeroCount.descriptor().dataType();
            var noZero = zeroCount.equalTo(Tensor.scalar(ScalarValue.zero(countType)));
            var soleZero = zeroCount.equalTo(Tensor.scalar(ScalarValue.one(countType))).logicalAnd(isZero);
            var weighted = gradient.mul(data);
            var ordinary = weighted.mul(nonzeroProduct.div(safeDivisor));
            return Tensor.where(noZero, ordinary,
                    Tensor.where(soleZero, weighted.mul(nonzeroProduct), Tensor.scalar(ScalarValue.zero(gradient.descriptor().dataType()))));
        }
    }

    private static List<Tensor> extrema(Tensor output, Tensor data, Tensor updates, Tensor gradient, Geometry geometry) {
        Shape updateShape = updates.descriptor().shape();
        Tensor outputAtUpdate = geometry.gather(output);
        updates = alignUpdate(updates, outputAtUpdate.descriptor().shape());
        Tensor zeroData = zero(data), zeroUpdates = zero(updates);
        Tensor baseMatches = data.equalTo(output);
        Tensor updateMatches = updates.equalTo(outputAtUpdate);
        var countType = ExtendedReductionVjpRules.countType(updateShape, true);
        Tensor tieCount = geometry.scatter(baseMatches.cast(countType), updateMatches.cast(countType), ScatterReduction.ADD);
        Tensor shared = ExtendedReductionVjpRules.shareCotangent(gradient, tieCount);
        return Arrays.asList(Tensor.where(baseMatches, shared, zeroData), null,
                reshapeIfNeeded(Tensor.where(updateMatches, geometry.gather(shared), zeroUpdates), updateShape));
    }

    /** Retains per-axis equality even in a gradient-only graph that does not capture the forward scatter. */
    private static Tensor alignUpdate(Tensor value, Shape target) {
        Shape source = value.descriptor().shape();
        if (source.equals(target)) return value;
        var constrained = new Dimension[target.rank()];
        for (int axis = 0; axis < constrained.length; axis++) {
            Dimension a = source.dimension(axis), b = target.dimension(axis);
            constrained[axis] = a.equals(b) ? b : DimensionExpressions.add(b, DimensionExpressions.equalityCheck(a, b));
        }
        return value.reshape(Shape.ofDimensions(constrained)).reshape(target);
    }

    private static Tensor reshapeIfNeeded(Tensor value, Shape target) {
        return value.descriptor().shape().equals(target) ? value : value.reshape(target);
    }

    private sealed interface Geometry permits ElementsGeometry, NdGeometry {
        Tensor gather(Tensor value);
        Tensor scatter(Tensor base, Tensor updates, ScatterReduction reduction);
    }

    private record ElementsGeometry(Tensor indices, int axis) implements Geometry {
        public Tensor gather(Tensor value) { return value.gatherElements(indices, axis); }
        public Tensor scatter(Tensor base, Tensor updates, ScatterReduction reduction) { return base.scatterElements(indices, updates, axis, reduction); }
    }

    private record NdGeometry(Tensor indices, int batchDimensions) implements Geometry {
        public Tensor gather(Tensor value) { return gatherScatterNd(value, indices, batchDimensions); }
        public Tensor scatter(Tensor base, Tensor updates, ScatterReduction reduction) { return base.scatterNd(indices, updates, reduction, batchDimensions); }
    }

    static Tensor gatherScatterNd(Tensor value, Tensor coordinates, int batch) {
        var tuples = coordinates.descriptor().shape();
        var data = value.descriptor().shape();
        long width = tuples.isRanked() ? tuples.dimension(-1).staticSize().orElse(-1) : -1;
        if (width > 0) return value.gatherNd(coordinates, batch);
        if (width == 0 && data.isRanked()) {
            var dims = new ArrayList<>(tuples.dimensions().subList(0, tuples.rank() - 1));
            dims.addAll(data.dimensions().subList(batch, data.rank()));
            for (int axis = batch; axis < tuples.rank() - 1; axis++) value = value.expandDims(axis);
            return value.expand(Shape.ofDimensions(dims.toArray(Dimension[]::new)));
        }
        if (width == 0) return gatherWholeSlices(value, coordinates, batch);
        // GatherND cannot consume an empty tuple, although it is a valid whole-slice ScatterND
        // destination. Branch on the actual width rather than adding another axis to ranked data.
        var whole = Tensor.input(value.descriptor());
        var emptyTuples = Tensor.input(coordinates.descriptor());
        var source = Tensor.input(value.descriptor());
        var positions = Tensor.input(coordinates.descriptor());
        var empty = RuntimeShapeOps.extent(coordinates, -1).equalTo(Tensor.scalar(ScalarValue.int64(0)));
        return RuntimeControlOps.conditional(empty, List.of(value, coordinates),
                FunctionBody.recomputing(List.of(whole, emptyTuples), List.of(gatherWholeSlices(whole, emptyTuples, batch))),
                FunctionBody.recomputing(List.of(source, positions), List.of(source.gatherNd(positions, batch)))).getFirst();
    }

    private static Tensor gatherWholeSlices(Tensor value, Tensor coordinates, int batch) {
        var queryExtents = RuntimeShapeOps.shape(coordinates, batch, -1);
        var tail = RuntimeShapeOps.shape(value, batch, Integer.MAX_VALUE);
        var queryRank = RuntimeShapeOps.shape(queryExtents);
        var inserted = RuntimeShapeOps.full(queryRank, ScalarValue.int64(1));
        Tensor viewed, result;
        if (batch == 0) {
            viewed = Tensor.concat(0, inserted, tail);
            result = Tensor.concat(0, queryExtents, tail);
        } else {
            var length = Tensor.full(Shape.of(1), ScalarValue.int64(batch));
            var batchShape = Shape.of(batch);
            var dataBatch = RuntimeShapeOps.reshape(RuntimeShapeOps.shape(value, 0, batch), length, true, batchShape);
            var coordinateBatch = RuntimeShapeOps.reshape(RuntimeShapeOps.shape(coordinates, 0, batch), length, true, batchShape);
            var checked = RuntimeShapeOps.requireMatchingExtents(coordinateBatch, dataBatch);
            viewed = Tensor.concat(0, checked, inserted, tail);
            result = Tensor.concat(0, checked, queryExtents, tail);
        }
        return RuntimeLaneRules.broadcast(RuntimeShapeOps.reshape(value, viewed, true), result, Shape.unranked());
    }

    private static Tensor zero(Tensor value) { return CreationOps.zerosLike(value); }
    private static Tensor one(Tensor value) { return CreationOps.onesLike(value); }
    private static long[] longs(List<Long> values) { return values.stream().mapToLong(Long::longValue).toArray(); }
}
