package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.If;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.List;
import java.util.function.Function;

/** Channel-first region-of-interest pooling over runtime coordinate boxes. */
public final class RoiOps {
    private RoiOps() {}

    /**
     * Samples NCHW from {@code [R,4]} boxes (x1, y1, x2, y2) and {@code [R]} INT64 batch indices.
     * A zero ratio derives the lattice from each box. In max mode the reduction takes the maximum
     * of the weighted corners; average mode sums the corners and averages the resulting samples.
     */
    public static Tensor align(Tensor data, Tensor boxes, Tensor batch, long pooledH, long pooledW, float scale,
                               long ratio, boolean halfPixel, boolean max) {
        boxes = checkedBoxes(data, boxes, 4);
        if (ratio < 0) throw new IllegalArgumentException("ROI sampling ratio must be nonnegative");
        var batchShape = shape(batch);
        var rois = shape(boxes).dimension(0);
        if (type(batch) != DataType.INT64 || batchShape.rank() != 1)
            throw new IllegalArgumentException("ROI batch indices must be a rank-one INT64 tensor");
        if (!batchShape.dimension(0).equals(rois)) batch = batch.reshape(Shape.ofDimensions(rois));
        var result = resultShape(data, boxes, pooledH, pooledW);
        var work = workType(data);
        if (staticallyEmpty(data, result)) return zeros(result, type(data)).permute(0, 3, 1, 2);
        var present = imagePresent(data);
        if (ratio == 0) {
            var image = image(data);
            var y = alignAxis(boxes, 1, pooledH, scale, halfPixel, work, true);
            var x = alignAxis(boxes, 0, pooledW, scale, halfPixel, work, false);
            return cast(adaptiveAlign(image, batch, y, x, result, work, max, present), type(data)).permute(0, 3, 1, 2);
        }
        Tensor output;
        if (present == null) {
            output = fixedAlign(data, boxes, batch, pooledH, pooledW, scale, ratio, halfPixel, max);
        } else {
            // A spatial extent can specialize to zero: do not evaluate the gathers in that case.
            var operands = List.of(data, boxes, batch);
            var yes = formals(operands);
            var no = formals(operands);
            var sampled = fixedAlign(yes.get(0), yes.get(1), yes.get(2), pooledH, pooledW, scale, ratio, halfPixel, max);
            output = If.apply(present, operands, FunctionBody.recomputing(yes, List.of(sampled)),
                    FunctionBody.recomputing(no, List.of(zeros(result, work)))).getFirst();
        }
        return cast(output, type(data)).permute(0, 3, 1, 2);
    }

    /** Pools discrete, inclusive rounded regions described by {@code [R,5]} boxes (batch, x1, y1, x2, y2). */
    public static Tensor pool(Tensor data, Tensor boxes, long pooledH, long pooledW, float scale) {
        boxes = checkedBoxes(data, boxes, 5);
        var result = resultShape(data, boxes, pooledH, pooledW);
        if (staticallyEmpty(data, result)) return zeros(result, type(data)).permute(0, 3, 1, 2);
        var image = image(data);
        var work = workType(data);
        var batch = boxes.select(1, 0).cast(DataType.INT64);
        var y = poolAxis(boxes, 2, pooledH, image.height(), scale, work, true);
        var x = poolAxis(boxes, 1, pooledW, image.width(), scale, work, false);
        var count = y.size().mul(x.size());
        var present = imagePresent(data);
        var limit = bound(maxWithZero(count.max(1, 2)), present);
        var output = accumulate(limit, filled(result, work, Double.NEGATIVE_INFINITY), List.of(image.data(), batch,
                y.start(), x.start(), x.size().maximum(integer(1)), count,
                image.height().sub(integer(1)), image.width().sub(integer(1))), step -> {
            var ordinal = step.get(0);
            var previous = step.get(1);
            var width = step.get(6);
            var dy = divide(ordinal, width);
            var dx = ordinal.sub(dy.mul(width));
            var sampleY = step.get(4).add(dy).minimum(step.get(8));
            var sampleX = step.get(5).add(dx).minimum(step.get(9));
            var value = cast(gather(step.get(2), step.get(3), sampleY, sampleX, shape(step.get(7))), work);
            return Tensor.where(ordinal.lessThan(step.get(7)).expandDims(-1), previous.maximum(value), previous);
        });
        return cast(nonempty(output, count, present), type(data)).permute(0, 3, 1, 2);
    }

    private static Tensor fixedAlign(Tensor data, Tensor boxes, Tensor batch, long h, long w, float scale,
                                     long ratio, boolean halfPixel, boolean max) {
        var work = workType(data);
        var image = image(data);
        var y = alignAxis(boxes, 1, h, scale, halfPixel, work, true);
        var x = alignAxis(boxes, 0, w, scale, halfPixel, work, false);
        long samples = Math.multiplyExact(ratio, ratio);
        var lane = iota(samples);
        var grid = integer(ratio);
        var dy = divide(lane, grid);
        var dx = lane.sub(dy.mul(grid));
        var sampleY = sample(y.start(), y.size(), grid, dy, 4, work);
        var sampleX = sample(x.start(), x.size(), grid, dx, 4, work);
        var values = interpolate(image, batch, sampleY, sampleX, work, max);
        return max ? values.max(3) : values.sum(3).div(floating(work, samples));
    }

    private static Tensor adaptiveAlign(Image image, Tensor batch, Axis y, Axis x, Shape result, DataType work,
                                        boolean max, Tensor present) {
        var zero = floating(work, 0);
        var ny = y.size().ceil().maximum(zero).cast(DataType.INT64);
        var nx = x.size().ceil().maximum(zero).cast(DataType.INT64);
        var count = ny.mul(nx);
        var one = integer(1);
        var limit = bound(maxWithZero(count), present);
        var initial = filled(result, work, max ? Double.NEGATIVE_INFINITY : 0);
        // One row-major lattice point per ROI and bin each iteration. The accumulator never
        // depends on the maximum grid size, and inactive ROIs neither dilute nor win the reduction.
        var output = accumulate(limit, initial, List.of(image.data(), batch, y.start(), x.start(), y.size(), x.size(),
                ny.maximum(one), nx.maximum(one), count, image.height(), image.width()), step -> {
            var ordinal = step.get(0);
            var previous = step.get(1);
            var gridWidth = step.get(9);
            var dy = divide(ordinal, gridWidth);
            var dx = ordinal.sub(dy.mul(gridWidth));
            var sampleY = sample(step.get(4), step.get(6), step.get(8), trailingAxes(dy, 3), 3, work);
            var sampleX = sample(step.get(5), step.get(7), gridWidth, trailingAxes(dx, 3), 3, work);
            var value = interpolate(new Image(step.get(2), step.get(11), step.get(12)), step.get(3),
                    sampleY, sampleX, work, max);
            return Tensor.where(trailingAxes(ordinal.lessThan(step.get(10)), 4),
                    max ? previous.maximum(value) : previous.add(value), previous);
        });
        var divisor = trailingAxes(count.maximum(one).cast(work), 4);
        return max ? nonempty(output, trailingAxes(count, 3), present) : output.div(divisor);
    }

    private static Tensor sample(Tensor start, Tensor size, Tensor count, Tensor offset, int rank, DataType work) {
        var centered = offset.cast(work).add(floating(work, 0.5));
        return trailingAxes(start, rank).add(centered.mul(trailingAxes(size, rank)).div(trailingAxes(count.cast(work), rank)));
    }

    private static Tensor interpolate(Image image, Tensor batch, Tensor y, Tensor x, DataType work, boolean max) {
        var iy = neighbors(y, image.height(), work);
        var ix = neighbors(x, image.width(), work);
        var one = floating(work, 1);
        var hy = one.sub(iy.fraction());
        var hx = one.sub(ix.fraction());
        var weights = Tensor.stack(-1, hy.mul(hx), hy.mul(ix.fraction()), iy.fraction().mul(hx), iy.fraction().mul(ix.fraction()));
        var rows = Tensor.stack(-1, iy.low(), iy.low(), iy.high(), iy.high());
        var cols = Tensor.stack(-1, ix.low(), ix.high(), ix.low(), ix.high());
        var pixels = cast(gather(image.data(), batch, rows, cols, shape(weights)), work).mul(weights.expandDims(-1));
        // ONNX's max fixture and reference implementation take the maximum weighted corner,
        // not the maximum of the four-corner sum used for average mode.
        var sampled = max ? pixels.max(-2) : pixels.sum(-2);
        return Tensor.where(iy.valid().logicalAnd(ix.valid()).expandDims(-1), sampled, floating(work, 0));
    }

    private static Neighbors neighbors(Tensor coordinate, Tensor extent, DataType work) {
        var zero = floating(work, 0);
        var valid = coordinate.greaterOrEqual(floating(work, -1)).logicalAnd(coordinate.lessOrEqual(extent.cast(work)));
        var last = extent.sub(integer(1));
        // [-1, extent] is inclusive. Points in this fringe use the closest border pixel;
        // points farther out contribute zero, including in max mode and the average divisor.
        var clipped = Tensor.where(valid, coordinate, zero).maximum(zero).minimum(last.cast(work));
        var low = clipped.cast(DataType.INT64).minimum(last);
        var fraction = Tensor.where(low.lessThan(last), clipped.sub(low.cast(work)), zero);
        return new Neighbors(low, low.add(integer(1)).minimum(last), fraction, valid);
    }

    private static Axis alignAxis(Tensor boxes, int startColumn, long bins, float scale, boolean halfPixel,
                                  DataType work, boolean y) {
        var scaleFactor = floating(work, scale);
        var start = cast(boxes.select(1, startColumn), work).mul(scaleFactor);
        var end = cast(boxes.select(1, startColumn + 2), work).mul(scaleFactor);
        if (halfPixel) {
            var half = floating(work, 0.5);
            start = start.sub(half);
            end = end.sub(half);
        }
        var extent = end.sub(start);
        if (!halfPixel) extent = extent.maximum(floating(work, 1));
        var size = extent.div(floating(work, bins));
        var origin = trailingAxes(start, 3).add(binIndices(bins, work, y).mul(trailingAxes(size, 3)));
        return new Axis(origin, size);
    }

    private static Axis poolAxis(Tensor boxes, int startColumn, long bins, Tensor imageExtent, float scale,
                                 DataType work, boolean y) {
        var scaleFactor = floating(work, scale);
        var start = roundAwayFromZero(cast(boxes.select(1, startColumn), work).mul(scaleFactor), work);
        var end = roundAwayFromZero(cast(boxes.select(1, startColumn + 2), work).mul(scaleFactor), work);
        var one = floating(work, 1);
        var size = end.sub(start).add(one).maximum(one).div(floating(work, bins));
        var offsets = binIndices(bins, work, y);
        var binSize = trailingAxes(size, 3);
        var corner = trailingAxes(start, 3);
        var zero = floating(work, 0);
        var extent = imageExtent.cast(work);
        // Historical RoIPool uses inclusive rounded endpoints, then half-open clipped bins.
        var begin = offsets.mul(binSize).floor().add(corner).maximum(zero).minimum(extent).cast(DataType.INT64).minimum(imageExtent);
        var finish = offsets.add(one).mul(binSize).ceil().add(corner).maximum(zero).minimum(extent).cast(DataType.INT64).minimum(imageExtent);
        return new Axis(begin, finish.sub(begin));
    }

    private static Tensor roundAwayFromZero(Tensor value, DataType work) {
        var magnitude = value.abs();
        var floor = magnitude.floor();
        var away = magnitude.sub(floor).greaterOrEqual(floating(work, 0.5));
        return Tensor.where(away, floor.add(floating(work, 1)), floor).mul(value.sign());
    }

    private static Tensor gather(Tensor data, Tensor batch, Tensor y, Tensor x, Shape indices) {
        return data.gatherNd(Tensor.stack(-1, expandTo(trailingAxes(batch, indices.rank()), indices),
                expandTo(y, indices), expandTo(x, indices)));
    }

    private static Tensor expandTo(Tensor value, Shape target) {
        return shape(value).equals(target) ? value : value.expand(target);
    }

    private static Tensor accumulate(Tensor limit, Tensor initial, List<Tensor> captures,
                                     Function<List<Tensor>, Tensor> update) {
        var carry = List.of(integer(0), initial);
        var invariants = new ArrayList<>(captures);
        invariants.add(limit);
        var bindings = new ArrayList<>(carry);
        bindings.addAll(invariants);
        var test = formals(bindings);
        var body = formals(bindings);
        return While.apply(carry, invariants,
                FunctionBody.recomputing(test, List.of(test.getFirst().lessThan(test.getLast()))),
                FunctionBody.recomputing(body, List.of(body.getFirst().add(integer(1)), update.apply(body)))).get(1);
    }

    private static List<Tensor> formals(List<Tensor> arguments) {
        return arguments.stream().map(value -> Tensor.input(value.descriptor())).toList();
    }

    private static Tensor maxWithZero(Tensor vector) {
        return Tensor.concat(0, vector, integer(0).expandDims(0)).max();
    }

    private static Tensor bound(Tensor limit, Tensor present) {
        return present == null ? limit : Tensor.where(present, limit, integer(0));
    }

    private static Tensor nonempty(Tensor result, Tensor count, Tensor present) {
        var active = count.greaterThan(integer(0));
        if (present != null) active = active.logicalAnd(present);
        return Tensor.where(active.expandDims(-1), result, floating(type(result), 0));
    }

    // NHWC lets one coordinate tuple fetch every channel without duplicating index tensors.
    private static Image image(Tensor data) {
        return new Image(data.permute(0, 2, 3, 1), extent(data, 2), extent(data, 3));
    }

    private static Tensor extent(Tensor data, int axis) {
        var fixed = shape(data).dimension(axis).staticSize();
        return fixed.isPresent() ? integer(fixed.getAsLong())
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(data)).output(0).squeeze(0);
    }

    private static Tensor imagePresent(Tensor data) {
        Tensor present = null;
        for (int axis : new int[]{0, 2, 3}) {
            if (!shape(data).dimension(axis).isStatic()) {
                var nonempty = extent(data, axis).greaterThan(integer(0));
                present = present == null ? nonempty : present.logicalAnd(nonempty);
            }
        }
        return present;
    }

    private static boolean staticallyEmpty(Tensor data, Shape result) {
        return result.dimensions().stream().anyMatch(dim -> dim.staticSize().orElse(-1) == 0)
                || shape(data).dimensions().stream().anyMatch(dim -> dim.staticSize().orElse(-1) == 0);
    }

    private static Tensor checkedBoxes(Tensor data, Tensor boxes, int columns) {
        var type = type(data);
        if (shape(data).rank() != 4 || !type.isFloating() || type.bitWidth() < 16 || type(boxes) != type)
            throw new IllegalArgumentException("ROI needs an NCHW floating tensor and boxes of the same dtype");
        var shape = shape(boxes);
        if (shape.rank() != 2 || shape.dimension(1).staticSize().orElse(columns) != columns)
            throw new IllegalArgumentException("ROI boxes must have shape [R," + columns + "]");
        return shape.dimension(1).isStatic() ? boxes
                : boxes.reshape(Shape.ofDimensions(shape.dimension(0), new StaticDimension(columns)));
    }

    private static Shape resultShape(Tensor data, Tensor boxes, long height, long width) {
        return Shape.ofDimensions(shape(boxes).dimension(0), new StaticDimension(height), new StaticDimension(width),
                shape(data).dimension(1));
    }

    private static Tensor binIndices(long bins, DataType work, boolean y) {
        return iota(bins).cast(work).expandDims(y ? -1 : 0);
    }

    private static Tensor trailingAxes(Tensor input, int rank) {
        for (int axis = shape(input).rank(); axis < rank; axis++) input = input.expandDims(-1);
        return input;
    }

    private static Tensor iota(long size) { return Tensor.iota(Shape.of(size), 0, DataType.INT64); }
    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    private static Tensor divide(Tensor left, Tensor right) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(left, right)).output(0);
    }
    private static Tensor zeros(Shape shape, DataType type) { return Tensor.scalar(ScalarValue.zero(type)).expand(shape); }
    private static Tensor filled(Shape shape, DataType type, double value) { return floating(type, value).expand(shape); }
    private static Tensor floating(DataType type, double value) {
        return Tensor.scalar(type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value));
    }
    private static Tensor cast(Tensor tensor, DataType type) { return type(tensor) == type ? tensor : tensor.cast(type); }
    private static DataType type(Tensor tensor) { return tensor.descriptor().dataType(); }
    private static DataType workType(Tensor tensor) { return type(tensor) == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32; }
    private static Shape shape(Tensor tensor) { return tensor.descriptor().shape(); }

    private record Image(Tensor data, Tensor height, Tensor width) {}
    private record Axis(Tensor start, Tensor size) {}
    private record Neighbors(Tensor low, Tensor high, Tensor fraction, Tensor valid) {}
}
