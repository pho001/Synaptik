package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Optional;
import java.util.stream.Stream;

/** Tensor operations for filtering object detections. */
public final class DetectionOps {
    private DetectionOps() {}

    /**
     * Greedily selects boxes independently in each batch and class. A present score threshold
     * admits only greater scores; overlapping boxes are suppressed only if their IoU is greater
     * than the IoU threshold. Equal scores favor the lower box index.
     *
     * @param boxes FLOAT32 {@code [batch, boxes, 4]} coordinates
     * @param scores FLOAT32 {@code [batch, classes, boxes]} scores
     * @param maxOutputBoxesPerClass scalar INT64 limit; nonpositive limits select nothing
     * @param iouThreshold scalar FLOAT32 overlap threshold
     * @param scoreThreshold optional scalar FLOAT32 score threshold; absent disables score filtering
     * @param centerPointBox true for {@code [x, y, width, height]}, false for {@code [y1, x1, y2, x2]}
     * @return INT64 {@code [selected, 3]} rows of batch, class, and box indices, ordered by batch,
     *         class, and descending score. The selected extent is data dependent, so the operation
     *         can only be used in the root graph.
     */
    public static Tensor nonMaxSuppression(Tensor boxes, Tensor scores, Tensor maxOutputBoxesPerClass,
                                           Tensor iouThreshold, Optional<Tensor> scoreThreshold,
                                           boolean centerPointBox) {
        require(boxes, DataType.FLOAT32, 3, "boxes");
        require(scores, DataType.FLOAT32, 3, "scores");
        require(maxOutputBoxesPerClass, DataType.INT64, 0, "maxOutputBoxesPerClass");
        require(iouThreshold, DataType.FLOAT32, 0, "iouThreshold");
        scoreThreshold.ifPresent(value -> require(value, DataType.FLOAT32, 0, "scoreThreshold"));
        boxes = alignBoxes(boxes, shape(scores));

        var zero = integer(0);
        var boxCount = extent(scores, 2);
        var limit = maxOutputBoxesPerClass.minimum(boxCount);
        // A trailing dummy keeps the reduction and gather axis nonempty even if N specializes to zero.
        var paddedScores = scores.pad(new long[]{0, 0, 0}, new long[]{0, 0, 1}, ScalarValue.float32(0));
        var slots = Tensor.iota(Shape.ofDimensions(shape(paddedScores).dimension(2)), 0, DataType.INT64);
        var real = slots.lessThan(boxCount);
        var available = scoreThreshold.isPresent()
                ? paddedScores.greaterThan(scoreThreshold.orElseThrow()).logicalAnd(real)
                : real.expand(shape(paddedScores));
        // Without filtering, rank unordered scores last instead of letting NaN poison the row maximum.
        var ranked = scoreThreshold.isPresent() ? paddedScores
                : Tensor.where(paddedScores.isNaN(), floating(Float.NEGATIVE_INFINITY), paddedScores);
        var geometry = boxGeometry(boxes.pad(new long[]{0, 0, 0}, new long[]{0, 1, 0}, ScalarValue.float32(0)),
                centerPointBox);

        var history = Tensor.full(shape(paddedScores), ScalarValue.int64(-1));
        var carry = List.of(zero, available, history);
        var invariants = List.of(ranked, geometry, iouThreshold, slots, boxCount, limit);
        var condition = formals(carry, invariants);
        var body = formals(carry, invariants);
        var remaining = condition.get(1).cast(DataType.INT64).sum().greaterThan(integer(0));
        var keepGoing = condition.getFirst().lessThan(condition.getLast()).logicalAnd(remaining);
        var next = selectOne(body.get(0), body.get(1), body.get(2), body.get(3),
                body.get(4), body.get(5), body.get(6), body.get(7));
        var selected = While.apply(carry, invariants, FunctionBody.recomputing(condition, List.of(keepGoing)),
                FunctionBody.recomputing(body, next)).get(2);
        return compact(selected, boxCount.add(integer(1)), extent(scores, 1).maximum(integer(1)));
    }

    private static List<Tensor> selectOne(Tensor ordinal, Tensor available, Tensor history, Tensor scores,
                                          Tensor geometry, Tensor threshold, Tensor slots, Tensor boxCount) {
        var maximum = Tensor.where(available, scores, floating(Float.NEGATIVE_INFINITY)).max(2, true);
        // Keep eligibility separate from scores: an available -infinity is still a candidate.
        // The minimum tied index wins; if there is none, the result is the in-bounds dummy index.
        var winners = available.logicalAnd(scores.equalTo(maximum));
        var index = Tensor.where(winners, slots, boxCount).min(2, true);
        var chosen = Tensor.where(index.lessThan(boxCount), index, integer(-1));
        var nextHistory = Tensor.where(slots.equalTo(ordinal), chosen, history);

        var selected = Bounds.from(geometry.gatherNd(index, 1), 2);
        var candidates = Bounds.from(geometry, 1);
        var removed = slots.equalTo(index).logicalOr(overlaps(candidates, selected, threshold));
        return List.of(ordinal.add(integer(1)), available.logicalAnd(removed.logicalNot()), nextHistory);
    }

    private static Tensor compact(Tensor selected, Tensor slots, Tensor classes) {
        var dimensions = shape(selected);
        var capacity = DimensionExpressions.multiply(DimensionExpressions.multiply(dimensions.dimension(0),
                dimensions.dimension(1)), dimensions.dimension(2));
        var flat = selected.reshape(Shape.ofDimensions(capacity));
        var ordered = ShapeSelectionOps.selectedIndices(flat.greaterOrEqual(integer(0)));
        var group = divide(ordered, slots);
        var batch = divide(group, classes);
        var classIndex = group.sub(batch.mul(classes));
        return Tensor.stack(1, batch, classIndex, flat.gather(ordered, 0));
    }

    private static Tensor alignBoxes(Tensor boxes, Shape scores) {
        var shape = shape(boxes);
        var batch = scores.dimension(0);
        var count = scores.dimension(2);
        var coordinates = new StaticDimension(4);
        if (shape.dimension(0).equals(batch) && shape.dimension(1).equals(count) && shape.dimension(2).equals(coordinates))
            return boxes;
        // Equal element counts alone do not enforce individual extents, especially for empty input.
        // Keep the checks on the coordinate axis so selecting a coordinate leaves canonical B and N.
        var checked = checkedDimension(coordinates, coordinates, shape.dimension(2));
        checked = checkedDimension(checked, batch, shape.dimension(0));
        checked = checkedDimension(checked, count, shape.dimension(1));
        return boxes.reshape(Shape.ofDimensions(batch, count, checked));
    }

    private static Dimension checkedDimension(Dimension target, Dimension expected, Dimension actual) {
        return expected.equals(actual) ? target : DimensionExpressions.add(target, DimensionExpressions.equalityCheck(expected, actual));
    }

    private static Tensor boxGeometry(Tensor boxes, boolean centerPointBox) {
        var first = boxes.select(2, 0);
        var second = boxes.select(2, 1);
        var third = boxes.select(2, 2);
        var fourth = boxes.select(2, 3);
        Tensor loX, hiX, loY, hiY;
        if (centerPointBox) {
            var half = floating(0.5f);
            var halfWidth = third.mul(half);
            var halfHeight = fourth.mul(half);
            loX = first.sub(halfWidth);
            hiX = first.add(halfWidth);
            loY = second.sub(halfHeight);
            hiY = second.add(halfHeight);
        } else {
            loX = second.minimum(fourth);
            hiX = second.maximum(fourth);
            loY = first.minimum(third);
            hiY = first.maximum(third);
        }
        return Tensor.stack(2, loX, hiX, loY, hiY, hiX.sub(loX).mul(hiY.sub(loY)));
    }

    private static Tensor overlaps(Bounds a, Bounds b, Tensor threshold) {
        var zero = floating(0);
        var width = a.hiX().minimum(b.hiX()).sub(a.loX().maximum(b.loX())).maximum(zero);
        var height = a.hiY().minimum(b.hiY()).sub(a.loY().maximum(b.loY())).maximum(zero);
        var intersection = width.mul(height);
        var union = a.area().add(b.area()).sub(intersection);
        var valid = intersection.greaterThan(zero).logicalAnd(a.area().greaterThan(zero))
                .logicalAnd(b.area().greaterThan(zero)).logicalAnd(union.greaterThan(zero));
        var safeUnion = Tensor.where(valid, union, floating(1));
        return valid.logicalAnd(intersection.div(safeUnion).greaterThan(threshold));
    }

    private record Bounds(Tensor loX, Tensor hiX, Tensor loY, Tensor hiY, Tensor area) {
        private static Bounds from(Tensor packed, int broadcastAxis) {
            return new Bounds(packed.select(2, 0).expandDims(broadcastAxis), packed.select(2, 1).expandDims(broadcastAxis),
                    packed.select(2, 2).expandDims(broadcastAxis), packed.select(2, 3).expandDims(broadcastAxis),
                    packed.select(2, 4).expandDims(broadcastAxis));
        }
    }

    private static void require(Tensor value, DataType type, int rank, String role) {
        if (value.descriptor().dataType() != type || shape(value).rank() != rank)
            throw new IllegalArgumentException("NonMaxSuppression " + role + " must be rank " + rank + " " + type);
    }

    private static List<Tensor> formals(List<Tensor> carry, List<Tensor> invariants) {
        return Stream.concat(carry.stream(), invariants.stream()).map(value -> Tensor.input(value.descriptor())).toList();
    }

    private static Tensor extent(Tensor data, int axis) {
        var fixed = shape(data).dimension(axis).staticSize();
        return fixed.isPresent() ? integer(fixed.getAsLong())
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(data)).output(0).squeeze(0);
    }

    private static Tensor divide(Tensor left, Tensor right) {
        return new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE, List.of(left, right)).output(0);
    }

    private static Shape shape(Tensor tensor) { return tensor.descriptor().shape(); }
    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    private static Tensor floating(float value) { return Tensor.scalar(ScalarValue.float32(value)); }
}
