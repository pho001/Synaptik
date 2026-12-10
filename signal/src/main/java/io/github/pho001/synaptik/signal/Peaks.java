package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.FunctionBody;
import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorExpressions;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.While;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.MaxPool1dAttrs;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.ops.ShapeSelectionOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Objects;
import java.util.function.Function;
import java.util.function.BiFunction;
import java.util.stream.Stream;

import static io.github.pho001.synaptik.signal.SignalShapes.integer;

/** Detects one-dimensional peaks and measures their shape with native tensor operations. */
public final class Peaks {
    private Peaks() {}

    /**
     * Inclusive minimum distance, prominence and width. Distance and width are in samples.
     * The relative height is the fraction of prominence subtracted from the peak height
     * to choose the width measurement level. All thresholds are finite and nonnegative,
     * with a minimum distance of at least one.
     */
    public record Options(long minDistance, double minProminence, double minWidth, double relativeHeight) {
        public Options {
            if (minDistance < 1 || !nonnegative(minProminence) || !nonnegative(minWidth) || !nonnegative(relativeHeight))
                throw new IllegalArgumentException("Expected a peak distance of at least one and finite nonnegative thresholds");
        }

        /** Measures width at half prominence. */
        public Options(long minDistance, double minProminence, double minWidth) {
            this(minDistance, minProminence, minWidth, 0.5);
        }
    }

    /** Inclusive bounds on a measured peak property. Use infinite bounds for an open interval. */
    public record Bounds(double lower, double upper) {
        public Bounds {
            if (Double.isNaN(lower) || Double.isNaN(upper) || lower > upper)
                throw new IllegalArgumentException("Expected ordered peak bounds.");
        }

        Tensor contains(Tensor values) {
            var typed = values.cast(DataType.FLOAT64);
            return typed.greaterOrEqual(floating(lower)).logicalAnd(typed.lessOrEqual(floating(upper)));
        }
    }

    /** Optional height, neighbor drop, plateau size, prominence and width constraints. */
    public record Criteria(Options options, Bounds height, Bounds threshold, Bounds plateauSize,
                           Bounds prominence, Bounds width, long prominenceWindow) {
        public Criteria {
            Objects.requireNonNull(options, "options");
            if (prominenceWindow < 0 || prominenceWindow == 1)
                throw new IllegalArgumentException("Prominence window must be zero or at least two samples.");
        }
    }

    public record Prominences(Tensor values, Tensor leftBases, Tensor rightBases) {}
    public record Widths(Tensor values, Tensor levels, Tensor leftIntersections, Tensor rightIntersections) {}

    /**
     * One vector per property in ascending sample-index order, with a data-dependent size.
     * Indices and bases are INT64. Heights, prominences, widths and intersections are FLOAT64.
     * Intersections are fractional sample indices at {@code widthHeights}.
     */
    public record Result(Tensor indices, Tensor heights, Tensor prominences, Tensor widths,
                         Tensor leftBases, Tensor rightBases, Tensor widthHeights,
                         Tensor leftIntersections, Tensor rightIntersections) {}

    /** Strict relative maxima, compared to order neighbors on each side along the selected axis. */
    public static Tensor relativeMaxima(Tensor input, int axis, int order, boolean wrap) {
        return relativeExtrema(input, axis, order, wrap, Tensor::greaterThan);
    }

    /** Strict relative minima, compared to order neighbors on each side along the selected axis. */
    public static Tensor relativeMinima(Tensor input, int axis, int order, boolean wrap) {
        return relativeExtrema(input, axis, order, wrap, Tensor::lessThan);
    }

    /** Coordinate rows in axis order, with one column per selected sample. */
    public static Tensor relativeExtrema(Tensor input, int axis, int order, boolean wrap,
                                         BiFunction<Tensor, Tensor, Tensor> comparator) {
        return ShapeSelectionOps.nonZero(relativeExtremaMask(input, axis, order, wrap, comparator));
    }

    /** Fixed-shape boolean mask for relative extrema. */
    public static Tensor relativeExtremaMask(Tensor input, int axis, int order, boolean wrap,
                                             BiFunction<Tensor, Tensor, Tensor> comparator) {
        long[] dimensions = Convolution.dimensions(input);
        int selectedAxis = axis < 0 ? axis + dimensions.length : axis;
        if (selectedAxis < 0 || selectedAxis >= dimensions.length || order < 1)
            throw new IllegalArgumentException("Expected an in-range axis and a positive order");
        long length = dimensions[selectedAxis];
        long radius = Math.min(order, length);
        var center = Tensor.input(input.descriptor());
        var neighbor = Tensor.input(input.descriptor());
        var comparison = comparator.apply(center, neighbor);
        var producer = comparison.provenance().map(p -> p.producer()).orElse(null);
        if (producer != null && producer.inputs().equals(List.of(center, neighbor))) {
            if (producer.operation() instanceof ElementwiseOperation.GreaterThan)
                return strictMaxima(input, selectedAxis, length, radius, wrap);
            if (producer.operation() instanceof ElementwiseOperation.LessThan)
                return strictMaxima(input.neg(), selectedAxis, length, radius, wrap);
        }

        // Close the comparator over any input leaves supplied by its caller.
        var formals = new ArrayList<>(List.of(center, neighbor));
        var pending = new ArrayDeque<>(List.of(comparison));
        var seen = new HashSet<>(formals);
        while (!pending.isEmpty()) {
            var value = pending.removeLast();
            if (!seen.add(value)) continue;
            value.provenance().ifPresentOrElse(p -> pending.addAll(p.producer().inputs()), () -> formals.add(value));
        }
        var body = FunctionBody.recomputing(formals, List.of(comparison));
        var invariants = new ArrayList<>(List.of(input));
        invariants.addAll(formals.subList(2, formals.size()));
        var mask = Tensor.full(input.descriptor().shape(), ScalarValue.bool(true));
        return iterate(List.of(integer(1), mask), invariants, args -> args.getFirst().lessOrEqual(integer(radius)),
                args -> {
                    var offset = args.getFirst();
                    var index = Tensor.iota(Shape.of(length), 0, DataType.INT64);
                    var left = index.sub(offset);
                    var right = index.add(offset);
                    left = wrap ? Tensor.where(left.lessThan(integer(0)), left.add(integer(length)), left)
                            : left.maximum(integer(0));
                    right = wrap ? Tensor.where(right.greaterOrEqual(integer(length)), right.sub(integer(length)), right)
                            : right.minimum(integer(length - 1));
                    var samples = args.get(2);
                    var bindings = new ArrayList<>(List.of(samples, samples.gather(left, selectedAxis)));
                    bindings.addAll(args.subList(3, args.size()));
                    var valid = args.get(1).logicalAnd(TensorExpressions.inline(body, bindings).getFirst());
                    bindings.set(1, samples.gather(right, selectedAxis));
                    return List.of(offset.add(integer(1)), valid.logicalAnd(TensorExpressions.inline(body, bindings).getFirst()));
                }).get(1);
    }

    private static Tensor strictMaxima(Tensor input, int axis, long length, long radius, boolean wrap) {
        var moved = SignalShapes.moveAxis(input, axis, -1);
        var center = moved.reshape(-1, 1, length);
        // Any NaN neighbor invalidates a strict maximum, regardless of the backend's max/NaN rule.
        var infinity = floating(Double.POSITIVE_INFINITY).cast(input.descriptor().dataType());
        var samples = Tensor.where(center.isNaN(), infinity, center);
        var edgeShape = Shape.of(center.descriptor().shape().dimension(0).staticSize().orElseThrow(), 1, radius);
        var left = wrap ? samples.sliceAxis(2, length - radius, length) : samples.sliceAxis(2, 0, 1).expand(edgeShape);
        var right = wrap ? samples.sliceAxis(2, 0, radius) : samples.sliceAxis(2, length - 1, length).expand(edgeShape);
        var windows = Tensor.concat(2, left, samples, right).maxPool1d(new MaxPool1dAttrs(radius, 1, 0, 1, false));
        var mask = center.greaterThan(windows.sliceAxis(2, 0, length))
                .logicalAnd(center.greaterThan(windows.sliceAxis(2, radius + 1, radius + 1 + length)));
        return SignalShapes.moveAxis(mask.reshape(moved.descriptor().shape()), -1, axis);
    }

    /** Finds all peaks and measures widths at half prominence. */
    public static Result findPeaks(Tensor input) { return findPeaks(input, new Options(1, 0, 0)); }

    /**
     * Finds peaks in a real floating vector with a static length. Flat maxima use the
     * midpoint rounded down. Nonfinite samples split the signal into finite runs.
     * Distance is applied first, with taller peaks winning and ties favoring larger indices.
     * Prominence and width are measured on the original samples before applying their thresholds.
     */
    public static Result findPeaks(Tensor input, Options options) {
        return findPeaks(input, new Criteria(options, null, null, null, null, null, 0));
    }

    /** Finds peaks with optional inclusive property intervals and local prominence. */
    public static Result findPeaks(Tensor input, Criteria criteria) {
        var options = criteria.options();
        long length = peakSignalLength(input);
        if (length < 3) {
            var indices = Tensor.full(Shape.of(0), ScalarValue.int64(0));
            var values = Tensor.full(Shape.of(0), ScalarValue.float64(0));
            return new Result(indices, values, values, values, indices, indices, values, values, values);
        }

        var samples = input.cast(DataType.FLOAT64);
        var positions = Tensor.iota(input.descriptor().shape(), 0, DataType.INT64);
        var plateaus = localMaxima(samples, positions, length);
        var candidates = plateaus.candidates();
        if (criteria.plateauSize() != null)
            candidates = candidates.logicalAnd(criteria.plateauSize().contains(plateaus.last().sub(plateaus.first()).add(integer(1))));
        if (criteria.height() != null) candidates = candidates.logicalAnd(criteria.height().contains(samples));
        if (criteria.threshold() != null) {
            var left = samples.sub(samples.gather(positions.sub(integer(1)).maximum(integer(0)), 0));
            var right = samples.sub(samples.gather(positions.add(integer(1)).minimum(integer(length - 1)), 0));
            candidates = candidates.logicalAnd(criteria.threshold().contains(left)).logicalAnd(criteria.threshold().contains(right));
        }
        // Distinct local maxima already have at least one intervening sample.
        if (options.minDistance() > 2) candidates = distanceFilter(samples, positions, candidates, length, options.minDistance());

        var peaks = selected(candidates);
        var heights = samples.gather(peaks, 0);
        var prominence = measureProminence(samples, peaks, length, criteria.prominenceWindow());
        var width = measureWidth(samples, peaks, prominence, length, options.relativeHeight());
        if (options.minProminence() == 0 && options.minWidth() == 0 && criteria.prominence() == null && criteria.width() == null)
            return result(peaks, heights, prominence, width);

        var matches = prominence.values().greaterOrEqual(floating(options.minProminence()))
                .logicalAnd(width.values().greaterOrEqual(floating(options.minWidth())));
        if (criteria.prominence() != null) matches = matches.logicalAnd(criteria.prominence().contains(prominence.values()));
        if (criteria.width() != null) matches = matches.logicalAnd(criteria.width().contains(width.values()));
        var pass = selected(matches);
        return new Result(peaks.gather(pass, 0), heights.gather(pass, 0), prominence.values().gather(pass, 0),
                width.values().gather(pass, 0), prominence.leftBases().gather(pass, 0), prominence.rightBases().gather(pass, 0),
                width.levels().gather(pass, 0), width.leftIntersections().gather(pass, 0), width.rightIntersections().gather(pass, 0));
    }

    private static Result result(Tensor peaks, Tensor heights, Prominences prominence, Widths width) {
        return new Result(peaks, heights, prominence.values(), width.values(), prominence.leftBases(), prominence.rightBases(),
                width.levels(), width.leftIntersections(), width.rightIntersections());
    }

    /** Measures prominence at supplied in-bounds indices. Zero searches the whole signal. */
    public static Prominences prominences(Tensor input, Tensor indices, long window) {
        if (window < 0 || window == 1) throw new IllegalArgumentException("Invalid prominence window.");
        long length = peakSignalLength(input);
        return measureProminence(input.cast(DataType.FLOAT64), peakIndices(indices, length), length, window);
    }

    /** Measures width at supplied in-bounds indices, using the given relative height. */
    public static Widths widths(Tensor input, Tensor indices, long window, double relativeHeight) {
        if (!nonnegative(relativeHeight)) throw new IllegalArgumentException("Invalid relative height.");
        var prominence = prominences(input, indices, window);
        return measureWidth(input.cast(DataType.FLOAT64), indices.cast(DataType.INT64), prominence,
                peakSignalLength(input), relativeHeight);
    }

    private static Tensor peakIndices(Tensor indices, long length) {
        var descriptor = indices.descriptor();
        var shape = descriptor.shape();
        if (length == 0 || !shape.isRanked() || shape.rank() != 1 || descriptor.hasLogicalFormat()
                || !descriptor.dataType().isIntegral())
            throw new IllegalArgumentException("Expected a nonempty signal and a vector of integer indices.");
        return indices.cast(DataType.INT64);
    }

    private static long peakSignalLength(Tensor input) {
        var descriptor = input.descriptor();
        var shape = descriptor.shape();
        if (!shape.isRanked() || shape.rank() != 1 || descriptor.hasLogicalFormat()
                || !descriptor.dataType().isFloating() || descriptor.dataType().bitWidth() < 16)
            throw new IllegalArgumentException("Peak detection needs a real floating vector with at least 16 bits per sample");
        return shape.dimension(0).staticSize()
                .orElseThrow(() -> new IllegalArgumentException("Peak detection needs a static input length"));
    }

    private static Tensor directions() { return Tensor.stack(0, integer(-1), integer(1)); }

    private static Prominences measureProminence(Tensor samples, Tensor peaks, long length, long window) {
        var heights = samples.gather(peaks, 0);
        var starts = Tensor.stack(1, peaks, peaks);
        var bases = bases(samples, starts, directions(), heights.expandDims(1), length - 1,
                window == 0 ? length - 1 : Math.min(length - 1, window / 2));
        var left = bases.select(1, 0);
        var right = bases.select(1, 1);
        return new Prominences(heights.sub(samples.gather(left, 0).maximum(samples.gather(right, 0))), left, right);
    }

    private static Widths measureWidth(Tensor samples, Tensor peaks, Prominences prominence, long length, double relativeHeight) {
        var heights = samples.gather(peaks, 0);
        var levels = relativeHeight == 0 ? heights : heights.sub(prominence.values().mul(relativeHeight));
        var starts = Tensor.stack(1, peaks, peaks);
        var bases = Tensor.stack(1, prominence.leftBases(), prominence.rightBases());
        var crossings = intersections(samples, starts, directions(), bases, levels.expandDims(1), length - 1);
        var left = crossings.select(1, 0);
        var right = crossings.select(1, 1);
        return new Widths(right.sub(left), levels, left, right);
    }

    private record Plateaus(Tensor candidates, Tensor first, Tensor last) {}

    private static Plateaus localMaxima(Tensor samples, Tensor positions, long length) {
        var changes = samples.sliceAxis(0, 1, length).notEqualTo(samples.sliceAxis(0, 0, length - 1));
        var starts = Tensor.concat(0, Tensor.full(Shape.of(1), ScalarValue.bool(true)), changes);
        var group = starts.cast(DataType.INT64).cumSum(0).sub(integer(1));
        var shape = positions.descriptor().shape();
        var first = Tensor.full(shape, ScalarValue.int64(length))
                .scatterElements(group, positions, 0, ScatterReduction.MIN).gather(group, 0);
        var last = Tensor.full(shape, ScalarValue.int64(0))
                .scatterElements(group, positions, 0, ScatterReduction.MAX).gather(group, 0);
        var left = samples.gather(first.sub(integer(1)).maximum(integer(0)), 0);
        var right = samples.gather(last.add(integer(1)).minimum(integer(length - 1)), 0);
        var half = new TensorProducer(new ElementwiseOperation.PositiveIntDivide(2), List.of(last.sub(first))).output(0);
        var candidates = positions.equalTo(first.add(half)).logicalAnd(samples.isFinite())
                .logicalAnd(first.greaterThan(integer(0))).logicalAnd(last.lessThan(integer(length - 1)))
                .logicalAnd(left.isFinite()).logicalAnd(right.isFinite())
                .logicalAnd(samples.greaterThan(left)).logicalAnd(samples.greaterThan(right));
        return new Plateaus(candidates, first, last);
    }

    private static Tensor distanceFilter(Tensor samples, Tensor positions, Tensor candidates, long length, long distance) {
        var peaks = selected(candidates);
        var heights = samples.gather(peaks, 0);
        // Treat both signed zeros as equal. Traverse the stable sort backwards so ties favor the rightmost peak.
        var keys = Tensor.where(heights.equalTo(floating(0)), floating(0), heights);
        var ordered = peaks.gather(keys.argsort(0), 0);
        var count = SignalShapes.extent(peaks, 0);
        var priority = Tensor.concat(0, integer(0).expandDims(0), ordered);

        // At most one kept peak fits in each distance-wide bin. Only the two neighboring bins can conflict.
        long binCount = 1 + (length - 1) / distance;
        var empty = Tensor.full(Shape.of(binCount), ScalarValue.int64(-1));
        var kept = iterate(List.of(count, empty), List.of(priority), args -> args.getFirst().greaterThan(integer(0)), args -> {
            var cursor = args.get(0);
            var bins = args.get(1);
            var peak = args.get(2).gather(cursor, 0);
            var bin = distanceBin(peak, distance);
            var neighbors = Tensor.stack(0, bin.sub(integer(1)).maximum(integer(0)), bin,
                    bin.add(integer(1)).minimum(integer(binCount - 1)));
            var nearby = bins.gather(neighbors, 0);
            var conflict = nearby.greaterOrEqual(integer(0)).logicalAnd(nearby.sub(peak).abs().lessThan(integer(distance))).any();
            var value = Tensor.where(conflict, bins.gather(bin, 0), peak);
            return List.of(cursor.sub(integer(1)), bins.scatterElements(bin.expandDims(0), value.expandDims(0), 0));
        }).get(1);
        return kept.gather(distanceBin(positions, distance), 0).equalTo(positions);
    }

    private static Tensor distanceBin(Tensor positions, long distance) {
        return new TensorProducer(new ElementwiseOperation.PositiveIntDivide(distance), List.of(positions)).output(0);
    }

    private static Tensor bases(Tensor samples, Tensor starts, Tensor directions, Tensor heights, long end, long radius) {
        return iterate(List.of(starts.add(directions), starts), List.of(samples, directions, heights, starts),
                args -> baseProbe(args, end, radius).active().any(), args -> {
                    var probe = baseProbe(args, end, radius);
                    var lowest = args.get(1);
                    var lower = probe.active().logicalAnd(probe.value().lessThan(args.get(2).gather(lowest, 0)));
                    return List.of(Tensor.where(probe.active(), args.get(0).add(args.get(3)), args.get(0)),
                            Tensor.where(lower, args.get(0), lowest));
                }).get(1);
    }

    private record Probe(Tensor value, Tensor active) {}

    private static Probe baseProbe(List<Tensor> args, long end, long radius) {
        var index = args.get(0);
        var value = args.get(2).gather(index.maximum(integer(0)).minimum(integer(end)), 0);
        var active = index.greaterOrEqual(integer(0)).logicalAnd(index.lessOrEqual(integer(end)))
                .logicalAnd(index.sub(args.get(5)).abs().lessOrEqual(integer(radius)))
                .logicalAnd(value.isFinite()).logicalAnd(value.lessOrEqual(args.get(4)));
        return new Probe(value, active);
    }

    private static Tensor intersections(Tensor samples, Tensor starts, Tensor directions, Tensor bases,
                                        Tensor heights, long end) {
        var outer = iterate(List.of(starts), List.of(samples, directions, bases, heights),
                args -> aboveLevel(args).any(), args -> {
                    var position = args.getFirst();
                    return List.of(Tensor.where(aboveLevel(args), position.add(args.get(2)), position));
                }).getFirst();
        var inner = outer.sub(directions).maximum(integer(0)).minimum(integer(end));
        var outerValue = samples.gather(outer, 0);
        var innerValue = samples.gather(inner, 0);
        var interpolate = outer.notEqualTo(starts).logicalAnd(outerValue.lessThan(heights));
        var delta = Tensor.where(interpolate, innerValue.sub(outerValue), floating(1));
        var fraction = Tensor.where(interpolate, heights.sub(outerValue).div(delta), floating(0));
        return outer.cast(DataType.FLOAT64).sub(directions.cast(DataType.FLOAT64).mul(fraction));
    }

    private static Tensor aboveLevel(List<Tensor> args) {
        var position = args.getFirst();
        return position.notEqualTo(args.get(3)).logicalAnd(args.get(1).gather(position, 0).greaterThan(args.get(4)));
    }

    private static List<Tensor> iterate(List<Tensor> carry, List<Tensor> invariants,
                                        Function<List<Tensor>, Tensor> condition, Function<List<Tensor>, List<Tensor>> step) {
        var signature = Stream.concat(carry.stream(), invariants.stream()).map(Tensor::descriptor).toList();
        var conditional = signature.stream().map(Tensor::input).toList();
        var body = signature.stream().map(Tensor::input).toList();
        return While.apply(carry, invariants, FunctionBody.recomputing(conditional, List.of(condition.apply(conditional))),
                FunctionBody.recomputing(body, step.apply(body)));
    }

    private static Tensor selected(Tensor mask) { return ShapeSelectionOps.nonZero(mask).squeeze(0); }
    private static Tensor floating(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
    private static boolean nonnegative(double value) { return Double.isFinite(value) && value >= 0; }
}
