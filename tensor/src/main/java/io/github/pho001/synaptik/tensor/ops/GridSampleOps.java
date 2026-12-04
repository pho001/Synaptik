package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.autograd.Autograd;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;

/** Native sampling of a channel-first tensor at normalized, reverse-order spatial coordinates. */
public final class GridSampleOps {
    private GridSampleOps() {}

    public enum Mode { NEAREST, LINEAR, CUBIC }
    public enum Padding { ZEROS, BORDER, REFLECTION }

    /** The coefficient of Keys cubic convolution used by GridSample. */
    public static final double CUBIC_ALPHA = -0.75;

    /** Infers the channel-first result shape and checks the known sampling geometry. */
    public static Shape outputShape(Shape image, Shape field, Padding padding) {
        int rank = validateShapes(image, field, padding);
        if (rank < 0) return Shape.unranked();
        var dims = new Dimension[rank];
        dims[0] = image.isRanked() && (image.dimension(0).isStatic() || !field.isRanked()
                || !field.dimension(0).isStatic()) ? image.dimension(0) : field.dimension(0);
        dims[1] = image.isRanked() ? image.dimension(1) : DimensionExpressions.unknown(0, Optional.empty());
        for (int axis = 2; axis < rank; axis++)
            dims[axis] = field.isRanked() ? field.dimension(axis - 1) : DimensionExpressions.unknown(0, Optional.empty());
        return Shape.ofDimensions(dims);
    }

    private static int validateShapes(Shape image, Shape field, Padding padding) {
        Objects.requireNonNull(padding, "padding");
        if (!image.isRanked() && !field.isRanked()) return -1;
        int rank = image.isRanked() ? image.rank() : field.rank();
        if (rank < 3 || field.isRanked() && (field.rank() != rank
                || field.dimension(-1).staticSize().orElse(rank - 2) != rank - 2))
            throw new IllegalArgumentException("GridSample requires [N,C,spatial...] data and matching [N,outSpatial...,spatialRank] grid");
        if (image.isRanked() && field.isRanked()) {
            var batch = image.dimension(0).staticSize();
            if (batch.isPresent() && field.dimension(0).staticSize().orElse(batch.getAsLong()) != batch.getAsLong())
                throw new IllegalArgumentException("GridSample data and grid batch dimensions must match");
        }
        if (image.isRanked() && padding != Padding.ZEROS)
            for (int axis = 2; axis < rank; axis++)
                if (image.dimension(axis).staticSize().orElse(-1) == 0)
                    throw new IllegalArgumentException("GridSample border and reflection need nonempty spatial axes");
        return rank;
    }

    /**
     * Samples {@code [N,C,spatial...]} using {@code [N,outSpatial...,spatialRank]} coordinates.
     * Spatial axes are paired in reverse order: for example a two-dimensional tuple is (x,y).
     * The result keeps the data dtype, with interpolation performed in a floating work dtype.
     * If neither rank is known, the same sampling computation specializes to the actual operands.
     */
    public static Tensor sample(Tensor data, Tensor grid, Mode mode, Padding padding, boolean alignCorners) {
        var image = data.descriptor().shape();
        var field = grid.descriptor().shape();
        var type = data.descriptor().dataType();
        var gridType = grid.descriptor().dataType();
        int operandRank = validateShapes(image, field, padding);
        if (!gridType.isFloating())
            throw new IllegalArgumentException("GridSample requires a floating grid");
        if (operandRank < 0)
            return new TensorProducer(new Operation.RuntimeGridSample(mode, padding, alignCorners), List.of(data, grid)).output(0);
        boolean rankFromPeer = !image.isRanked() || !field.isRanked();
        if (!image.isRanked()) {
            data = rankView(data, operandRank);
            image = data.descriptor().shape();
        } else if (!field.isRanked()) {
            grid = rankView(grid, operandRank);
            field = grid.descriptor().shape();
        }
        int rank = operandRank - 2;
        var batch = image.dimension(0);
        boolean checkedTuple = !field.dimension(-1).isStatic();
        if (rankFromPeer) {
            grid = checkedGridGeometry(data, grid, rank);
        } else if (!batch.equals(field.dimension(0)) || checkedTuple) {
            // A reshape alone cannot validate these axes when the field has no elements.
            var dims = field.dimensions().toArray(Dimension[]::new);
            if (!batch.equals(dims[0]))
                dims[0] = DimensionExpressions.add(batch, DimensionExpressions.equalityCheck(batch, dims[0]));
            if (checkedTuple) {
                var tuple = new StaticDimension(rank);
                dims[dims.length - 1] = DimensionExpressions.add(tuple, DimensionExpressions.equalityCheck(tuple, dims[dims.length - 1]));
            }
            grid = grid.reshape(Shape.ofDimensions(dims));
        }

        var work = type == DataType.FLOAT64 || gridType == DataType.FLOAT64 || type.isIntegral()
                ? DataType.FLOAT64 : DataType.FLOAT32;
        var geometry = new Coordinates(work, padding, alignCorners);
        var one = new StaticDimension(1);
        Dimension spatial = one;
        int taps = switch (mode) {
            case NEAREST -> 1;
            case LINEAR -> 2;
            case CUBIC -> 4;
        };
        Tensor offsets = taps == 1 ? null : Tensor.iota(Shape.of(taps), 0, DataType.INT64).cast(work);
        if (mode == Mode.CUBIC) offsets = offsets.sub(geometry.one());

        Tensor keys = null, weight = null, valid = null;
        int tapAxes = 0;
        for (int axis = 0; axis < rank; axis++) {
            var dimension = image.dimension(axis + 2);
            spatial = DimensionExpressions.multiply(spatial, dimension);
            long known = dimension.staticSize().orElse(-1);
            var size = extent(data, axis + 2);
            var last = known >= 0 ? geometry.scalar(known - 1)
                    : cast(size.sub(ScalarValue.int64(1)), work);
            boolean singleton = known == 1 && !checkedTuple && (padding != Padding.ZEROS || alignCorners);
            var position = grid.select(-1, rank - 1 - axis);
            Tensor coordinate;
            if (singleton) {
                coordinate = Tensor.full(position.descriptor().shape(), ScalarValue.zero(work));
            } else {
                var normalized = cast(position, work);
                if (padding == Padding.REFLECTION && mode != Mode.NEAREST)
                    normalized = geometry.reflectNormalized(normalized);
                coordinate = geometry.source(geometry.denormalize(normalized, cast(size, work), last), last, mode);
            }
            boolean window = taps != 1 && !singleton;
            if (window) {
                // Each spatial axis contributes a sparse 1-D window. Broadcasting constructs
                // the Cartesian product only for the combined address and coefficient.
                for (int i = 0; i < tapAxes; i++) coordinate = coordinate.expandDims(-1);
                var base = coordinate.floor();
                var samples = base.expandDims(-1).add(offsets);
                var fraction = coordinate.sub(base).expandDims(-1);
                var factor = geometry.coefficient(mode, fraction, offsets);
                weight = weight == null ? factor : weight.expandDims(-1).mul(factor);
                coordinate = samples;
            } else {
                if (!singleton) coordinate = coordinate.round();
                for (int i = 0; i < tapAxes; i++) coordinate = coordinate.expandDims(-1);
            }

            Tensor index;
            if (padding == Padding.ZEROS && !singleton) {
                var inside = coordinate.greaterOrEqual(geometry.zero()).logicalAnd(coordinate.lessOrEqual(last));
                index = Tensor.where(inside, coordinate, geometry.zero()).cast(DataType.INT64);
                if (window && valid != null) valid = valid.expandDims(-1);
                valid = valid == null ? inside : valid.logicalAnd(inside);
            } else {
                index = singleton ? coordinate.cast(DataType.INT64) : geometry.paddedIndex(coordinate, last, mode);
            }
            if (keys == null) keys = index;
            else {
                if (window) keys = keys.expandDims(-1);
                keys = keys.mul(size).add(index);
            }
            if (window) tapAxes++;
        }

        var channels = image.dimension(1);
        var rows = data.reshape(Shape.ofDimensions(batch, channels, spatial)).permute(0, 2, 1);
        if (padding == Padding.ZEROS && spatial.staticSize().orElse(0) == 0) {
            // An empty input domain still has a valid dummy address, without padding the
            // data for any nonempty specialization of the same symbolic graph.
            var dummy = DimensionExpressions.rangeLength(spatial, 0, one, 0, 1);
            rows = Tensor.concat(1, rows, zero(Shape.ofDimensions(batch, dummy, channels), data.descriptor()));
            if (valid != null) keys = Tensor.where(valid, keys, integer(0));
        }
        // A sample addresses a whole channel row. Fold the batch coordinate
        // into that same address instead of gathering with a batched tuple.
        var stride = rows.descriptor().shape().dimension(1);
        if (batch.staticSize().orElse(-1) != 1) {
            var offsetsByBatch = Tensor.iota(Shape.ofDimensions(batch), 0, DataType.INT64).mul(extent(rows, 1));
            for (int axis = 1; axis < keys.descriptor().shape().rank(); axis++)
                offsetsByBatch = offsetsByBatch.expandDims(-1);
            keys = keys.add(offsetsByBatch);
        }
        rows = rows.reshape(Shape.ofDimensions(DimensionExpressions.multiply(batch, stride), channels));
        var sampled = rows.gather(keys, 0);
        if (weight != null) sampled = cast(sampled, work).mul(weight.expandDims(-1));
        if (valid != null) sampled = Tensor.where(valid.expandDims(-1), sampled, zero(Shape.scalar(), sampled.descriptor()));
        if (weight != null) {
            var axes = new int[tapAxes];
            for (int i = 0; i < tapAxes; i++) axes[i] = rank + 1 + i;
            sampled = narrow(cast(sampled.sum(axes), type), data.descriptor().narrowInteger().orElse(null));
        }
        var order = new int[image.rank()];
        order[1] = rank + 1;
        for (int i = 0; i < rank; i++) order[i + 2] = i + 1;
        return sampled.permute(order);
    }

    /**
     * Expresses the runtime-rank image and grid pullbacks as ordinary tensor operations.
     * The spatial axes and the Cartesian tap addresses are each represented by a single
     * dimension, so this composition does not need a different graph for each operand rank.
     */
    public static List<Tensor> portableVjp(Tensor data, Tensor grid, Tensor cotangent, Operation.RuntimeGridSample sampling) {
        var imageType = data.descriptor().dataType();
        var gridType = grid.descriptor().dataType();
        var work = imageType == DataType.FLOAT64 || gridType == DataType.FLOAT64 ? DataType.FLOAT64 : DataType.FLOAT32;
        if (!imageType.isFloating() || !gridType.isFloating()
                || !data.descriptor().hasSameElementType(cotangent.descriptor()))
            throw new IllegalArgumentException("GridSample pullback requires floating primals and a matching cotangent dtype");
        var geometry = new Coordinates(work, sampling.padding(), sampling.alignCorners());
        var zero = integer(0);
        var one = integer(1);
        var imageShape = RuntimeShapeOps.shape(data);
        var gridShape = RuntimeShapeOps.shape(grid);
        var seedShape = RuntimeShapeOps.shape(cotangent);
        var channels = RuntimeShapeOps.extent(data, 1);
        var rank = RuntimeShapeOps.extent(imageShape, 0).sub(integer(2));
        var gridSpatial = RuntimeShapeOps.shape(grid, 1, -1);
        var spatial = RuntimeShapeOps.shape(data, 2, Integer.MAX_VALUE);
        var spatialSize = spatial.prod();
        var points = gridSpatial.prod();
        var batch = RuntimeShapeOps.extent(data, 0);
        var expectedSeed = Tensor.concat(0, Tensor.stack(0, batch, channels), gridSpatial);
        var invalid = invalidGeometry(grid, sampling.padding(), rank, batch, spatialSize)
                .logicalOr(RuntimeShapeOps.extent(seedShape, 0).notEqualTo(rank.add(integer(2))))
                .logicalOr(seedShape.notEqualTo(expectedSeed).cast(DataType.INT64).sum().greaterThan(zero));
        var checked = IndexOps.checkedZero(invalid);
        batch = batch.add(checked);

        var rowCount = batch.mul(spatialSize);
        var imageMatrix = Tensor.stack(0, batch, channels, spatialSize);
        var rowShape = Tensor.stack(0, rowCount, channels);
        var gridMatrix = Tensor.stack(0, batch, points, rank);
        var gridRows = RuntimeShapeOps.reshape(grid, gridMatrix, true);
        var axes = RuntimeShapeOps.iota(rank, spatial.descriptor().shape());
        var reverseAxes = rank.sub(one).sub(axes);
        var positions = cast(gridRows.gather(reverseAxes, 2).permute(2, 0, 1), work);
        var size = cast(spatial, work).expandDims(1).expandDims(2);
        var last = cast(spatial.sub(one), work).expandDims(1).expandDims(2);
        var singleton = sampling.padding() != Padding.ZEROS || sampling.alignCorners()
                ? spatial.equalTo(one) : null;
        var singlePosition = singleton == null ? null : singleton.expandDims(1).expandDims(2);
        var mode = sampling.mode();
        int taps = switch (mode) {
            case NEAREST -> 1;
            case LINEAR -> 2;
            case CUBIC -> 4;
        };
        var radix = singleton == null ? spatial.mul(zero).add(integer(taps))
                : Tensor.where(singleton, one, integer(taps));
        var inactive = rowCount.equalTo(zero).logicalOr(channels.equalTo(zero)).logicalOr(points.equalTo(zero));
        var tapIds = RuntimeShapeOps.iota(Tensor.where(inactive, zero, radix.prod()));
        var digit = new TensorProducer(ElementwiseOperation.NumericBinary.TRUNCATE_DIVIDE,
                List.of(tapIds, radix.cumProd(0, true, true).expandDims(1))).output(0);
        var remainder = new TensorProducer(ElementwiseOperation.NumericBinary.MOD,
                List.of(digit, radix.expandDims(1))).output(0);
        var offsets = cast(remainder, work)
                .expandDims(1).expandDims(2);
        if (mode == Mode.CUBIC) offsets = offsets.sub(geometry.one());
        if (singlePosition != null) offsets = Tensor.where(singlePosition.expandDims(3), geometry.zero(), offsets);

        var normalized = sampling.padding() == Padding.REFLECTION && mode != Mode.NEAREST
                ? geometry.reflectNormalized(positions) : positions;
        var center = geometry.source(geometry.denormalize(normalized, size, last), last, mode);
        if (singlePosition != null) center = Tensor.where(singlePosition, geometry.zero(), center);
        Tensor factor = null;
        Tensor sample;
        if (mode == Mode.NEAREST) {
            sample = center.round().expandDims(3).add(offsets);
        } else {
            var base = center.floor();
            sample = base.expandDims(3).add(offsets);
            factor = geometry.coefficient(mode, center.sub(base).expandDims(3), offsets);
            if (singlePosition != null) factor = Tensor.where(singlePosition.expandDims(3), geometry.one(), factor);
        }

        Tensor index;
        Tensor valid = null;
        if (sampling.padding() == Padding.ZEROS) {
            var inside = sample.greaterOrEqual(geometry.zero()).logicalAnd(sample.lessOrEqual(last.expandDims(3)));
            index = Tensor.where(inside, sample, geometry.zero()).cast(DataType.INT64);
            valid = inside.cast(DataType.INT64).min(0).equalTo(one).expandDims(3);
        } else {
            index = geometry.paddedIndex(sample, last.expandDims(3), mode);
        }
        var strides = spatial.cumProd(0, true, true).expandDims(1).expandDims(2).expandDims(3);
        var byBatch = RuntimeShapeOps.iota(batch).mul(spatialSize).expandDims(1).expandDims(2);
        var addresses = index.mul(strides).sum(0).add(byBatch);
        var seed = RuntimeShapeOps.reshape(cotangent, Tensor.stack(0, batch, channels, points), true)
                .permute(0, 2, 1).expandDims(2);
        var weighted = factor == null ? seed.add(cast(tapIds.mul(zero), imageType).expandDims(1))
                : cast(cast(seed, work).mul(factor.prod(0).expandDims(3)), imageType);
        if (valid != null) weighted = Tensor.where(valid, weighted, Tensor.scalar(ScalarValue.zero(imageType)));
        // Gather's pullback accumulates half-format updates in FLOAT32 after rounding
        // each contribution to the dtype of the gathered image.
        var accumulator = imageType == DataType.FLOAT16 || imageType == DataType.BFLOAT16 ? DataType.FLOAT32 : imageType;
        var imageGrad = RuntimeShapeOps.full(rowShape, ScalarValue.zero(accumulator))
                .scatterNd(addresses.expandDims(3), cast(weighted, accumulator), ScatterReduction.ADD);
        imageGrad = RuntimeShapeOps.reshape(cast(imageGrad, imageType), Tensor.stack(0, batch, spatialSize, channels), true)
                .permute(0, 2, 1);
        imageGrad = RuntimeShapeOps.reshape(imageGrad, imageShape.add(checked), true, data.descriptor().shape());

        Tensor gridGrad;
        if (factor == null) {
            gridGrad = RuntimeShapeOps.full(gridShape.add(checked), ScalarValue.zero(gridType), grid.descriptor().shape());
        } else {
            var rows = RuntimeShapeOps.reshape(RuntimeShapeOps.reshape(data, imageMatrix, true).permute(0, 2, 1),
                    rowShape, true);
            var values = cast(rows.gather(addresses, 0), work);
            var upstream = cast(seed, work);
            if (valid != null) upstream = Tensor.where(valid, upstream, geometry.zero());
            // Products excluding the current axis must work even at an exact pixel center,
            // where one or more coefficients are zero. Do not divide by a coefficient.
            var otherAxes = factor.cumProd(0, true, false).mul(factor.cumProd(0, true, true));
            var factorSeed = upstream.mul(values).sum(3).expandDims(0).mul(otherAxes);
            if (!factorSeed.descriptor().equals(factor.descriptor()))
                factorSeed = RuntimeShapeOps.reshape(factorSeed, RuntimeShapeOps.shape(factor), true, factor.descriptor().shape());
            var adjoint = Autograd.vjp(factor, factorSeed, Set.of(positions)).get(positions);
            if (singlePosition != null) adjoint = Tensor.where(singlePosition, geometry.zero(), adjoint);
            adjoint = Tensor.where(inactive, geometry.zero(), adjoint);
            var restored = cast(adjoint.gather(reverseAxes, 0).permute(1, 2, 0), gridType);
            gridGrad = RuntimeShapeOps.reshape(restored, gridShape.add(checked), true, grid.descriptor().shape());
        }
        return List.of(imageGrad, gridGrad);
    }

    static Tensor sampleExtents(Tensor data, Tensor grid, Padding padding) {
        var rank = RuntimeShapeOps.extent(RuntimeShapeOps.shape(data), 0).sub(integer(2));
        var batch = RuntimeShapeOps.extent(data, 0);
        var spatial = padding == Padding.ZEROS ? null : RuntimeShapeOps.shape(data, 2, Integer.MAX_VALUE).prod();
        var invalid = invalidGeometry(grid, padding, rank, batch, spatial);
        return Tensor.concat(0, RuntimeShapeOps.shape(data, 0, 2), RuntimeShapeOps.shape(grid, 1, -1))
                .add(IndexOps.checkedZero(invalid));
    }

    private static Tensor invalidGeometry(Tensor grid, Padding padding, Tensor rank, Tensor batch, Tensor spatialSize) {
        var invalid = rank.lessThan(integer(1))
                .logicalOr(RuntimeShapeOps.extent(RuntimeShapeOps.shape(grid), 0).notEqualTo(rank.add(integer(2))))
                .logicalOr(RuntimeShapeOps.extent(grid, 0).notEqualTo(batch))
                .logicalOr(RuntimeShapeOps.extent(grid, -1).notEqualTo(rank));
        return padding == Padding.ZEROS ? invalid : invalid.logicalOr(spatialSize.equalTo(integer(0)));
    }

    private static Tensor checkedGridGeometry(Tensor data, Tensor grid, int spatialRank) {
        var dims = grid.descriptor().shape().dimensions().toArray(Dimension[]::new);
        var expected = new Tensor[dims.length];
        dims[0] = data.descriptor().shape().dimension(0);
        dims[dims.length - 1] = new StaticDimension(spatialRank);
        expected[0] = RuntimeShapeOps.extent(data, 0);
        for (int axis = 1; axis < dims.length - 1; axis++) expected[axis] = RuntimeShapeOps.extent(grid, axis);
        expected[dims.length - 1] = integer(spatialRank);
        // Runtime-rank refinements belong to this dataflow, not to public descriptor bindings.
        var extents = RuntimeShapeOps.requireMatchingExtents(RuntimeShapeOps.shape(grid), Tensor.stack(0, expected));
        return RuntimeShapeOps.reshape(grid, extents, true, Shape.ofDimensions(dims));
    }

    private record Coordinates(DataType type, Padding padding, boolean alignCorners) {
        Tensor zero() { return scalar(0); }
        Tensor one() { return scalar(1); }
        Tensor scalar(double value) { return Tensor.scalar(number(value)); }
        ScalarValue number(double value) {
            return type == DataType.FLOAT64 ? ScalarValue.float64(value) : ScalarValue.float32((float) value);
        }

        Tensor denormalize(Tensor normalized, Tensor size, Tensor last) {
            return alignCorners ? normalized.add(number(1)).mul(number(0.5)).mul(last)
                    : normalized.add(number(1)).mul(size).sub(number(1)).mul(number(0.5));
        }

        Tensor source(Tensor coordinate, Tensor last, Mode mode) {
            if (mode == Mode.NEAREST || padding == Padding.ZEROS) return coordinate;
            if (mode == Mode.LINEAR) return coordinate.maximum(zero()).minimum(last);
            if (padding == Padding.BORDER) {
                var lo = alignCorners ? zero() : scalar(-0.5);
                var hi = alignCorners ? last : last.add(number(0.5));
                return Tensor.where(coordinate.lessThan(lo), zero(), Tensor.where(coordinate.greaterThan(hi), last, coordinate));
            }
            return coordinate;
        }

        Tensor paddedIndex(Tensor index, Tensor last, Mode mode) {
            if (padding == Padding.REFLECTION) {
                index = switch (mode) {
                    case NEAREST -> reflect(index, last);
                    case LINEAR -> index;
                    case CUBIC -> reflectTap(index, last);
                };
            }
            return index.maximum(zero()).minimum(last).cast(DataType.INT64);
        }

        private Tensor reflectTap(Tensor index, Tensor last) {
            // The center has already been reflected. A cubic tap is at most two
            // positions beyond a boundary, so it needs no second periodic remainder.
            if (alignCorners) return last.sub(last.sub(index.abs()).abs()).abs();
            var left = Tensor.where(index.lessThan(zero()), index.neg().sub(number(1)), index);
            return Tensor.where(left.greaterThan(last), last.mul(number(2)).add(number(1)).sub(left), left);
        }

        private Tensor reflectNormalized(Tensor position) {
            // In normalized coordinates the reflection period is always four.
            // Power-of-two scaling gives the periodic fraction before any resize
            // multiplies it by the (possibly very large) source extent.
            var cycles = position.mul(number(0.25));
            var lane = cycles.sub(cycles.floor()).mul(number(4));
            var folded = Tensor.where(lane.lessOrEqual(one()), lane,
                    Tensor.where(lane.lessThan(scalar(3)), scalar(2).sub(lane), lane.sub(number(4))));
            return Tensor.where(position.lessThan(scalar(-1)).logicalOr(position.greaterThan(one())), folded, position);
        }

        private Tensor reflect(Tensor position, Tensor last) {
            var lo = alignCorners ? zero() : scalar(-0.5);
            var span = alignCorners ? last : last.add(number(1));
            var period = span.maximum(one()).mul(number(2));
            var offset = position.sub(lo).abs();
            var lane = new TensorProducer(ElementwiseOperation.NumericBinary.FMOD, List.of(offset, period)).output(0);
            var folded = lane.minimum(period.sub(lane)).add(lo);
            if (alignCorners) folded = Tensor.where(span.equalTo(zero()), zero(), folded);
            var hi = alignCorners ? last : last.add(number(0.5));
            return Tensor.where(position.lessThan(lo).logicalOr(position.greaterThan(hi)), folded, position);
        }

        Tensor coefficient(Mode mode, Tensor fraction, Tensor offsets) {
            if (mode == Mode.LINEAR) return Tensor.where(offsets.equalTo(zero()), one().sub(fraction), fraction);
            // Keys cubic convolution with a = -0.75, factored at the roots so that
            // exact centers and window boundaries retain exact coefficients.
            var x = fraction.sub(offsets).abs();
            var inner = x.mul(number(CUBIC_ALPHA + 2)).sub(number(CUBIC_ALPHA + 3)).mul(x).mul(x).add(number(1));
            var end = x.sub(number(2));
            var outer = x.sub(number(1)).mul(number(CUBIC_ALPHA)).mul(end).mul(end);
            return Tensor.where(x.lessThan(one()), inner, outer);
        }
    }

    private static Tensor rankView(Tensor operand, int rank) {
        // Check the actual rank independently of the operand's element count.
        var length = Tensor.full(Shape.of(1), ScalarValue.int64(rank));
        var extents = RuntimeShapeOps.reshape(RuntimeShapeOps.shape(operand), length, true, Shape.of(rank));
        return RuntimeShapeOps.reshape(operand, extents, true);
    }

    private static Tensor extent(Tensor data, int axis) {
        var known = data.descriptor().shape().dimension(axis).staticSize();
        return known.isPresent() ? integer(known.getAsLong())
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(data)).output(0).squeeze(0);
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    private static Tensor zero(Shape shape, TensorDescriptor type) {
        return narrow(Tensor.full(shape, ScalarValue.zero(type.dataType())), type.narrowInteger().orElse(null));
    }

    private static Tensor narrow(Tensor value, NarrowInteger format) {
        return format == null ? value : new TensorProducer(new IndexOperation.NarrowIntegerCast(format), List.of(value)).output(0);
    }

    private static Tensor cast(Tensor value, DataType type) {
        return value.descriptor().dataType() == type ? value : value.cast(type);
    }
}
