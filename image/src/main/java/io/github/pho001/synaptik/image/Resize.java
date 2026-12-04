package io.github.pho001.synaptik.image;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.CastValueConversions;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.ops.ResizeOps;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Optional;

import static io.github.pho001.synaptik.image.ResizeGeometry.require;

/** Dense separable image resizing; sampling is expressed with the tensor operations in {@link ResizeOps}. */
public final class Resize {
    private Resize() {}

    /** Exactly one way to specify target geometry: sizes or nominal scales. */
    public static final class Target {
        private final Request request;
        private Target(Request request) { this.request = request; }
    }

    private sealed interface Request permits Sizes, FixedScales, RuntimeScales {}

    private record Sizes(Tensor values, List<Dimension> dimensions) implements Request {
        Extent at(int index) {
            var dimension = dimensions == null ? null : dimensions.get(index);
            return new Extent(dimension, dimension instanceof StaticDimension fixed
                    ? integer(fixed.size()) : values.select(0, index));
        }
    }

    private record FixedScales(float[] values) implements Request {}
    private record RuntimeScales(Tensor values, boolean upsampleOnly) implements Request {}

    /** Sets independent target sizes from literal extents. */
    public static Target sizes(long... sizes) {
        return new Target(new Sizes(null, Arrays.stream(sizes).mapToObj(size -> (Dimension) new StaticDimension(size)).toList()));
    }

    /** Sets target sizes from the contents of an INT64 vector. */
    public static Target sizes(Tensor sizes) {
        return new Target(new Sizes(Objects.requireNonNull(sizes, "sizes"), null));
    }

    /**
     * Sets sizes proven to equal descriptor expressions. The vector must compute exactly the given
     * dimensions; using the proof avoids specializing on vector contents.
     */
    public static Target descriptorSizes(Tensor sizes, List<Dimension> dimensions) {
        return new Target(new Sizes(Objects.requireNonNull(sizes, "sizes"), List.copyOf(dimensions)));
    }

    /** Sets literal nominal scales. Positive scales below one downsample. */
    public static Target scales(float... scales) {
        float[] values = scales.clone();
        for (float scale : values) ResizeGeometry.checkScale(scale, false);
        return new Target(new FixedScales(values));
    }

    /** Sets nominal scales from the contents of a FLOAT32 vector. */
    public static Target scales(Tensor scales) {
        return new Target(new RuntimeScales(Objects.requireNonNull(scales, "scales"), false));
    }

    /** Sets nominal scales from a FLOAT32 vector, rejecting scales less than one at runtime. */
    public static Target upscales(Tensor scales) {
        return new Target(new RuntimeScales(Objects.requireNonNull(scales, "scales"), true));
    }

    /**
     * A dense resize expression and the new dimensions whose values require graph staging.
     * The list may include an intermediate antialias lattice extent, not just output axes.
     */
    public record Plan(Tensor output, List<Dimension> runtimeExtents) {
        /** Copies the list of runtime extents. */
        public Plan { runtimeExtents = List.copyOf(runtimeExtents); }
    }

    /** Resizes all axes using the full source region. */
    public static Tensor resize(Tensor input, Target target, ResizeOptions options) {
        return resize(input, target, Optional.empty(), options);
    }

    /** Resizes all axes with the supplied crop region, or the full source if absent. */
    public static Tensor resize(Tensor input, Target target, Optional<Tensor> roi, ResizeOptions options) {
        return resize(input, target, roi, options, ResizeGeometry.allAxes(input.descriptor().shape()));
    }

    /**
     * Resizes exactly the supplied axes, in order. An absent or empty crop vector uses the full
     * source. Otherwise it contains the start coordinates followed by the end coordinates in
     * the same axis order, with 0 and 1 denoting the two source ends. Values may lie outside that range.
     */
    public static Tensor resize(Tensor input, Target target, Optional<Tensor> roi, ResizeOptions options, int... axes) {
        return plan(input, target, roi, options, axes).output();
    }

    /** Builds a resize expression and reports its runtime extents for embedding in other graphs. */
    public static Plan plan(Tensor input, Target target, Optional<Tensor> region, ResizeOptions options, int... axes) {
        var descriptor = input.descriptor();
        var shape = descriptor.shape();
        axes = ResizeGeometry.selectedAxes(shape, axes);
        int count = axes.length;
        var request = checkedTarget(target.request, count, options);
        var roi = cropRegion(region.orElse(null), count, options);
        if (count == 0) return new Plan(input, List.of());
        var source = new Extent[count];
        for (int i = 0; i < count; i++) source[i] = sourceExtent(input, axes[i]);
        boolean explicitScales = !(request instanceof Sizes);
        boolean stretchSizes = !explicitScales && options.aspect() == ResizeOptions.Aspect.STRETCH;
        var uniform = !explicitScales && !stretchSizes ? aspectScale(source, (Sizes) request, options.aspect()) : null;
        var runtimeExtents = new ArrayList<Dimension>();
        var filter = options.filter();
        Tensor result = input, extrapolated = null;
        for (int i = 0; i < count; i++) {
            int axis = axes[i];
            var in = source[i];
            Extent out;
            Scale scale;
            if (uniform != null) {
                scale = uniform.scale;
                out = aspectExtent(in, scale, uniform.valid);
            } else if (request instanceof Sizes sizes) {
                out = sizes.at(i);
                if (in.fixed() >= 0 && out.fixed() >= 0) ResizeGeometry.checkSize(in.fixed(), out.fixed());
                if (in.fixed() <= 0 && out.dimension == null) {
                    var valid = out.scalar.equalTo(integer(0));
                    if (in.fixed() < 0) valid = valid.logicalOr(in.scalar.greaterThan(integer(0)));
                    out = new Extent(null, Tensor.where(valid, out.scalar, integer(-1)));
                }
                scale = sizeScale(in, out);
            } else if (request instanceof FixedScales fixed) {
                scale = Scale.of(fixed.values[i]);
                out = scaleExtent(in, scale, null);
            } else {
                var runtime = (RuntimeScales) request;
                var value = runtime.values.select(0, i).cast(DataType.FLOAT64);
                var valid = (runtime.upsampleOnly ? value.greaterOrEqual(real(1)) : value.greaterThan(real(0)))
                        .logicalAnd(value.lessThan(real(Double.POSITIVE_INFINITY)));
                scale = new Scale(value, Double.NaN);
                out = scaleExtent(in, scale, valid);
            }
            if (scale.literal == 1 && in.dimension.equals(out.dimension)
                    && ResizeGeometry.identityCoordinates(options.coordinates(), roi == null)) continue;
            var positions = out.range(runtimeExtents);
            if (out.fixed() == 0) {
                result = result.gather(positions, axis);
                continue;
            }
            var last = in.scalar.sub(ScalarValue.int64(1));
            var start = roi == null ? real(0) : roi.select(0, i).cast(DataType.FLOAT64);
            var end = roi == null ? real(1) : roi.select(0, i + count).cast(DataType.FLOAT64);
            var coordinates = ResizeGeometry.coordinates(options.coordinates(), positions.cast(DataType.FLOAT64),
                    in.scalar.cast(DataType.FLOAT64), out.scalar.cast(DataType.FLOAT64), scale.value,
                    stretchSizes, explicitScales, start, end);
            if (options.coordinates() == ResizeOptions.Coordinates.TF_CROP) {
                var outside = coordinates.lessThan(real(0)).logicalOr(coordinates.greaterThan(last.cast(DataType.FLOAT64)));
                var mask = ResizeOps.align(outside, axis, shape.rank());
                extrapolated = extrapolated == null ? mask : extrapolated.logicalOr(mask);
                coordinates = Tensor.where(outside, real(0), coordinates);
            }
            if (filter == null) result = ResizeOps.nearest(result, axis, coordinates, last, options.nearest());
            else {
                var filterScale = options.antialias() && !(scale.literal >= 1) ? scale.value.minimum(1.0) : null;
                var taps = filterTaps(filter.radius(), filterScale, scale.literal, in, out, stretchSizes, runtimeExtents);
                if (result.descriptor().dataType() != DataType.FLOAT64) result = result.cast(DataType.FLOAT64);
                result = ResizeOps.interpolate(result, axis, coordinates, last, taps, filter,
                        options.cubicCoefficient(), filterScale, options.excludeOutside());
            }
        }
        if (extrapolated != null) {
            var resultType = result.descriptor().dataType();
            double value = resultType.isIntegral() ? Math.rint(options.extrapolation()) : options.extrapolation();
            var scalar = CastValueConversions.convert(ScalarValue.float64(value), resultType);
            result = Tensor.where(extrapolated, Tensor.scalar(scalar), result);
        }
        return new Plan(restoreType(result, descriptor.dataType()), runtimeExtents);
    }

    private static Request checkedTarget(Request target, int count, ResizeOptions options) {
        require(target instanceof Sizes || options.aspect() == ResizeOptions.Aspect.STRETCH,
                "Resize aspect policy requires sizes, not scales");
        return switch (target) {
            case Sizes sizes -> {
                if (sizes.dimensions != null) require(sizes.dimensions.size() == count, "Invalid Resize sizes length");
                if (sizes.values == null) yield sizes;
                var values = checkedVector(sizes.values, DataType.INT64, count, "sizes");
                yield values == sizes.values ? sizes : new Sizes(values, sizes.dimensions);
            }
            case FixedScales scales -> {
                require(scales.values.length == count, "Invalid Resize scales length");
                yield scales;
            }
            case RuntimeScales scales -> {
                var values = checkedVector(scales.values, DataType.FLOAT32, count, "scales");
                yield values == scales.values ? scales : new RuntimeScales(values, scales.upsampleOnly);
            }
        };
    }

    private static Tensor cropRegion(Tensor vector, int count, ResizeOptions options) {
        if (vector == null) return null;
        var descriptor = vector.descriptor();
        var type = descriptor.dataType();
        require(!descriptor.hasLogicalFormat()
                        && (type == DataType.FLOAT16 || type == DataType.FLOAT32 || type == DataType.FLOAT64),
                "Resize roi requires FLOAT16, FLOAT32 or FLOAT64");
        var shape = descriptor.shape();
        require(shape.rank() == 1, "Resize roi must be a vector");
        int required = Math.multiplyExact(2, count);
        var length = shape.dimension(0).staticSize();
        if (length.isPresent()) {
            long size = length.getAsLong();
            require(size == 0 || size == required, "Invalid Resize roi length");
            return size == 0 || options.coordinates() != ResizeOptions.Coordinates.TF_CROP ? null : vector;
        }
        if (count == 0 || options.coordinates() != ResizeOptions.Coordinates.TF_CROP) return null;
        var actual = RuntimeShapeOps.extent(vector, 0);
        var valid = actual.equalTo(integer(0)).logicalOr(actual.equalTo(integer(required)));
        var checked = RuntimeShapeOps.checkedIotaLength(Tensor.where(valid, integer(0), integer(-1)));
        // The first required elements are either the supplied region or the full source.
        var padded = Tensor.concat(0, vector.cast(DataType.FLOAT64),
                Tensor.full(Shape.of(count), ScalarValue.float64(0)), Tensor.full(Shape.of(count), ScalarValue.float64(1)));
        return padded.gather(Tensor.iota(Shape.of(required), 0, DataType.INT64).add(checked), 0);
    }

    private static Tensor checkedVector(Tensor vector, DataType type, int count, String name) {
        var descriptor = vector.descriptor();
        require(descriptor.dataType() == type && !descriptor.hasLogicalFormat(), "Resize " + name + " requires " + type);
        return checkedLength(vector, count, name);
    }

    private static Tensor checkedLength(Tensor vector, int count, String name) {
        var shape = vector.descriptor().shape();
        require(shape.rank() == 1, "Resize " + name + " must be a vector");
        var length = shape.dimension(0).staticSize();
        require(length.orElse(count) == count, "Invalid Resize " + name + " length");
        // Reshape checks the actual vector length when the graph is specialized.
        return length.isPresent() ? vector : vector.reshape(Shape.of(count));
    }

    private record Extent(Dimension dimension, Tensor scalar) {
        long fixed() { return dimension instanceof StaticDimension known ? known.size() : -1; }

        Tensor range(List<Dimension> runtimeExtents) {
            return dimension == null ? runtimeIndices(scalar, runtimeExtents)
                    : Tensor.iota(Shape.ofDimensions(dimension), 0, DataType.INT64);
        }
    }

    private record Scale(Tensor value, double literal) {
        static Scale of(double literal) { return new Scale(real(literal), literal); }
    }

    private record Uniform(Scale scale, Tensor valid) {}

    private static Tensor runtimeIndices(Tensor extent, List<Dimension> runtimeExtents) {
        var dimension = DimensionExpressions.unknown(0, Optional.empty());
        runtimeExtents.add(dimension);
        return new TensorProducer(new Operation.IotaFromSize(Shape.ofDimensions(dimension)), List.of(extent.expandDims(0))).output(0);
    }

    private static Tensor filterTaps(int radius, Tensor filterScale, double knownScale, Extent in, Extent out,
                                     boolean stretchSizes, List<Dimension> runtimeExtents) {
        if (filterScale == null || !Double.isNaN(knownScale)) {
            long half = filterScale == null ? radius : (long) Math.ceil(radius / knownScale);
            return Tensor.iota(Shape.of(Math.multiplyExact(half, 2)), 0, DataType.INT64).add(ScalarValue.int64(1 - half));
        }
        if (stretchSizes && out.fixed() > 0) {
            // A descriptor-only upper bound avoids staging when only the source descriptor varies.
            var bound = DimensionExpressions.ceilingDivide(DimensionExpressions.multiply(in.dimension, radius), out.fixed());
            var half = DimensionExpressions.addConstant(bound, radius);
            var width = DimensionExpressions.multiply(half, 2);
            var offset = in.scalar.mul(ScalarValue.int64(radius)).add(ScalarValue.int64(out.fixed() - 1))
                    .div(ScalarValue.int64(out.fixed())).add(ScalarValue.int64(radius));
            return Tensor.iota(Shape.ofDimensions(width), 0, DataType.INT64).add(integer(1).sub(offset));
        }
        var half = real(radius).div(Tensor.where(out.scalar.greaterThan(integer(0)), filterScale, real(1))).ceil().cast(DataType.INT64);
        return runtimeIndices(half.mul(ScalarValue.int64(2)), runtimeExtents).add(integer(1).sub(half));
    }

    private static Extent sourceExtent(Tensor input, int axis) {
        var dimension = input.descriptor().shape().dimension(axis);
        return new Extent(dimension, dimension instanceof StaticDimension fixed ? integer(fixed.size())
                : new TensorProducer(new IndexOperation.ShapeOf(axis, axis + 1), List.of(input)).output(0).squeeze(0));
    }

    private static Scale sizeScale(Extent in, Extent out) {
        if (in.dimension.equals(out.dimension)) return Scale.of(1);
        if (in.fixed() > 0 && out.fixed() >= 0) return Scale.of((double) out.fixed() / in.fixed());
        return new Scale(out.scalar.cast(DataType.FLOAT64).div(in.scalar.cast(DataType.FLOAT64).maximum(1.0)), Double.NaN);
    }

    private static Uniform aspectScale(Extent[] source, Sizes sizes, ResizeOptions.Aspect aspect) {
        double seed = ResizeGeometry.aspectSeed(aspect);
        var scale = Scale.of(seed);
        Tensor valid = null;
        for (int i = 0; i < source.length; i++) {
            var in = source[i];
            var out = sizes.at(i);
            long fixedIn = in.fixed(), fixedOut = out.fixed();
            if (fixedIn >= 0 && fixedOut >= 0) ResizeGeometry.checkSize(fixedIn, fixedOut);
            if (out.dimension == null || fixedIn <= 0 && fixedOut != 0 && !in.dimension.equals(out.dimension)) {
                var axisValid = in.scalar.greaterThan(integer(0)).logicalOr(out.scalar.equalTo(integer(0)));
                if (out.dimension == null) axisValid = axisValid.logicalAnd(out.scalar.greaterOrEqual(integer(0)));
                valid = valid == null ? axisValid : valid.logicalAnd(axisValid);
            }
            // A zero-to-zero axis does not bound the scale; there is no ratio on that axis.
            if (fixedIn == 0) continue;
            var next = sizeScale(in, out);
            if (fixedIn < 0) next = new Scale(Tensor.where(in.scalar.equalTo(integer(0)), real(seed), next.value), Double.NaN);
            if (!Double.isNaN(scale.literal) && !Double.isNaN(next.literal)) {
                scale = Scale.of(ResizeGeometry.combineAspect(aspect, scale.literal, next.literal));
            } else {
                scale = new Scale(ResizeGeometry.combineAspect(aspect, scale.value, next.value), Double.NaN);
            }
        }
        if (Double.isNaN(scale.literal)) scale = new Scale(Tensor.where(scale.value.equalTo(real(seed)), real(1), scale.value), Double.NaN);
        else if (scale.literal == seed) scale = Scale.of(1);
        return new Uniform(scale, valid);
    }

    private static Extent aspectExtent(Extent in, Scale scale, Tensor valid) {
        if (valid == null) {
            if (scale.literal == 1 || in.fixed() == 0) return in;
            if (in.fixed() >= 0 && !Double.isNaN(scale.literal))
                return fixedExtent(ResizeGeometry.extent(in.fixed(), scale.literal, true));
        }
        var rounded = in.scalar.cast(DataType.FLOAT64).mul(scale.value).add(0.5);
        var representable = rounded.lessThan(real(0x1p63));
        var result = Tensor.where(scale.value.equalTo(real(1)), in.scalar,
                Tensor.where(representable, rounded.floor().cast(DataType.INT64), integer(-1)));
        if (valid != null) result = Tensor.where(valid, result, integer(-1));
        return new Extent(null, result);
    }

    private static Extent scaleExtent(Extent in, Scale scale, Tensor valid) {
        if (scale.literal == 1) return in;
        if (!Double.isNaN(scale.literal)) {
            if (in.fixed() >= 0) return fixedExtent(ResizeGeometry.extent(in.fixed(), scale.literal, false));
            var dimension = scaledDimension(in.dimension, (float) scale.literal);
            if (dimension instanceof StaticDimension fixed) return fixedExtent(fixed.size());
            var width = in.scalar.cast(DataType.FLOAT64).mul(scale.value);
            return dimension == null ? new Extent(null, checkedFloor(width, width.lessThan(real(0x1p63))))
                    : new Extent(dimension, width.floor().cast(DataType.INT64));
        }
        var width = in.scalar.cast(DataType.FLOAT64).mul(scale.value);
        var representable = valid.logicalAnd(width.lessThan(real(0x1p63)));
        return new Extent(null, checkedFloor(width, representable));
    }

    private static Tensor checkedFloor(Tensor width, Tensor valid) {
        return Tensor.where(valid, width.floor().cast(DataType.INT64), integer(-1));
    }

    private static Extent fixedExtent(long width) { return new Extent(new StaticDimension(width), integer(width)); }

    private static Dimension scaledDimension(Dimension input, float scale) {
        // A FLOAT32 constant is an exact binary rational, including subnormal scales.
        int bits = Float.floatToRawIntBits(scale);
        int exponent = (bits >>> 23) & 0xff;
        long numerator = (bits & 0x7fffff) | (exponent == 0 ? 0 : 0x800000);
        int trailing = Long.numberOfTrailingZeros(numerator);
        numerator >>>= trailing;
        int power = (exponent == 0 ? -149 : exponent - 150) + trailing;
        if (power >= 0) {
            if (power >= Long.numberOfLeadingZeros(numerator)) return null;
            return DimensionExpressions.multiply(input, numerator << power);
        }
        if (power < -62) return scale <= 0x1p-63 ? new StaticDimension(0) : null;
        return DimensionExpressions.floorDivide(DimensionExpressions.multiply(input, numerator), 1L << -power);
    }

    private static Tensor restoreType(Tensor data, DataType type) {
        if (data.descriptor().dataType() == type) return data;
        if (type == DataType.INT32) return data.round().maximum(Integer.MIN_VALUE).minimum(Integer.MAX_VALUE).cast(type);
        if (type == DataType.INT64) {
            // FLOAT64 cannot represent the signed upper bound as an exact value before Cast.
            var rounded = data.round();
            var cast = rounded.maximum(-0x1p63).minimum(Math.nextDown(0x1p63)).cast(type);
            return Tensor.where(rounded.greaterOrEqual(real(0x1p63)), integer(Long.MAX_VALUE), cast);
        }
        return data.cast(type);
    }

    private static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }
    private static Tensor real(double value) { return Tensor.scalar(ScalarValue.float64(value)); }
}
