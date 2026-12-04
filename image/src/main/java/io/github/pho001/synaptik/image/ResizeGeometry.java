package io.github.pho001.synaptik.image;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.ops.ResizeOps;
import io.github.pho001.synaptik.tensor.ops.ResizeOps.Nearest;
import io.github.pho001.synaptik.tensor.ops.RuntimeShapeOps;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.util.ArrayList;
import java.util.List;

/** Concrete resize geometry used when controls and source extents are available on the host. */
public final class ResizeGeometry {
    private ResizeGeometry() {}

    /** Resizes in natural axis order when no subset is specified. */
    public static int[] allAxes(Shape shape) {
        var axes = new int[shape.rank()];
        for (int i = 0; i < axes.length; i++) axes[i] = i;
        return axes;
    }

    /** Normalizes negative axes, rejecting duplicates and preserving the supplied order. */
    public static int[] selectedAxes(Shape shape, int... selected) {
        var axes = new int[selected.length];
        var seen = new boolean[shape.rank()];
        for (int i = 0; i < axes.length; i++) {
            int axis = shape.normalizeAxis(selected[i]);
            require(!seen[axis], "Resize axes must be distinct");
            seen[axis] = true;
            axes[i] = axis;
        }
        return axes;
    }

    /** A concrete output shape and its nonidentity axes, shrinking before growing for host filtering. */
    public record Plan(Shape output, List<Axis> axes) {
        /** Copies the axis list so a plan can be reused. */
        public Plan { axes = List.copyOf(axes); }
    }

    /** The nominal scale can differ from {@code outputExtent / inputExtent} after rounding. */
    public record Axis(int index, long inputExtent, long outputExtent, double nominalScale,
                       ResizeOptions.Coordinates coordinates, boolean stretchSizes, boolean explicitScales,
                       double roiStart, double roiEnd) {
        /** Maps the output index to the original axis, before edge handling. */
        public double coordinate(long index) {
            return switch (coordinates) {
                case ASYMMETRIC -> divide(index);
                case TF_HALF_PIXEL -> divide(index + 0.5);
                case HALF_PIXEL -> divide(index + 0.5) - 0.5;
                case HALF_PIXEL_SYMMETRIC -> divide(index + 0.5) - 0.5
                        + (stretchSizes ? 0 : (inputExtent - outputExtent / nominalScale) * 0.5);
                case PYTORCH_HALF_PIXEL -> outputExtent <= 1 ? 0 : divide(index + 0.5) - 0.5;
                case ALIGN_CORNERS -> index * (inputExtent - 1.0)
                        / Math.max(1.0, (explicitScales ? inputExtent * nominalScale : outputExtent) - 1.0);
                case TF_CROP -> {
                    double t = outputExtent <= 1 ? 0.5 : (double) index / Math.max(1.0, outputExtent - 1.0);
                    yield (roiStart + t * (roiEnd - roiStart)) * (inputExtent - 1.0);
                }
            };
        }

        private double divide(double x) {
            // Preserve exact half ties for sizes; computing the reciprocal first can move the tie.
            return stretchSizes ? x * inputExtent / Math.max(1.0, outputExtent) : x / nominalScale;
        }

        /** Reports a crop coordinate that needs extrapolation instead of edge replication. */
        public boolean outside(double coordinate) {
            return coordinates == ResizeOptions.Coordinates.TF_CROP && (coordinate < 0 || coordinate > inputExtent - 1);
        }

        /** Rounds and clamps an in-bounds or edge-replicated coordinate to a source sample. */
        public long nearestIndex(double coordinate, Nearest mode) {
            double floor = Math.floor(coordinate);
            double selected = switch (mode) {
                case FLOOR -> floor;
                case CEIL -> Math.ceil(coordinate);
                case ROUND_PREFER_FLOOR -> coordinate - floor > 0.5 ? floor + 1 : floor;
                case ROUND_PREFER_CEIL -> coordinate - floor >= 0.5 ? floor + 1 : floor;
            };
            return Math.clamp((long) selected, 0, inputExtent - 1);
        }
    }

    /** Builds host geometry from one size for each axis. An empty ROI selects the full source. */
    public static Plan forSizes(Shape source, int[] axes, long[] sizes, double[] roi, ResizeOptions options) {
        return plan(source, selectedAxes(source, axes), sizes, null, roi, options);
    }

    /** Builds host geometry from one positive scale for each axis. An empty ROI selects the full source. */
    public static Plan forScales(Shape source, int[] axes, float[] scales, double[] roi, ResizeOptions options) {
        return plan(source, selectedAxes(source, axes), null, scales, roi, options);
    }

    /**
     * Builds a nearest-sample index vector for unshifted half-pixel coordinates.
     * {@code source} and {@code requested} are scalar INT64 extents; {@code scale} is
     * a scalar FLOAT32. Supply one target, or both targets and a scalar BOOL selector.
     */
    public static Tensor legacyNearestIndices(Tensor source, Tensor requested, Tensor scale, Tensor useScales, Nearest mode) {
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var in = source.cast(DataType.FLOAT64);
        var factor = scale == null ? null : scale.cast(DataType.FLOAT64);
        Tensor selected = requested;
        Tensor valid = requested == null ? null : requested.greaterOrEqual(zero)
                .logicalAnd(source.greaterThan(zero).logicalOr(requested.equalTo(zero)));
        if (factor != null) {
            var product = in.mul(factor);
            var unchanged = factor.equalTo(real(1));
            var width = Tensor.where(unchanged, source, product.cast(DataType.INT64));
            var scaleValid = factor.greaterThan(real(0)).logicalAnd(factor.lessThan(real(Double.POSITIVE_INFINITY)))
                    .logicalAnd(unchanged.logicalOr(product.lessThan(real(0x1p63))));
            selected = useScales == null ? width : Tensor.where(useScales, width, requested);
            valid = useScales == null ? scaleValid : Tensor.where(useScales, scaleValid, valid);
        }
        var width = RuntimeShapeOps.checkedIotaLength(Tensor.where(valid, selected, Tensor.scalar(ScalarValue.int64(-1))));
        var grid = RuntimeShapeOps.iota(width).cast(DataType.FLOAT64);
        var out = width.cast(DataType.FLOAT64);
        var bySize = requested == null ? null
                : coordinates(ResizeOptions.Coordinates.TF_HALF_PIXEL, grid, in, out, null, true, false, null, null);
        var byScale = factor == null ? null
                : coordinates(ResizeOptions.Coordinates.TF_HALF_PIXEL, grid, in, out, factor, false, true, null, null);
        var coordinates = useScales != null ? Tensor.where(useScales, byScale, bySize) : factor == null ? bySize : byScale;
        return ResizeOps.nearestIndices(coordinates, source.sub(ScalarValue.int64(1)), mode);
    }

    private static Plan plan(Shape source, int[] axes, long[] sizes, float[] scales, double[] roi, ResizeOptions options) {
        int count = axes.length;
        require((sizes == null ? scales.length : sizes.length) == count, "Invalid Resize target length");
        require(roi.length == 0 || roi.length == Math.multiplyExact(2, count), "Invalid Resize roi length");
        boolean stretchSizes = sizes != null && options.aspect() == ResizeOptions.Aspect.STRETCH;
        require(scales == null || options.aspect() == ResizeOptions.Aspect.STRETCH,
                "Resize aspect policy requires sizes, not scales");
        boolean uniform = sizes != null && !stretchSizes;
        double scale = 1;
        if (uniform) {
            scale = aspectSeed(options.aspect());
            for (int i = 0; i < count; i++) {
                long in = source.dimension(axes[i]).staticSize().orElseThrow();
                checkSize(in, sizes[i]);
                if (in != 0) scale = combineAspect(options.aspect(), scale, (double) sizes[i] / in);
            }
            if (!Double.isFinite(scale)) scale = 1; // All selected axes are empty.
        }
        var target = source.toLongArray();
        var plans = new ArrayList<Axis>(count);
        boolean crop = options.coordinates() == ResizeOptions.Coordinates.TF_CROP && roi.length != 0;
        for (int i = 0; i < count; i++) {
            int axis = axes[i];
            long in = target[axis], out;
            if (uniform) out = extent(in, scale, true);
            else if (stretchSizes) {
                out = sizes[i];
                checkSize(in, out);
                scale = in == 0 ? 1 : (double) out / in;
            } else {
                scale = scales[i];
                checkScale(scale, false);
                out = extent(in, scale, false);
            }
            target[axis] = out;
            double start = crop ? roi[i] : 0, end = crop ? roi[count + i] : 1;
            require(Double.isFinite(start) && Double.isFinite(end), "Resize crop ROI must be finite");
            if (in != out || scale != 1 || !identityCoordinates(options.coordinates(), start == 0 && end == 1))
                plans.add(new Axis(axis, in, out, scale, options.coordinates(), stretchSizes, scales != null, start, end));
        }
        if (options.interpolation() != ResizeOptions.Interpolation.NEAREST) {
            // Stable order within each group, keeping intermediate buffers bounded by the endpoints.
            plans.sort((left, right) -> Boolean.compare(left.outputExtent() > left.inputExtent(),
                                                       right.outputExtent() > right.inputExtent()));
        }
        return new Plan(Shape.of(target), plans);
    }

    // The symbolic path emits the same axis formulas into the tensor DAG instead of materializing a lattice.
    static Tensor coordinates(ResizeOptions.Coordinates mode, Tensor x, Tensor in, Tensor out, Tensor scale,
                              boolean stretchSizes, boolean explicitScales, Tensor start, Tensor end) {
        return switch (mode) {
            case ASYMMETRIC -> divide(x, in, out, scale, stretchSizes);
            case TF_HALF_PIXEL -> divide(x.add(0.5), in, out, scale, stretchSizes);
            case HALF_PIXEL -> divide(x.add(0.5), in, out, scale, stretchSizes).sub(0.5);
            case HALF_PIXEL_SYMMETRIC -> {
                var centered = divide(x.add(0.5), in, out, scale, stretchSizes).sub(0.5);
                yield stretchSizes ? centered : centered.add(in.sub(out.div(scale)).mul(0.5));
            }
            case PYTORCH_HALF_PIXEL -> Tensor.where(out.greaterThan(real(1)),
                    divide(x.add(0.5), in, out, scale, stretchSizes).sub(0.5), real(0));
            case ALIGN_CORNERS -> {
                var width = explicitScales ? in.mul(scale) : out;
                yield x.mul(in.sub(1.0)).div(width.sub(1.0).maximum(1.0));
            }
            case TF_CROP -> {
                var t = Tensor.where(out.greaterThan(real(1)), x.div(out.sub(1.0).maximum(1.0)), real(0.5));
                yield start.add(t.mul(end.sub(start))).mul(in.sub(1.0));
            }
        };
    }

    private static Tensor divide(Tensor x, Tensor in, Tensor out, Tensor scale, boolean stretchSizes) {
        return stretchSizes ? x.mul(in).div(out.maximum(1.0)) : x.div(scale);
    }

    static boolean identityCoordinates(ResizeOptions.Coordinates mode, boolean fullRoi) {
        return mode != ResizeOptions.Coordinates.TF_HALF_PIXEL && (mode != ResizeOptions.Coordinates.TF_CROP || fullRoi);
    }

    static double aspectSeed(ResizeOptions.Aspect aspect) {
        return aspect == ResizeOptions.Aspect.NOT_LARGER ? Double.POSITIVE_INFINITY : Double.NEGATIVE_INFINITY;
    }

    static double combineAspect(ResizeOptions.Aspect aspect, double left, double right) {
        return aspect == ResizeOptions.Aspect.NOT_LARGER ? Math.min(left, right) : Math.max(left, right);
    }

    static Tensor combineAspect(ResizeOptions.Aspect aspect, Tensor left, Tensor right) {
        return aspect == ResizeOptions.Aspect.NOT_LARGER ? left.minimum(right) : left.maximum(right);
    }

    static long extent(long input, double scale, boolean round) {
        if (input == 0 || scale == 1) return input;
        double width = input * scale + (round ? 0.5 : 0);
        require(width >= 0 && width < 0x1p63, "Invalid Resize output extent");
        return (long) width;
    }

    static void checkSize(long input, long requested) {
        require(requested >= 0, "Resize sizes must be nonnegative");
        require(input != 0 || requested == 0, "Cannot resize an empty input axis to a nonempty extent");
    }

    static void checkScale(double scale, boolean upsampleOnly) {
        require(Double.isFinite(scale) && (upsampleOnly ? scale >= 1 : scale > 0),
                upsampleOnly ? "Upsampling scales must be finite and at least 1" : "Resize scales must be finite and positive");
    }

    private static Tensor real(double value) { return Tensor.scalar(ScalarValue.float64(value)); }

    static void require(boolean ok, String message) {
        if (!ok) throw new IllegalArgumentException(message);
    }
}
