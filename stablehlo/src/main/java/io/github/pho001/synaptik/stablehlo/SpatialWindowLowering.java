package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.PoolLattice;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.StringJoiner;

/** Whole-image window extraction, overlap addition, and native window reductions. */
final class SpatialWindowLowering {
    private SpatialWindowLowering() {}

    static MlirContext.Value lower(MlirContext c, SpatialOperation operation, MlirContext.Value input,
            TensorDescriptor out) {
        return switch (operation) {
            case SpatialOperation.UnfoldAxis p -> unfoldAxis(c, input, out, p);
            case SpatialOperation.FoldAxis p -> foldAxis(c, input, out, p);
            case SpatialOperation.Unfold2d p -> unfold(c, input, out, geometry(p.window()), ScalarValue.zero(input.dataType()));
            case SpatialOperation.PaddedUnfold2d p -> unfold(c, input, out, geometry(p.window()), p.paddingValue());
            case SpatialOperation.Unfold3d p -> unfold(c, input, out, geometry(p.window()), ScalarValue.zero(input.dataType()));
            case SpatialOperation.PaddedUnfold3d p -> unfold(c, input, out, geometry(p.window()), p.paddingValue());
            case SpatialOperation.Fold2d p -> fold(c, input, out, geometry(p.window()));
            case SpatialOperation.Fold3d p -> fold(c, input, out, geometry(p.window()));
            case SpatialOperation.MaxPool2d p -> pool(c, input, out, geometry(p.geometry()), true);
            case SpatialOperation.MaxPool3d p -> pool(c, input, out, geometry(p.geometry()), true);
            case SpatialOperation.AveragePool2d p -> pool(c, input, out, geometry(p.geometry()), false);
            case SpatialOperation.AveragePool3d p -> pool(c, input, out, geometry(p.geometry()), false);
            case SpatialOperation.DescriptorPool p -> descriptorPool(c, input, out, p, null).getFirst();
            case SpatialOperation.WindowSum2d p -> windowSum(c, input, out, geometry(p.window()), false);
            case SpatialOperation.WindowSum3d p -> windowSum(c, input, out, geometry(p.window()), false);
            case SpatialOperation.WindowSum2dTranspose p -> windowSum(c, input, out, geometry(p.window()), true);
            case SpatialOperation.WindowSum3dTranspose p -> windowSum(c, input, out, geometry(p.window()), true);
            default -> throw new IllegalArgumentException("Not a spatial window operation: " + operation);
        };
    }

    /** Inputs are [primal input, pooled cotangent/input tangent], respectively. */
    static MlirContext.Value lowerAdjoint(MlirContext c, SpatialOperation operation,
            List<MlirContext.Value> inputs, TensorDescriptor out) {
        return switch (operation) {
            case SpatialOperation.MaxPool2dGrad p -> poolAdjoint(c, inputs, out, geometry(p.geometry()), false);
            case SpatialOperation.MaxPool3dGrad p -> poolAdjoint(c, inputs, out, geometry(p.geometry()), false);
            case SpatialOperation.MaxPool2dGather p -> poolAdjoint(c, inputs, out, geometry(p.geometry()), true);
            case SpatialOperation.MaxPool3dGather p -> poolAdjoint(c, inputs, out, geometry(p.geometry()), true);
            default -> throw new IllegalArgumentException("Not a maximum pool adjoint: " + operation);
        };
    }

    private static MlirContext.Value poolAdjoint(MlirContext c, List<MlirContext.Value> inputs,
            TensorDescriptor out, Geometry g, boolean gather) {
        MlirContext.Value primal = inputs.getFirst();
        MlirContext.Value source = c.convert(inputs.get(1), MlirContext.workType(out.dataType()));
        Shape pooled = gather ? out.shape() : source.shape();
        if (empty(primal.shape()) || empty(pooled)) return c.zero(source.dataType(), out.shape());
        MlirContext.Value winners = poolWinners(c, primal, pooled, g);
        long count = primal.shape().elementCount();
        if (gather) {
            MlirContext.Value selected = NativeIndexing.gatherFlat(c, c.reshape(source, Shape.of(count)), winners);
            MlirContext.Value limit = winners.dataType() == DataType.INT32
                    ? c.scalar(ScalarValue.int32((int) count)) : c.integer(count);
            MlirContext.Value valid = c.compare("LT", winners, limit);
            return c.select(valid, selected, c.zero(source.dataType(), pooled));
        }
        return c.reshape(NativeIndexing.scatterFlat(c, c.zero(source.dataType(), Shape.of(count)),
                c.reshape(winners, Shape.of(pooled.elementCount())),
                c.reshape(source, Shape.of(pooled.elementCount())), ScatterReduction.ADD, false), out.shape());
    }

    /**
     * One winner per output, not an expanded kernel-by-output tensor. Invalid windows retain
     * an out-of-bounds sentinel, which scatter drops and gather masks. The ordinal only
     * resolves finite equal values (including signed zeros); NaN winner order is unspecified.
     */
    private static MlirContext.Value poolWinners(MlirContext c, MlirContext.Value primal,
            Shape output, Geometry g) {
        var work = c.work(primal);
        return poolWinners(c, work, output, windowAttributes(primal.shape(), output, g),
                primal.shape().elementCount() <= Integer.MAX_VALUE ? DataType.INT32 : DataType.INT64,
                maximumPadding(work.dataType())).get(1);
    }

    private static List<MlirContext.Value> poolWinners(MlirContext c, MlirContext.Value value,
            Shape output, String attributes, DataType indexType, ScalarValue pad) {
        long count = value.shape().elementCount();
        MlirContext.Value indices = c.reshape(c.iota(Shape.of(count), 0, indexType), value.shape());
        MlirContext.Value sentinel = indexType == DataType.INT32
                ? c.scalar(ScalarValue.int32((int) count)) : c.integer(count);
        var operands = List.of(value, indices, c.scalar(pad), sentinel);
        var results = List.of(c.freshRaw(value.elementType(), output), c.freshRaw(indices.elementType(), output));
        c.line(c.names(results) + " = \"stablehlo.reduce_window\"(" + c.names(operands) + ") ({");
        c.indent();
        MlirContext.Value a = c.freshRaw(value.elementType(), Shape.scalar());
        MlirContext.Value ai = c.freshRaw(indices.elementType(), Shape.scalar());
        MlirContext.Value b = c.freshRaw(value.elementType(), Shape.scalar());
        MlirContext.Value bi = c.freshRaw(indices.elementType(), Shape.scalar());
        c.line("^bb0(" + c.bindings(List.of(a, ai, b, bi)) + "):");
        c.indent();
        MlirContext.Value limit = indexType == DataType.INT32
                ? c.scalar(ScalarValue.int32((int) count)) : c.integer(count);
        MlirContext.Value aValid = c.compare("LT", ai, limit);
        MlirContext.Value bValid = c.compare("LT", bi, limit);
        MlirContext.Value firstEqual = c.binary("or", c.compare("NE", a, b), c.compare("LE", ai, bi));
        MlirContext.Value ge = c.binary("and", c.compare("GE", a, b), firstEqual);
        MlirContext.Value chooseA = c.binary("and", aValid, c.binary("or", c.unary("not", bValid), ge));
        c.returnValues(List.of(c.select(chooseA, a, b), c.select(chooseA, ai, bi)));
        c.dedent();
        c.dedent();
        c.line("}) {" + attributes + "} : "
                + c.types(operands) + " -> " + c.types(results));
        return results;
    }

    private record Geometry(long[] kernel, long[] stride, long[] padding, long[] dilation, boolean ceil) {
        long kernelCount() {
            long count = 1;
            for (long extent : kernel) count = Math.multiplyExact(count, extent);
            return count;
        }

        long[] positions(Shape image) {
            long[] result = new long[kernel.length];
            for (int a = 0; a < result.length; a++) {
                long effective = Math.addExact(Math.multiplyExact(dilation[a], kernel[a] - 1), 1);
                long numerator = Math.subtractExact(Math.addExact(MlirContext.dim(image, a + 2),
                        Math.multiplyExact(2, padding[a])), effective);
                result[a] = numerator / stride[a] + 1 + (ceil && numerator % stride[a] != 0 ? 1 : 0);
            }
            return result;
        }

        long[] sample(long linear) {
            long[] result = new long[kernel.length];
            for (int a = result.length - 1; a >= 0; a--) {
                result[a] = linear % kernel[a];
                linear /= kernel[a];
            }
            return result;
        }
    }

    private static Geometry geometry(Window2dAttrs g) {
        return new Geometry(new long[]{g.kernelHeight(), g.kernelWidth()},
                new long[]{g.strideHeight(), g.strideWidth()}, new long[]{g.paddingHeight(), g.paddingWidth()},
                new long[]{g.dilationHeight(), g.dilationWidth()}, g.ceilMode());
    }

    private static Geometry geometry(Window3dAttrs g) {
        return new Geometry(new long[]{g.kernelDepth(), g.kernelHeight(), g.kernelWidth()},
                new long[]{g.strideDepth(), g.strideHeight(), g.strideWidth()},
                new long[]{g.paddingDepth(), g.paddingHeight(), g.paddingWidth()},
                new long[]{g.dilationDepth(), g.dilationHeight(), g.dilationWidth()}, g.ceilMode());
    }

    private static Geometry geometry(MaxPool2dAttrs g) {
        return geometry(new Window2dAttrs(g.kernelHeight(), g.kernelWidth(), g.strideHeight(), g.strideWidth(),
                g.paddingHeight(), g.paddingWidth(), g.dilationHeight(), g.dilationWidth(), g.ceilMode()));
    }

    private static Geometry geometry(MaxPool3dAttrs g) {
        return geometry(new Window3dAttrs(g.kernelDepth(), g.kernelHeight(), g.kernelWidth(),
                g.strideDepth(), g.strideHeight(), g.strideWidth(), g.paddingDepth(), g.paddingHeight(), g.paddingWidth(),
                g.dilationDepth(), g.dilationHeight(), g.dilationWidth(), g.ceilMode()));
    }

    private static Geometry geometry(AveragePool2dAttrs g) {
        return geometry(new Window2dAttrs(g.kernelHeight(), g.kernelWidth(), g.strideHeight(), g.strideWidth(),
                g.paddingHeight(), g.paddingWidth(), g.dilationHeight(), g.dilationWidth(), g.ceilMode()));
    }

    private static Geometry geometry(AveragePool3dAttrs g) {
        return geometry(new Window3dAttrs(g.kernelDepth(), g.kernelHeight(), g.kernelWidth(),
                g.strideDepth(), g.strideHeight(), g.strideWidth(), g.paddingDepth(), g.paddingHeight(), g.paddingWidth(),
                g.dilationDepth(), g.dilationHeight(), g.dilationWidth(), g.ceilMode()));
    }

    private static boolean empty(Shape shape) {
        for (long extent : MlirContext.dims(shape)) if (extent == 0) return true;
        return false;
    }

    private static long[] ones(int rank) {
        long[] result = new long[rank];
        Arrays.fill(result, 1);
        return result;
    }

    private static MlirContext.Value unfoldAxis(MlirContext c, MlirContext.Value x, TensorDescriptor out,
            SpatialOperation.UnfoldAxis p) {
        if (empty(out.shape())) return c.zero(out.dataType(), out.shape());
        int rank = x.shape().rank(), axis = x.shape().normalizeAxis(p.axis());
        long[] expanded = MlirContext.dims(out.shape());
        expanded[rank] = 1;
        var samples = new ArrayList<MlirContext.Value>();
        for (long k = 0; k < p.size(); k++) {
            long[] starts = new long[rank], limits = MlirContext.dims(x.shape()), strides = ones(rank);
            starts[axis] = k;
            limits[axis] = Math.addExact(k, Math.addExact(Math.multiplyExact(MlirContext.dim(out.shape(), axis) - 1, p.step()), 1));
            strides[axis] = p.step();
            samples.add(c.reshape(c.slice(x, starts, limits, strides), Shape.of(expanded)));
        }
        return c.concatenate(samples, rank);
    }
    private static MlirContext.Value foldAxis(MlirContext c, MlirContext.Value original, TensorDescriptor out,
            SpatialOperation.FoldAxis p) {
        MlirContext.Value x = c.work(original);
        Overlap result = new Overlap(c.zero(x.dataType(), out.shape()), c.zero(DataType.BOOL, out.shape()));
        if (empty(out.shape()) || empty(x.shape())) return result.value();
        int rank = out.shape().rank(), axis = out.shape().normalizeAxis(p.axis());
        long[] sampleShape = Arrays.copyOf(MlirContext.dims(x.shape()), rank);
        // Source order is window position, then kernel offset; a fixed target sees decreasing offsets.
        for (long k = MlirContext.dim(x.shape(), rank); k-- > 0;) {
            long[] starts = new long[rank + 1], limits = MlirContext.dims(x.shape());
            starts[rank] = k;
            limits[rank] = k + 1;
            MlirContext.Value values = c.reshape(c.slice(x, starts, limits, ones(rank + 1)), Shape.of(sampleShape));
            long[] offset = new long[rank], strides = ones(rank);
            offset[axis] = k;
            strides[axis] = p.step();
            result = overlap(c, result, values, out.shape(), offset, strides);
        }
        return result.value();
    }

    private static MlirContext.Value unfold(MlirContext c, MlirContext.Value x, TensorDescriptor out,
            Geometry g, ScalarValue fill) {
        if (empty(out.shape())) return c.zero(out.dataType(), out.shape());
        if (empty(x.shape())) return c.constant(fill, out.shape());
        int rank = x.shape().rank();
        long[] positions = g.positions(x.shape()), low = new long[rank], high = new long[rank];
        for (int a = 0; a < g.kernel().length; a++) {
            int axis = a + 2;
            low[axis] = g.padding()[a];
            long needed = Math.addExact(Math.multiplyExact(positions[a] - 1, g.stride()[a]),
                    Math.addExact(Math.multiplyExact(g.kernel()[a] - 1, g.dilation()[a]), 1));
            high[axis] = Math.max(g.padding()[a], Math.subtractExact(Math.subtractExact(needed, low[axis]), MlirContext.dim(x.shape(), axis)));
        }
        MlirContext.Value padded = c.pad(x, low, high, new long[rank], fill);
        long batches = MlirContext.dim(x.shape(), 0), channels = MlirContext.dim(x.shape(), 1);
        long positionCount = MlirContext.dim(out.shape(), 2);
        var samples = new ArrayList<MlirContext.Value>();
        for (long k = 0, count = g.kernelCount(); k < count; k++) {
            long[] sample = g.sample(k), starts = new long[rank], limits = MlirContext.dims(padded.shape()), strides = ones(rank);
            for (int a = 0; a < sample.length; a++) {
                int axis = a + 2;
                starts[axis] = Math.multiplyExact(sample[a], g.dilation()[a]);
                limits[axis] = Math.addExact(starts[axis], Math.addExact(Math.multiplyExact(positions[a] - 1, g.stride()[a]), 1));
                strides[axis] = g.stride()[a];
            }
            samples.add(c.reshape(c.slice(padded, starts, limits, strides), Shape.of(batches, channels, 1, positionCount)));
        }
        return c.reshape(c.concatenate(samples, 2), out.shape());
    }

    private static MlirContext.Value fold(MlirContext c, MlirContext.Value original, TensorDescriptor out, Geometry g) {
        MlirContext.Value x = c.work(original);
        Overlap result = new Overlap(c.zero(x.dataType(), out.shape()), c.zero(DataType.BOOL, out.shape()));
        if (empty(out.shape()) || empty(x.shape())) return result.value();
        int rank = out.shape().rank();
        long[] positions = g.positions(out.shape()), columns = new long[rank + 1];
        columns[0] = MlirContext.dim(out.shape(), 0);
        columns[1] = MlirContext.dim(out.shape(), 1);
        columns[2] = g.kernelCount();
        System.arraycopy(positions, 0, columns, 3, positions.length);
        MlirContext.Value arranged = c.reshape(x, Shape.of(columns));
        long[] sampleShape = MlirContext.dims(out.shape());
        System.arraycopy(positions, 0, sampleShape, 2, positions.length);
        for (long k = 0, count = g.kernelCount(); k < count; k++) {
            long[] starts = new long[rank + 1], limits = columns.clone();
            starts[2] = k;
            limits[2] = k + 1;
            MlirContext.Value values = c.reshape(c.slice(arranged, starts, limits, ones(rank + 1)), Shape.of(sampleShape));
            long[] sample = g.sample(k), offset = new long[rank], strides = ones(rank);
            for (int a = 0; a < sample.length; a++) {
                offset[a + 2] = Math.subtractExact(Math.multiplyExact(sample[a], g.dilation()[a]), g.padding()[a]);
                strides[a + 2] = g.stride()[a];
            }
            result = overlap(c, result, values, out.shape(), offset, strides);
        }
        return result.value();
    }

    private record Overlap(MlirContext.Value value, MlirContext.Value seen) {}

    /** One whole-image contribution per kernel offset; holes never participate in addition. */
    private static Overlap overlap(MlirContext c, Overlap previous, MlirContext.Value values, Shape output,
            long[] offset, long[] strides) {
        int rank = output.rank();
        long[] starts = new long[rank], limits = MlirContext.dims(values.shape());
        long[] low = new long[rank], high = new long[rank], interior = new long[rank];
        for (int axis = 0; axis < rank; axis++) {
            long step = strides[axis], extent = MlirContext.dim(output, axis);
            // All valid samples satisfy 0 <= offset + position * step < output extent.
            starts[axis] = Math.max(0, -Math.floorDiv(offset[axis], step));
            long last = Math.floorDiv(Math.subtractExact(extent - 1, offset[axis]), step);
            limits[axis] = Math.min(limits[axis], last + 1);
            if (starts[axis] >= limits[axis]) return previous;
            low[axis] = Math.addExact(offset[axis], Math.multiplyExact(starts[axis], step));
            long expanded = Math.addExact(Math.multiplyExact(limits[axis] - starts[axis] - 1, step), 1);
            high[axis] = Math.subtractExact(Math.subtractExact(extent, low[axis]), expanded);
            interior[axis] = step - 1;
        }
        MlirContext.Value cropped = c.slice(values, starts, limits, ones(rank));
        MlirContext.Value contribution = c.pad(cropped, low, high, interior, ScalarValue.zero(values.dataType()));
        MlirContext.Value valid = c.pad(c.one(DataType.BOOL, cropped.shape()), low, high, interior, ScalarValue.bool(false));
        MlirContext.Value sum = c.select(previous.seen(), c.binary("add", previous.value(), contribution), contribution);
        return new Overlap(c.select(valid, sum, previous.value()), c.binary("or", previous.seen(), valid));
    }

    private static ScalarValue maximumPadding(DataType type) {
        return switch (type) {
            case FLOAT8_E4M3 -> ScalarValue.float8E4m3Bits((byte) 0x7f);
            case FLOAT8_E5M2 -> ScalarValue.float8E5m2Bits((byte) 0xfc);
            case FLOAT16 -> ScalarValue.float16Bits((short) 0xfc00);
            case BFLOAT16 -> ScalarValue.bfloat16Bits((short) 0xff80);
            case FLOAT32 -> ScalarValue.float32(Float.NEGATIVE_INFINITY);
            case FLOAT64 -> ScalarValue.float64(Double.NEGATIVE_INFINITY);
            default -> throw new IllegalArgumentException("Pooling requires floating values");
        };
    }

    private static MlirContext.Value negativeZero(MlirContext c, MlirContext.Value original) {
        MlirContext.Value value = c.work(original);
        boolean wide = value.dataType() == DataType.FLOAT64;
        MlirContext.Value bits = c.oneRaw("bitcast_convert", List.of(value), wide ? "i64" : "i32", value.shape(), "");
        return c.compare("EQ", bits, c.constant(wide ? ScalarValue.int64(Long.MIN_VALUE)
                : ScalarValue.int32(Integer.MIN_VALUE), value.shape()));
    }

    private static MlirContext.Value pool(MlirContext c, MlirContext.Value original, TensorDescriptor out,
            Geometry g, boolean maximum) {
        // E4M3 has no infinity: reduce in f32 so padding is an actual maximum identity.
        MlirContext.Value x = maximum && original.dataType() != DataType.FLOAT8_E4M3 ? original : c.work(original);
        if (empty(out.shape())) return c.zero(x.dataType(), out.shape());
        if (empty(x.shape())) return maximum ? c.constant(maximumPadding(x.dataType()), out.shape())
                : c.zero(x.dataType(), out.shape());
        if (maximum) {
            return reduceWindow(c, List.of(x), List.of(c.scalar(maximumPadding(x.dataType()))),
                    out.shape(), g, true).getFirst();
        }
        List<MlirContext.Value> values = List.of(x, negativeZero(c, x), c.one(DataType.INT64, x.shape()));
        List<MlirContext.Value> seeds = List.of(c.zero(x.dataType(), Shape.scalar()), c.bool(true), c.integer(0));
        List<MlirContext.Value> result = reduceWindow(c, values, seeds, out.shape(), g, false);
        MlirContext.Value average = divideByCount(c, result.getFirst(), g.kernelCount());
        MlirContext.Value allNegative = c.binary("and", result.get(1), c.compare("EQ", result.get(2), c.integer(g.kernelCount())));
        MlirContext.Value zero = c.zero(x.dataType(), out.shape());
        MlirContext.Value signedZero = c.select(allNegative, c.number(x.dataType(), -0.0, out.shape()), zero);
        return c.select(c.compare("EQ", average, zero), signedZero, average);
    }

    static List<MlirContext.Value> descriptorPool(MlirContext c, MlirContext.Value original, TensorDescriptor out,
                                                   SpatialOperation.DescriptorPool p, SpatialOperation.IndexedMaxPool indexed) {
        boolean maximum = p.reduction() == SpatialOperation.PoolReduction.MAX;
        boolean l1 = p.reduction() == SpatialOperation.PoolReduction.L1;
        boolean includePadding = p.reduction() == SpatialOperation.PoolReduction.AVERAGE_INCLUDE_PADDING;
        // E4M3 has no infinity: reduce in f32 so padding is an actual maximum identity.
        DataType type = maximum && original.dataType() != DataType.FLOAT8_E4M3
                ? original.dataType() : MlirContext.workType(original.dataType());
        var narrow = out.narrowInteger().orElse(null);
        var maxIdentity = !maximum ? null : narrow == null ? maximumPadding(type) : ScalarValue.int32(narrow.minValue());
        if (empty(out.shape())) {
            var value = c.zero(type, out.shape());
            return indexed == null ? List.of(value) : List.of(value, c.zero(DataType.INT64, out.shape()));
        }
        if (empty(original.shape())) {
            if (maximum) {
                var value = c.constant(maxIdentity, out.shape());
                return indexed == null ? List.of(value)
                        : List.of(value, c.constant(ScalarValue.int64(-1), out.shape()));
            }
            if (l1) return List.of(c.zero(type, out.shape()));
            return List.of(c.number(type, includePadding ? 0.0 : Double.NaN, out.shape()));
        }

        int rank = original.shape().rank();
        if (maximum && indexed == null && rank == 4 && !p.ceilMode()
                && (p.padding() == SpatialOperation.PoolPadding.EXPLICIT || p.padding() == SpatialOperation.PoolPadding.VALID)) {
            var rows = p.axes().getFirst();
            var columns = p.axes().getLast();
            if ((rows.stride() > 1 || columns.stride() > 1) && smallUnpadded(rows) && smallUnpadded(columns))
                return List.of(slicedWindow(c, c.convert(original, type), out.shape(), p.axes(), "maximum", null, null));
        }
        // A small 2D sum is separable, including when padding is clipped for the divisor.
        boolean slicedSum = !maximum && !l1 && rank == 4
                && p.axes().getFirst().kernel() <= 3 && p.axes().getLast().kernel() <= 3;
        long[] leading = slicedSum ? new long[4] : null;
        long[] trailing = slicedSum ? new long[4] : null;
        long[] dimensions = ones(rank), strides = ones(rank), dilations = ones(rank);
        var padding = new StringJoiner(", ", "dense<[", "]> : tensor<" + rank + "x2xi64>");
        padding.add("[0, 0]").add("[0, 0]");
        long fixedCount = 1;
        MlirContext.Value counts = null;
        for (int axis = 2; axis < rank; axis++) {
            var settings = p.axes().get(axis - 2);
            long size = MlirContext.dim(original.shape(), axis), positions = MlirContext.dim(out.shape(), axis);
            dimensions[axis] = settings.kernel();
            strides[axis] = settings.stride();
            dilations[axis] = settings.dilation();

            var geometry = PoolLattice.resolve(settings, p.padding(), size, positions);
            long before = geometry.before(), after = geometry.declaredAfter(), high = geometry.requiredAfter();
            long inputEnd = Math.addExact(before, size);
            if (slicedSum) {
                leading[axis] = before;
                trailing[axis] = high;
            }
            padding.add("[" + before + ", " + high + "]");
            if (maximum || l1) continue;

            long countedStart = includePadding ? 0 : before;
            long countedAfter = includePadding ? after : 0;
            boolean clipEnd = high > countedAfter;
            if (countedStart == 0 && !clipEnd) {
                fixedCount = Math.multiplyExact(fixedCount, settings.kernel());
            } else {
                long[] axisShape = ones(rank - 2);
                axisShape[axis - 2] = positions;
                MlirContext.Value starts = c.iota(Shape.of(axisShape), axis - 2, DataType.INT64);
                if (settings.stride() != 1) starts = c.binary("multiply", starts, c.integer(settings.stride()));
                // Each axis contributes a count over the sampled lattice only. The product
                // broadcasts over batch/channels without an input-sized validity mask.
                MlirContext.Value kernel = c.integer(settings.kernel());
                MlirContext.Value lo = countedStart == 0 ? c.integer(0)
                        : poolSampleBound(c, starts, countedStart, settings.dilation(), kernel);
                MlirContext.Value hi = clipEnd
                        ? poolSampleBound(c, starts, Math.addExact(inputEnd, countedAfter), settings.dilation(), kernel)
                        : kernel;
                MlirContext.Value count = c.binary("subtract", hi, lo);
                counts = counts == null ? count : c.binary("multiply", counts, count);
            }
        }

        String attributes = "window_dimensions = " + MlirContext.i64Array(dimensions)
                + ", window_strides = " + MlirContext.i64Array(strides)
                + ", window_dilations = " + MlirContext.i64Array(dilations) + ", padding = " + padding;
        MlirContext.Value input = c.convert(original, type);
        if (indexed != null) {
            var pair = poolWinners(c, input, out.shape(), attributes, DataType.INT64, maxIdentity);
            var index = pair.get(1);
            var valid = c.compare("LT", index, c.integer(input.shape().elementCount()));
            if (indexed.columnMajor() && rank > 3) index = columnMajorSpatial(c, index, input.shape());
            return List.of(pair.getFirst(), c.select(valid, index, c.integer(-1)));
        }
        if (l1) input = c.unary("abs", input);
        MlirContext.Value seed = c.scalar(maximum ? maxIdentity : ScalarValue.zero(type));
        MlirContext.Value value = slicedSum
                ? c.binary("add", seed, slicedWindow(c, input, out.shape(), p.axes(), "add", leading, trailing))
                : reduceWindow(c, List.of(input), List.of(seed), out.shape(), attributes, maximum).getFirst();
        if (maximum || l1) return List.of(value);
        if (counts == null) return List.of(divideByCount(c, value, fixedCount));
        if (fixedCount != 1) counts = c.binary("multiply", counts, c.integer(fixedCount));
        return List.of(c.binary("divide", value, c.convert(counts, type)));
    }

    private static boolean smallUnpadded(SpatialOperation.PoolAxis axis) {
        return axis.kernel() <= 3 && axis.before() == 0 && axis.after() == 0;
    }

    /** Separable windows use stepped slices rather than a window-sized scratch tile. */
    private static MlirContext.Value slicedWindow(MlirContext c, MlirContext.Value value, Shape output,
                                                  List<SpatialOperation.PoolAxis> axes, String operation,
                                                  long[] leading, long[] trailing) {
        long[] begins = new long[4], ends = value.shape().toLongArray(), strides = ones(4);
        long[] low = leading == null ? null : new long[4];
        long[] high = leading == null ? null : new long[4];
        long[] interior = leading == null ? null : new long[4];
        for (int axis = 3; axis >= 2; axis--) {
            var geometry = axes.get(axis - 2);
            if (leading != null && (leading[axis] != 0 || trailing[axis] != 0)) {
                low[axis] = leading[axis];
                high[axis] = trailing[axis];
                value = c.pad(value, low, high, interior, ScalarValue.zero(value.dataType()));
                low[axis] = high[axis] = 0;
            } else if (geometry.kernel() == 1 && geometry.stride() == 1
                    && MlirContext.dim(value.shape(), axis) == MlirContext.dim(output, axis)) continue;
            strides[axis] = geometry.stride();
            long span = Math.addExact(Math.multiplyExact(MlirContext.dim(output, axis) - 1, geometry.stride()), 1);
            MlirContext.Value reduced = null;
            for (long offset = 0; offset < geometry.kernel(); offset++) {
                begins[axis] = Math.multiplyExact(offset, geometry.dilation());
                ends[axis] = Math.addExact(begins[axis], span);
                var slice = c.slice(value, begins, ends, strides);
                reduced = reduced == null ? slice : c.binary(operation, reduced, slice);
            }
            value = reduced;
            begins[axis] = 0;
            ends[axis] = MlirContext.dim(output, axis);
            strides[axis] = 1;
        }
        return value;
    }

    private static MlirContext.Value columnMajorSpatial(MlirContext c, MlirContext.Value index, Shape input) {
        long size = 1;
        for (int axis = 2; axis < input.rank(); axis++) size = Math.multiplyExact(size, MlirContext.dim(input, axis));
        var spatial = c.binary("remainder", index, c.integer(size));
        var base = c.binary("subtract", index, spatial);
        var flattened = c.integer(0);
        for (int axis = input.rank() - 1; axis >= 2; axis--) {
            var extent = c.integer(MlirContext.dim(input, axis));
            flattened = c.binary("add", c.binary("multiply", flattened, extent), c.binary("remainder", spatial, extent));
            if (axis > 2) spatial = c.binary("divide", spatial, extent);
        }
        return c.binary("add", base, flattened);
    }

    static MlirContext.Value maxUnpool(MlirContext c, MlirContext.Value input, MlirContext.Value indices,
                                      TensorDescriptor out, SpatialOperation.MaxUnpool p) {
        long count = input.shape().elementCount();
        if (count == 0) return c.zero(out.dataType(), out.shape());
        var space = SpatialInference.unpoolIndexSpace(input.shape(), p);
        long capacity = space.elementCount();
        var flat = Shape.of(count);
        var address = c.reshape(indices, flat);
        var zero = c.integer(0);
        var limit = c.integer(capacity);
        var valid = c.binary("and", c.compare("GE", address, zero), c.compare("LT", address, limit));
        c.require(valid, "MaxUnpool index outside its flattened output");
        if (capacity == 0 || empty(out.shape())) return c.zero(out.dataType(), out.shape());

        // Resolve duplicates in source order by scattering ordinals, not floating values.
        var destination = out.shape();
        var outputCount = c.integer(destination.elementCount());
        if (!space.equals(destination)) {
            var position = zero;
            long stride = 1;
            for (int axis = space.rank() - 1; axis >= 0; axis--) {
                var extent = c.integer(MlirContext.dim(space, axis));
                var coordinate = c.binary("remainder", address, extent);
                valid = c.binary("and", valid, c.compare("LT", coordinate, c.integer(MlirContext.dim(destination, axis))));
                position = c.binary("add", position, c.binary("multiply", coordinate, c.integer(stride)));
                if (axis > 0) address = c.binary("divide", address, extent);
                stride = Math.multiplyExact(stride, MlirContext.dim(destination, axis));
            }
            address = position;
        }
        var ordinal = c.binary("add", c.iota(flat, 0, DataType.INT64), c.integer(1));
        var writers = NativeIndexing.scatterFlat(c, c.zero(DataType.INT64, Shape.of(destination.elementCount())),
                c.select(valid, address, outputCount), ordinal, ScatterReduction.MAX, false);
        writers = c.reshape(writers, destination);
        var values = c.concatenate(List.of(c.zero(input.dataType(), Shape.of(1)), c.reshape(input, flat)), 0);
        return NativeIndexing.gatherFlat(c, values, writers);
    }

    /** First kernel index at or beyond an edge, clamped to [0, kernel]. */
    private static MlirContext.Value poolSampleBound(MlirContext c, MlirContext.Value starts,
            long edge, long dilation, MlirContext.Value kernel) {
        MlirContext.Value zero = c.integer(0);
        MlirContext.Value distance = c.binary("subtract", c.integer(edge), starts);
        if (dilation == 1) {
            distance = c.binary("maximum", distance, zero);
        } else {
            MlirContext.Value one = c.integer(1);
            MlirContext.Value quotient = c.binary("divide", c.binary("subtract", distance, one), c.integer(dilation));
            distance = c.select(c.compare("GT", distance, zero), c.binary("add", quotient, one), zero);
        }
        return c.binary("minimum", distance, kernel);
    }

    /**
     * The transpose dilates the cotangent by the forward stride and reverses the padding.
     * A sum window has a symmetric kernel, so its window dilation is unchanged. Signed
     * edge padding also crops excess ceil-mode positions without materializing candidates.
     */
    private static MlirContext.Value windowSum(MlirContext c, MlirContext.Value original,
            TensorDescriptor out, Geometry g, boolean transpose) {
        MlirContext.Value x = c.work(original);
        if (empty(out.shape()) || empty(x.shape())) return c.zero(x.dataType(), out.shape());
        return reduceWindow(c, List.of(x), List.of(c.zero(x.dataType(), Shape.scalar())),
                out.shape(), windowAttributes(x.shape(), out.shape(), g, transpose), false).getFirst();
    }

    /** Divides binary32 sums by the exact integer count, with one binary32 rounding. */
    static MlirContext.Value divideByCount(MlirContext c, MlirContext.Value sum, long count) {
        if (sum.dataType() == DataType.FLOAT64 || count <= (1L << 24) || Long.bitCount(count) == 1)
            return c.binary("divide", sum, c.convert(c.integer(count), sum.dataType()));
        int length = Long.SIZE - Long.numberOfLeadingZeros(count);
        MlirContext.Value raw = c.oneRaw("bitcast_convert", List.of(sum), "i32", sum.shape(), "");
        MlirContext.Value magnitude = c.convert(c.binary("and", raw, c.scalar(ScalarValue.int32(0x7fffffff))), DataType.INT64);
        MlirContext.Value exponent = c.binary("shift_right_logical", magnitude, c.integer(23));
        MlirContext.Value effective = c.binary("maximum", exponent, c.integer(1));
        MlirContext.Value fraction = c.binary("and", magnitude, c.integer(0x7fffff));
        MlirContext.Value significand = c.binary("or", fraction,
                c.select(c.compare("EQ", exponent, c.integer(0)), c.integer(0), c.integer(0x800000)));
        MlirContext.Value shift = c.binary("minimum", c.integer(length), c.binary("subtract", effective, c.integer(1)));
        MlirContext.Value denominator = c.convertRaw(c.integer(count), "ui64");
        MlirContext.Value uZero = c.convertRaw(c.integer(0), "ui64");
        MlirContext.Value uOne = c.convertRaw(c.integer(1), "ui64");
        // The fixed 24+63-bit restoring division is vectorized over the output, never over elements.
        var divided = c.fixedLoop(24L + length,
                List.of(c.zero(DataType.INT64, sum.shape()), c.broadcast(uZero, sum.shape())), (i, carry) -> {
            MlirContext.Value position = c.binary("subtract", c.integer(23L + length), i);
            MlirContext.Value bit = c.binary("and", c.binary("shift_right_logical", significand,
                    c.binary("subtract", position, shift)), c.integer(1));
            bit = c.select(c.compare("GE", position, shift), bit, c.integer(0));
            MlirContext.Value remainder = c.binary("or", c.binary("shift_left", carry.get(1), uOne), c.convertRaw(bit, "ui64"));
            MlirContext.Value take = c.compare("GE", remainder, denominator);
            remainder = c.select(take, c.binary("subtract", remainder, denominator), remainder);
            MlirContext.Value quotient = c.binary("add", c.binary("multiply", carry.getFirst(), c.integer(2)),
                    c.convert(take, DataType.INT64));
            return List.of(quotient, remainder);
        });
        MlirContext.Value q = divided.getFirst(), r = divided.get(1);
        MlirContext.Value normalize = c.compare("GE", q, c.integer(1L << 24));
        MlirContext.Value odd = c.binary("and", q, c.integer(1));
        MlirContext.Value normalizedR = c.binary("add", r, c.binary("multiply", c.convertRaw(odd, "ui64"), denominator));
        r = c.select(normalize, normalizedR, r);
        MlirContext.Value d = c.select(normalize, c.binary("shift_left", denominator, uOne), denominator);
        q = c.select(normalize, c.binary("shift_right_logical", q, c.integer(1)), q);
        MlirContext.Value e = c.binary("add", c.binary("subtract", effective, shift), c.convert(normalize, DataType.INT64));
        MlirContext.Value half = c.binary("shift_right_logical", d, uOne);
        MlirContext.Value tie = c.binary("and", c.compare("EQ", r, half),
                c.compare("EQ", c.binary("and", d, uOne), uZero));
        MlirContext.Value round = c.binary("or", c.compare("GT", r, half),
                c.binary("and", tie, c.compare("NE", c.binary("and", q, c.integer(1)), c.integer(0))));
        q = c.binary("add", q, c.convert(round, DataType.INT64));
        MlirContext.Value carry = c.compare("GE", q, c.integer(1L << 24));
        q = c.select(carry, c.binary("shift_right_logical", q, c.integer(1)), q);
        e = c.binary("add", e, c.convert(carry, DataType.INT64));
        e = c.select(c.compare("GE", q, c.integer(1L << 23)), e, c.integer(0));
        MlirContext.Value encoded = c.binary("or", c.binary("shift_left", e, c.integer(23)),
                c.binary("and", q, c.integer(0x7fffff)));
        MlirContext.Value bits = c.binary("or", c.convert(encoded, DataType.INT32),
                c.binary("and", raw, c.scalar(ScalarValue.int32(Integer.MIN_VALUE))));
        MlirContext.Value rounded = c.oneRaw("bitcast_convert", List.of(bits), "f32", sum.shape(), "");
        return c.select(c.compare("EQ", exponent, c.integer(255)), sum, rounded);
    }

    private static List<MlirContext.Value> reduceWindow(MlirContext c, List<MlirContext.Value> values,
            List<MlirContext.Value> seeds, Shape output, Geometry g, boolean maximum) {
        return reduceWindow(c, values, seeds, output,
                windowAttributes(values.getFirst().shape(), output, g), maximum);
    }

    private static List<MlirContext.Value> reduceWindow(MlirContext c, List<MlirContext.Value> values,
            List<MlirContext.Value> seeds, Shape output, String attributes, boolean maximum) {
        var results = values.stream().map(v -> c.freshRaw(v.elementType(), output)).toList();
        var operands = new ArrayList<>(values);
        operands.addAll(seeds);
        c.line(c.names(results) + " = \"stablehlo.reduce_window\"(" + c.names(operands) + ") ({");
        c.indent();
        var left = values.stream().map(v -> c.freshRaw(v.elementType(), Shape.scalar())).toList();
        var right = values.stream().map(v -> c.freshRaw(v.elementType(), Shape.scalar())).toList();
        var arguments = new ArrayList<>(left);
        arguments.addAll(right);
        c.line("^bb0(" + c.bindings(arguments) + "):");
        c.indent();
        if (maximum) {
            c.returnValues(List.of(c.binary("maximum", left.getFirst(), right.getFirst())));
        } else if (values.size() == 1) {
            c.returnValues(List.of(c.binary("add", left.getFirst(), right.getFirst())));
        } else {
            c.returnValues(List.of(c.binary("add", left.get(0), right.get(0)),
                    c.binary("and", left.get(1), right.get(1)), c.binary("add", left.get(2), right.get(2))));
        }
        c.dedent();
        c.dedent();
        c.line("}) {" + attributes + "} : "
                + c.types(operands) + " -> " + c.types(results));
        return results;
    }

    private static String windowAttributes(Shape input, Shape output, Geometry g) {
        return windowAttributes(input, output, g, false);
    }

    private static String windowAttributes(Shape input, Shape output, Geometry g, boolean transpose) {
        int rank = input.rank();
        long[] dimensions = ones(rank), strides = ones(rank), dilations = ones(rank), base = ones(rank);
        var padding = new StringJoiner(", ", "dense<[", "]> : tensor<" + rank + "x2xi64>");
        for (int axis = 0; axis < rank; axis++) {
            long low = 0, high = 0;
            if (axis >= 2) {
                int a = axis - 2;
                dimensions[axis] = g.kernel()[a];
                strides[axis] = transpose ? 1 : g.stride()[a];
                base[axis] = transpose ? g.stride()[a] : 1;
                dilations[axis] = g.dilation()[a];
                low = g.padding()[a];
                long effective = Math.addExact(Math.multiplyExact(dimensions[axis] - 1, dilations[axis]), 1);
                if (transpose) {
                    low = Math.subtractExact(effective - 1, g.padding()[a]);
                    long dilatedInput = Math.addExact(Math.multiplyExact(MlirContext.dim(input, axis) - 1, base[axis]), 1);
                    high = Math.subtractExact(Math.subtractExact(
                            Math.addExact(MlirContext.dim(output, axis) - 1, effective), low), dilatedInput);
                } else {
                    high = Math.max(g.padding()[a], PoolLattice.requiredTrailing(
                            MlirContext.dim(input, axis), MlirContext.dim(output, axis), strides[axis], effective, low));
                }
            }
            padding.add("[" + low + ", " + high + "]");
        }
        return "window_dimensions = " + MlirContext.i64Array(dimensions)
                + ", window_strides = " + MlirContext.i64Array(strides)
                + ", base_dilations = " + MlirContext.i64Array(base)
                + ", window_dilations = " + MlirContext.i64Array(dilations) + ", padding = " + padding;
    }
}
