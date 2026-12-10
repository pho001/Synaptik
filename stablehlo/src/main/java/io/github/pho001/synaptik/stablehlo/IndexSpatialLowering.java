package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.*;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Logical indexing and channel-first spatial geometry, expressed entirely in StableHLO. */
final class IndexSpatialLowering {
    private IndexSpatialLowering() {}

    static List<MlirContext.Value> lower(MlirContext c, Operation op, List<MlirContext.Value> in,
            List<TensorDescriptor> outputs) {
        if (!(op instanceof IndexOperation || op instanceof LinearOperation || op instanceof SpatialOperation)) return null;
        TensorDescriptor out = outputs.getFirst();
        MlirContext.Value x = in.isEmpty() ? null : in.getFirst();
        if (op instanceof SpatialOperation.IndexedMaxPool pool) {
            var result = SpatialWindowLowering.descriptorPool(c, x, out, pool.window(), pool);
            return List.of(c.finish(result.get(0), out), c.finish(result.get(1), outputs.get(1)));
        }
        MlirContext.Value result = switch (op) {
            case SpatialOperation.MaxUnpool p -> SpatialWindowLowering.maxUnpool(c, x, in.get(1), out, p);
            case IndexOperation.Iota p -> c.iota(p.shape(), p.axis(), p.dataType());
            case IndexOperation.EncodedCast p -> {
                var source = p.source();
                var target = p.target();
                var value = x;
                if (source != null) {
                    var decoded = target == null ? p.ordinaryTarget()
                            : source.unsigned() && target.unsigned() ? DataType.INT64 : DataType.FLOAT64;
                    value = source.unsigned() ? UnsignedLowering.decode(c, x, source, decoded)
                            : LowFloatLowering.decode(c, x, source, decoded);
                }
                yield target == null ? value : target.unsigned() ? UnsignedLowering.encode(c, value, target)
                        : LowFloatLowering.encode(c, value, target, p.saturate(), p.rounding());
            }
            case IndexOperation.LogicalBitCast p -> logicalBitCast(c, x, p.source(), p.target());
            case IndexOperation.UnsignedBinary p -> UnsignedLowering.binary(c,
                    c.broadcast(x, out.shape()), c.broadcast(in.get(1), out.shape()), p);
            case IndexOperation.NarrowIntegerCast p -> {
                // Conversion in range truncates floating fractions toward zero. An integer
                // conversion to i32 discards high bits; none of the logical formats needs them.
                var lanes = c.convert(x, DataType.INT32);
                var format = p.format();
                if (!format.signed())
                    yield c.binary("and", lanes, c.scalar(ScalarValue.int32(format.maxValue())));
                var shift = c.scalar(ScalarValue.int32(Integer.SIZE - format.bitWidth()));
                yield c.binary("shift_right_arithmetic", c.binary("shift_left", lanes, shift), shift);
            }
            case IndexOperation.DescriptorRange p -> {
                if (p.shape().elementCount() == 0) yield c.zero(x.dataType(), p.shape());
                var offsets = c.iota(p.shape(), 0, x.dataType());
                if (p.step() != 1) {
                    var step = x.dataType() == DataType.INT32
                            ? ScalarValue.int32((int) p.step()) : ScalarValue.int64(p.step());
                    offsets = c.binary("multiply", offsets, c.scalar(step));
                }
                yield c.binary("add", x, offsets);
            }
            case IndexOperation.ShapeOf p ->
                    extentVector(c, Arrays.copyOfRange(MlirContext.dims(x.shape()), p.start(), p.end()));
            case IndexOperation.ExpandChecked p -> {
                c.require(c.compare("EQ", in.get(1), extentVector(c, MlirContext.dims(p.requested()))),
                        "Expand shape values disagree with the specialized output");
                yield c.broadcast(x, out.shape());
            }
            case IndexOperation.ReshapeChecked ignored -> c.reshape(x, out.shape());
            case IndexOperation.Contiguous ignored -> x;
            case IndexOperation.Permute p -> c.transpose(x, p.axes().stream().map(x.shape()::normalizeAxis).toList());
            case IndexOperation.Slice p -> sliced(c, x, out, p.slice(), false);
            case IndexOperation.SliceUpdate p -> sliceUpdate(c, x, in.get(1), p.slice());
            case IndexOperation.Crop p -> crop(c, x, out, p.prefixShape());
            case IndexOperation.PrefixUpdate p -> c.dynamicUpdateSlice(x, in.get(1), constants(c, MlirContext.dims(p.prefixShape())));
            case IndexOperation.Select p -> select(c, x, out, p.axis(), p.index());
            case IndexOperation.Gather p -> gather(c, x, in.get(1), out, new Address(Kind.AXIS, x.shape().normalizeAxis(p.axis()), 0));
            case IndexOperation.GatherElements p -> gather(c, x, in.get(1), out, new Address(Kind.ELEMENTS, x.shape().normalizeAxis(p.axis()), 0));
            case IndexOperation.GatherNd p -> gather(c, x, in.get(1), out, new Address(Kind.ND, 0, p.batchDimensions()));
            case IndexOperation.ScatterAdd p -> scatter(c, x, in.get(1), in.get(2), out, new Address(Kind.AXIS, x.shape().normalizeAxis(p.axis()), 0), ScatterReduction.ADD);
            case IndexOperation.ScatterElements p -> scatter(c, x, in.get(1), in.get(2), out, new Address(Kind.ELEMENTS, x.shape().normalizeAxis(p.axis()), 0), p.reduction());
            case IndexOperation.ScatterNd p -> scatter(c, x, in.get(1), in.get(2), out, new Address(Kind.ND, 0, p.batchDimensions()), p.reduction());
            case IndexOperation.OneHot p -> oneHot(c, x, out);
            case IndexOperation.Concat p -> c.concatenate(in, x.shape().normalizeAxis(p.axis()));
            case IndexOperation.Stack p -> stack(c, in, p.axis());
            case IndexOperation.Pad p -> c.pad(x, longs(p.before()), longs(p.after()), new long[x.shape().rank()], p.constantValue());
            case IndexOperation.BoundaryPad p -> PadLowering.lower(c, in, out, p);
            case IndexOperation.ReverseSequence p -> ReverseSequenceLowering.lower(c, x, in.get(1), out, p);
            case IndexOperation.TupleWidth ignored -> x;
            case IndexOperation.Tile p -> tile(c, x, out);
            case LinearOperation.Fourier fft -> fourier(c, fft, x, out);
            case LinearOperation.Matmul ignored -> matmul(c, x, in.get(1), out);
            case LinearOperation.Contract p -> contract(c, x, in.get(1), out, p);
            case LinearOperation.Determinant ignored -> DeterminantLowering.lower(c, x, out);
            case LinearOperation.Diagonal d -> diagonal(c, x, out, d);
            case SpatialOperation.Conv2d p -> SpatialConvolutionLowering.lower(c, in, out, p.geometry());
            case SpatialOperation.Conv3d p -> SpatialConvolutionLowering.lower(c, in, out, p.geometry());
            case SpatialOperation.SameConvolution p -> SpatialConvolutionLowering.lower(c, in, out, p);
            case SpatialOperation.Convolution p -> SpatialConvolutionLowering.lower(c, in, out, p);
            case SpatialOperation.TransposedConvolution p -> SpatialConvolutionAdjoints.transposed(c, in, out, p);
            case SpatialOperation.Conv2dInputGrad p -> SpatialConvolutionLowering.inputGradient(c, in, out, p.geometry());
            case SpatialOperation.Conv2dWeightGrad p -> SpatialConvolutionLowering.weightGradient(c, in, out, p.geometry());
            case SpatialOperation.Conv3dInputGrad p -> SpatialConvolutionLowering.inputGradient(c, in, out, p.geometry());
            case SpatialOperation.Conv3dWeightGrad p -> SpatialConvolutionLowering.weightGradient(c, in, out, p.geometry());
            case SpatialOperation.MaxPool2dGrad p -> SpatialWindowLowering.lowerAdjoint(c, p, in, out);
            case SpatialOperation.MaxPool2dGather p -> SpatialWindowLowering.lowerAdjoint(c, p, in, out);
            case SpatialOperation.MaxPool3dGrad p -> SpatialWindowLowering.lowerAdjoint(c, p, in, out);
            case SpatialOperation.MaxPool3dGather p -> SpatialWindowLowering.lowerAdjoint(c, p, in, out);
            case SpatialOperation p -> SpatialWindowLowering.lower(c, p, x, out);
            default -> throw new IllegalArgumentException("Unrecognized indexing/spatial operation: " + op);
        };
        return List.of(c.finish(result, out));
    }

    private static MlirContext.Value logicalBitCast(MlirContext c, MlirContext.Value value,
                                                    TensorDescriptor source, TensorDescriptor target) {
        int bits = source.logicalBitWidth();
        String integerType = "i" + bits;
        if (!source.hasLogicalFormat() && source.dataType().isFloating())
            value = c.oneRaw("bitcast_convert", List.of(value), integerType, value.shape(), "");
        if (!target.hasLogicalFormat()) {
            if (!target.dataType().isFloating()) return c.convert(value, target.dataType());
            var raw = c.convertRaw(value, integerType);
            return c.oneRaw("bitcast_convert", List.of(raw), MlirContext.elementType(target.dataType()), raw.shape(), "");
        }
        var encoded = target.encodedDataType().orElse(null);
        if (encoded != null && encoded.unsigned()) return UnsignedLowering.encode(c, value, encoded);
        var lane = c.convert(value, DataType.INT32);
        var narrow = target.narrowInteger().orElse(null);
        if (narrow != null && narrow.signed()) {
            var shift = c.scalar(ScalarValue.int32(Integer.SIZE - bits));
            return c.binary("shift_right_arithmetic", c.binary("shift_left", lane, shift), shift);
        }
        return c.binary("and", lane, c.scalar(ScalarValue.int32((1 << bits) - 1)));
    }

    private static MlirContext.Value extentVector(MlirContext c, long[] sizes) {
        var descriptor = new TensorDescriptor(DataType.INT64, Shape.of(sizes.length));
        String literal = sizes.length == 0 ? "" : Arrays.toString(sizes);
        return c.one("constant", List.of(), descriptor, "value = dense<" + literal + "> : " + c.type(descriptor));
    }

    private static long count(Shape shape) {
        long[] dimensions = MlirContext.dims(shape);
        for (long d : dimensions) if (d == 0) return 0;
        long n = 1;
        for (long d : dimensions) n = Math.multiplyExact(n, d);
        return n;
    }

    private static MlirContext.Value diagonal(MlirContext c, MlirContext.Value input, TensorDescriptor out,
                                               LinearOperation.Diagonal operation) {
        if (count(out.shape()) == 0) return c.zero(out.dataType(), out.shape());
        var shape = input.shape();
        int first = shape.normalizeAxis(operation.firstAxis()), second = shape.normalizeAxis(operation.secondAxis());
        int diagonalAxis = first - (second < first ? 1 : 0);
        long extent = MlirContext.dim(shape, first);
        var addresses = c.broadcast(c.iota(Shape.of(extent), 0, DataType.INT64), Shape.of(extent, 2), List.of(0));
        var offsets = new ArrayList<Integer>(out.shape().rank() - 1);
        for (int axis = 0; axis < out.shape().rank(); axis++) if (axis != diagonalAxis) offsets.add(axis);
        var removed = List.of(Math.min(first, second), Math.max(first, second));
        long[] sizes = MlirContext.dims(shape);
        sizes[first] = sizes[second] = 1;
        String attributes = "dimension_numbers = #stablehlo.gather<offset_dims = " + offsets + ", collapsed_slice_dims = "
                + removed + ", start_index_map = " + removed + ", index_vector_dim = 1>, slice_sizes = "
                + MlirContext.i64Array(sizes) + ", indices_are_sorted = true";
        var storage = NativeIndexing.storage(c, input);
        var result = NativeIndexing.restore(c, c.oneRaw("gather", List.of(storage, addresses),
                storage.elementType(), out.shape(), attributes), input);
        var mask = c.activityMask(input);
        if (mask != null) c.recordActivity(result,
                c.oneRaw("gather", List.of(mask, addresses), "i1", out.shape(), attributes));
        return result;
    }

    private static MlirContext.Value contract(MlirContext c, MlirContext.Value left,
            MlirContext.Value right, TensorDescriptor out, LinearOperation.Contract op) {
        if (count(out.shape()) == 0) return c.zero(out.dataType(), out.shape());
        List<Integer> leftAxes = op.leftAxes().stream().map(left.shape()::normalizeAxis).toList();
        List<Integer> rightAxes = op.rightAxes().stream().map(right.shape()::normalizeAxis).toList();
        for (int axis : leftAxes) {
            if (MlirContext.dim(left.shape(), axis) == 0) return c.zero(out.dataType(), out.shape());
        }
        long contracted = 1;
        for (int axis : leftAxes) contracted = Math.multiplyExact(contracted, MlirContext.dim(left.shape(), axis));
        // Keep Contract explicit in tensor IR for Scan proofs; flatten only during
        // emission. A matrix dot avoids native multi-axis decomposition transposes.
        MlirContext.Value a = contractionMatrix(c, left, leftAxes, contracted, out.dataType());
        MlirContext.Value b = contractionMatrix(c, right, rightAxes, contracted, out.dataType());
        return c.reshape(c.dotGeneral(a, b, List.of(), List.of(), List.of(0), List.of(0)), out.shape());
    }

    private static MlirContext.Value contractionMatrix(MlirContext c, MlirContext.Value value,
            List<Integer> axes, long contracted, DataType type) {
        var order = new ArrayList<>(axes);
        for (int axis = 0; axis < value.shape().rank(); axis++) {
            if (!axes.contains(axis)) order.add(axis);
        }
        return c.reshape(c.transpose(c.convert(value, type), order),
                Shape.of(contracted, count(value.shape()) / contracted));
    }

    private static long[] longs(List<Long> values) { return values.stream().mapToLong(Long::longValue).toArray(); }
    private static List<MlirContext.Value> constants(MlirContext c, long[] values) {
        return Arrays.stream(values).mapToObj(c::integer).toList();
    }
    private static MlirContext.Value add(MlirContext c, MlirContext.Value a, long b) { return c.binary("add", a, c.integer(b)); }
    private static MlirContext.Value mul(MlirContext c, MlirContext.Value a, long b) { return c.binary("multiply", a, c.integer(b)); }

    static MlirContext.Value sliced(MlirContext c, MlirContext.Value x, TensorDescriptor out, SliceSpec spec,
                                    boolean numerical) {
        if (count(out.shape()) == 0) return c.zero(out.dataType(), out.shape());
        long[] starts = new long[x.shape().rank()], limits = MlirContext.dims(x.shape()), strides = new long[starts.length];
        Arrays.fill(strides, 1);
        var reversed = new ArrayList<Integer>();
        for (int i = 0; i < spec.axes().size(); i++) {
            int axis = spec.axes().get(i);
            long step = spec.steps().get(i), start = spec.starts().get(i);
            if (step < 0) {
                reversed.add(axis);
                start = MlirContext.dim(x.shape(), axis) - 1 - start;
            }
            starts[axis] = start;
            strides[axis] = MlirContext.dim(out.shape(), axis) <= 1 ? 1 : Math.abs(step);
            limits[axis] = start + (MlirContext.dim(out.shape(), axis) - 1) * strides[axis] + 1;
        }
        if (numerical) return c.slice(x, starts, limits, strides);
        return NativeIndexing.restore(c, c.slice(c.reverse(NativeIndexing.storage(c, x), reversed), starts, limits, strides), x);
    }

    private static MlirContext.Value sliceUpdate(MlirContext c, MlirContext.Value x, MlirContext.Value update, SliceSpec spec) {
        long n = count(update.shape());
        if (n == 0) return x;
        int rank = x.shape().rank();
        long[] starts = new long[rank], steps = new long[rank];
        Arrays.fill(steps, 1);
        boolean contiguous = true;
        for (int i = 0; i < spec.axes().size(); i++) {
            int axis = spec.axes().get(i);
            starts[axis] = spec.starts().get(i);
            steps[axis] = MlirContext.dim(update.shape(), axis) <= 1 ? 1 : spec.steps().get(i);
            if (steps[axis] != 1 && steps[axis] != -1) contiguous = false;
        }
        if (contiguous) {
            var reversed = new ArrayList<Integer>();
            for (int axis = 0; axis < rank; axis++) {
                if (steps[axis] < 0) {
                    reversed.add(axis);
                    starts[axis] -= MlirContext.dim(update.shape(), axis) - 1;
                }
            }
            return NativeIndexing.restore(c, c.dynamicUpdateSlice(NativeIndexing.storage(c, x),
                    c.reverse(NativeIndexing.storage(c, update), reversed), constants(c, starts)), x);
        }
        MlirContext.Value offsets = c.zero(DataType.INT64, update.shape());
        for (int axis = 0; axis < rank; axis++) {
            MlirContext.Value coordinate = add(c, mul(c, c.iota(update.shape(), axis, DataType.INT64), steps[axis]), starts[axis]);
            offsets = c.binary("add", mul(c, offsets, MlirContext.dim(x.shape(), axis)), coordinate);
        }
        return c.reshape(NativeIndexing.scatterFlat(c, c.reshape(x, Shape.of(count(x.shape()))),
                c.reshape(offsets, Shape.of(n)), c.reshape(update, Shape.of(n)), ScatterReduction.NONE, true), x.shape());
    }
    private static MlirContext.Value crop(MlirContext c, MlirContext.Value x, TensorDescriptor out, Shape prefix) {
        long[] starts = MlirContext.dims(prefix), limits = MlirContext.dims(out.shape()), strides = new long[starts.length];
        for (int i = 0; i < starts.length; i++) { limits[i] += starts[i]; strides[i] = 1; }
        return NativeIndexing.restore(c, c.slice(NativeIndexing.storage(c, x), starts, limits, strides), x);
    }
    private static MlirContext.Value select(MlirContext c, MlirContext.Value x, TensorDescriptor out, int rawAxis, long rawIndex) {
        int axis = x.shape().normalizeAxis(rawAxis);
        long index = IndexInference.normalizeSelectIndex(x.shape().dimension(axis), axis, rawIndex);
        long[] starts = new long[x.shape().rank()], limits = MlirContext.dims(x.shape()), strides = new long[starts.length];
        Arrays.fill(strides, 1);
        starts[axis] = index;
        limits[axis] = index + 1;
        var result = c.reshape(NativeIndexing.restore(c, c.slice(NativeIndexing.storage(c, x), starts, limits, strides), x), out.shape());
        if (x.shape().rank() == 2 && axis == 1 && limits[0] > 1 && MlirContext.dim(x.shape(), 1) > 1)
            c.recordSelectedColumn(result, x, index);
        return result;
    }

    private enum Kind { AXIS, ELEMENTS, ND }
    private record Address(Kind kind, int axis, int batch) {}

    /** Coordinates span the gather result or scatter updates; row-major strides come from the data. */
    private static MlirContext.Value offsets(MlirContext c, MlirContext.Value data, MlirContext.Value indices,
            Shape result, Address address) {
        MlirContext.Value offset = c.zero(DataType.INT64, result);
        int prefix = indices.shape().rank() - 1;
        int depth = address.kind == Kind.ND ? Math.toIntExact(MlirContext.dim(indices.shape(), prefix)) : 0;
        for (int axis = 0; axis < data.shape().rank(); axis++) {
            MlirContext.Value coordinate;
            if (address.kind == Kind.AXIS && axis == address.axis) {
                var axes = new ArrayList<Integer>();
                for (int j = 0; j < indices.shape().rank(); j++) axes.add(axis + j);
                coordinate = c.broadcast(c.convert(indices, DataType.INT64), result, axes);
            } else if (address.kind == Kind.ELEMENTS && axis == address.axis) {
                coordinate = c.convert(indices, DataType.INT64);
            } else if (address.kind == Kind.ND && axis >= address.batch && axis < address.batch + depth) {
                coordinate = tupleComponent(c, indices, axis - address.batch);
                var axes = new ArrayList<Integer>();
                for (int j = 0; j < prefix; j++) axes.add(j);
                coordinate = c.broadcast(coordinate, result, axes);
            } else {
                int resultAxis = switch (address.kind) {
                    case AXIS -> axis < address.axis ? axis : axis + indices.shape().rank() - 1;
                    case ELEMENTS -> axis;
                    case ND -> axis < address.batch ? axis : prefix + axis - address.batch - depth;
                };
                coordinate = c.iota(result, resultAxis, DataType.INT64);
            }
            offset = c.binary("add", mul(c, offset, MlirContext.dim(data.shape(), axis)), coordinate);
        }
        return c.reshape(offset, Shape.of(count(result)));
    }
    private static MlirContext.Value tupleComponent(MlirContext c, MlirContext.Value indices, int component) {
        int last = indices.shape().rank() - 1;
        long[] starts = new long[last + 1], limits = MlirContext.dims(indices.shape()), steps = new long[last + 1];
        Arrays.fill(steps, 1);
        starts[last] = component;
        limits[last] = component + 1;
        return c.convert(c.reshape(c.slice(indices, starts, limits, steps),
                Shape.of(Arrays.copyOf(limits, last))), DataType.INT64);
    }

    /** ND row keys exclude the suffix, including when that suffix is empty. */
    private static MlirContext.Value tupleOffsets(MlirContext c, MlirContext.Value data,
            MlirContext.Value indices, int batch) {
        int prefix = indices.shape().rank() - 1;
        Shape rows = Shape.of(Arrays.copyOf(MlirContext.dims(indices.shape()), prefix));
        MlirContext.Value key = c.zero(DataType.INT64, rows);
        for (int axis = 0; axis < batch; axis++)
            key = c.binary("add", mul(c, key, MlirContext.dim(data.shape(), axis)), c.iota(rows, axis, DataType.INT64));
        int depth = Math.toIntExact(MlirContext.dim(indices.shape(), prefix));
        for (int component = 0; component < depth; component++)
            key = c.binary("add", mul(c, key, MlirContext.dim(data.shape(), batch + component)),
                    tupleComponent(c, indices, component));
        return key;
    }
    private static void checkIndices(MlirContext c, MlirContext.Value data, MlirContext.Value indices, Address address) {
        MlirContext.Value upper;
        if (address.kind != Kind.ND) {
            upper = c.integer(MlirContext.dim(data.shape(), address.axis));
        } else {
            int last = indices.shape().rank() - 1;
            int depth = Math.toIntExact(MlirContext.dim(indices.shape(), last));
            if (depth == 0) return;
            MlirContext.Value component = c.iota(indices.shape(), last, DataType.INT64);
            upper = c.zero(DataType.INT64, indices.shape());
            for (int k = 0; k < depth; k++) upper = c.select(c.compare("EQ", component, c.integer(k)),
                    c.integer(MlirContext.dim(data.shape(), address.batch + k)), upper);
        }
        MlirContext.Value values = c.convert(indices, DataType.INT64);
        c.require(c.binary("and", c.compare("GE", values, c.integer(0)),
                c.compare("LT", values, c.convert(upper, DataType.INT64))), "Index is outside its data axis");
    }
    private static MlirContext.Value interval(MlirContext c, MlirContext.Value value, long start, long end) {
        return c.slice(value, new long[]{start}, new long[]{end}, new long[]{1});
    }

    private static void checkUnique(MlirContext c, MlirContext.Value keys) {
        long n = count(keys.shape());
        if (n < 2) return;
        keys = c.reshape(keys, Shape.of(n));
        MlirContext.Value mask = c.activityMask(keys);
        if (mask != null) keys = c.select(mask, keys,
                add(c, c.iota(Shape.of(n), 0, DataType.INT64), Long.MIN_VALUE));
        MlirContext.Value sorted = NativeIndexing.sort(c, List.of(keys)).getFirst();
        c.require(c.compare("NE", interval(c, sorted, 0, n - 1), interval(c, sorted, 1, n)),
                "Scatter NONE requires unique targets");
    }

    private static void checkUniqueTuples(MlirContext c, MlirContext.Value indices, int batch) {
        int prefix = indices.shape().rank() - 1;
        Shape rows = Shape.of(Arrays.copyOf(MlirContext.dims(indices.shape()), prefix));
        long n = count(rows);
        if (n < 2) return;
        var keys = new ArrayList<MlirContext.Value>();
        for (int axis = 0; axis < batch; axis++)
            keys.add(c.reshape(c.iota(rows, axis, DataType.INT64), Shape.of(n)));
        int depth = Math.toIntExact(MlirContext.dim(indices.shape(), prefix));
        MlirContext.Value active = null;
        for (int component = 0; component < depth; component++) {
            MlirContext.Value key = c.reshape(tupleComponent(c, indices, component), Shape.of(n));
            keys.add(key);
            MlirContext.Value mask = c.activityMask(key);
            if (mask != null) active = active == null ? mask : c.binary("and", active, mask);
        }
        if (keys.isEmpty()) {
            c.require(c.zero(DataType.BOOL, Shape.scalar()), "Scatter NONE requires unique targets");
            return;
        }
        // Keep inactive rows out of live equal-key runs, without fixed-width tuple encoding.
        if (active != null) keys.addFirst(c.convert(c.unary("not", active), DataType.INT32));
        var sorted = NativeIndexing.sort(c, keys, keys.size());
        MlirContext.Value same = c.one(DataType.BOOL, Shape.of(n - 1));
        for (MlirContext.Value key : sorted)
            same = c.binary("and", same, c.compare("EQ", interval(c, key, 0, n - 1), interval(c, key, 1, n)));
        c.require(c.unary("not", same), "Scatter NONE requires unique targets");
    }

    private static MlirContext.Value gather(MlirContext c, MlirContext.Value x, MlirContext.Value indices, TensorDescriptor out, Address address) {
        checkIndices(c, x, indices, address);
        if (count(x.shape()) == 0 || count(out.shape()) == 0) return c.zero(out.dataType(), out.shape());
        if (address.kind == Kind.AXIS && MlirContext.dim(x.shape(), address.axis) == 1
                && c.activityMask(x) == null && c.activityMask(indices) == null) {
            // The checked coordinate can only select this slice. Keep the status
            // check, but do not put the data in a dependent conditional region.
            var slice = new long[x.shape().rank() - 1];
            var axes = new ArrayList<Integer>(slice.length);
            for (int i = 0, j = 0; i < x.shape().rank(); i++) if (i != address.axis) {
                slice[j++] = MlirContext.dim(x.shape(), i);
                axes.add(i < address.axis ? i : i + indices.shape().rank() - 1);
            }
            return c.broadcast(c.reshape(x, Shape.of(slice)), out.shape(), axes);
        }
        return c.ifThenElse(c.isValid(), List.of(out), () -> {
            MlirContext.Value result;
            if (address.kind == Kind.AXIS) {
                result = gatherAxis(c, x, indices, out.shape(), address.axis);
            } else if (address.kind == Kind.ND) {
                MlirContext.Value rows = tupleOffsets(c, x, indices, address.batch);
                int depth = Math.toIntExact(MlirContext.dim(indices.shape(), indices.shape().rank() - 1));
                long rowCount = 1, width = 1;
                for (int axis = 0; axis < x.shape().rank(); axis++) {
                    if (axis < address.batch + depth) rowCount = Math.multiplyExact(rowCount, MlirContext.dim(x.shape(), axis));
                    else width = Math.multiplyExact(width, MlirContext.dim(x.shape(), axis));
                }
                Shape gathered = Shape.of(count(rows.shape()), width);
                result = NativeIndexing.gather(c, c.reshape(x, Shape.of(rowCount, width)),
                        c.reshape(rows, Shape.of(count(rows.shape()))), gathered,
                        List.of(1), List.of(0), List.of(0), new long[]{1, width});
            } else {
                result = NativeIndexing.gatherFlat(c, c.reshape(x, Shape.of(count(x.shape()))),
                        offsets(c, x, indices, out.shape(), address));
            }
            return List.of(c.reshape(result, out.shape()));
        }, () -> List.of(c.zero(out.dataType(), out.shape()))).getFirst();
    }

    private static MlirContext.Value gatherAxis(MlirContext c, MlirContext.Value input, MlirContext.Value indices,
            Shape output, int axis) {
        var column = c.selectedColumn(input);
        if (column != null && c.activityMask(input) == null && c.activityMask(column.matrix()) == null
                && c.activityMask(indices) == null) {
            // Gather from the backing matrix rather than a strided column view:
            // IREE CPU cannot lower vector.gather on a non-unit-stride memref.
            var matrix = column.matrix();
            var rows = c.convert(indices, DataType.INT64);
            var offsets = add(c, mul(c, rows, MlirContext.dim(matrix.shape(), 1)), column.index());
            return NativeIndexing.gatherFlat(c, c.reshape(matrix, Shape.of(count(matrix.shape()))), offsets);
        }
        long[] sizes = MlirContext.dims(input.shape());
        sizes[axis] = 1;
        var offsets = new ArrayList<Integer>();
        for (int i = 0; i < input.shape().rank(); i++)
            if (i != axis) offsets.add(i < axis ? i : i + indices.shape().rank() - 1);
        return NativeIndexing.gather(c, input, indices, output, offsets, List.of(axis), List.of(axis), sizes);
    }

    private static MlirContext.Value scatter(MlirContext c, MlirContext.Value x, MlirContext.Value indices,
            MlirContext.Value updates, TensorDescriptor out, Address address, ScatterReduction reduction) {
        checkIndices(c, x, indices, address);
        if (reduction == ScatterReduction.NONE && address.kind == Kind.ND)
            checkUniqueTuples(c, indices, address.batch);
        long n = count(updates.shape()), size = count(x.shape());
        if (n == 0 || size == 0) return x;
        MlirContext.Value targetKeys = offsets(c, x, indices, updates.shape(), address);
        if (reduction == ScatterReduction.NONE && address.kind == Kind.ELEMENTS
                && !c.hasUniqueIndices(indices, address.axis)) checkUnique(c, targetKeys);
        var mask = c.activityMask(targetKeys);
        var flatUpdates = c.reshape(updates, Shape.of(n));
        var updateMask = c.activityMask(flatUpdates);
        if (updateMask != null) mask = mask == null ? updateMask : c.binary("and", mask, updateMask);
        boolean unique = n == 1 || address.kind == Kind.ELEMENTS && c.hasUniqueIndices(indices, address.axis);
        // The status is returned to the caller, not a trap within the program. Guard
        // ordinary scatters before issuing a write; IREE does not bounds-check it.
        if (mask == null)
            return c.pureIfThenElse(c.isValid(), List.of(out),
                    () -> List.of(scatterUpdates(c, x, targetKeys, flatUpdates, null, out, reduction, size, unique)),
                    () -> List.of(x)).getFirst();
        return scatterUpdates(c, x, targetKeys, flatUpdates, c.binary("and", c.isValid(), mask),
                out, reduction, size, unique);
    }

    private static MlirContext.Value scatterUpdates(MlirContext c, MlirContext.Value x, MlirContext.Value keys,
            MlirContext.Value updates, MlirContext.Value active, TensorDescriptor out, ScatterReduction reduction,
            long size, boolean unique) {
        long n = MlirContext.dim(updates.shape(), 0);
        boolean representedExtrema = x.dataType().isFloating()
                && (reduction == ScatterReduction.MIN || reduction == ScatterReduction.MAX);
        var base = c.reshape(representedExtrema ? NativeIndexing.orderedFloat(c, x, reduction)
                : reduction == ScatterReduction.NONE ? x : c.work(x), Shape.of(size));
        var values = representedExtrema ? NativeIndexing.orderedFloat(c, updates, reduction)
                : c.convert(updates, base.dataType());
        // Do not rely on a nonunique multiply scatter lowering: a collided update
        // must contribute once even when its producer is fused into the updates.
        if (reduction != ScatterReduction.NONE && (reduction == ScatterReduction.MUL && !unique
                || base.dataType() == DataType.INT64 || base.dataType() == DataType.FLOAT64))
            return groupedScatter(c, x, base, keys, values, active, out, reduction);

        boolean uniqueStores = reduction == ScatterReduction.NONE || unique;
        long scratch = active == null ? 0 : uniqueStores ? n : 1;
        if (active != null) {
            // Inactive updates write only to storage outside the returned prefix.
            var discarded = scratch == 1 ? c.integer(size) : add(c, c.iota(updates.shape(), 0, DataType.INT64), size);
            keys = c.select(active, keys, discarded);
        }
        if (size <= Integer.MAX_VALUE - scratch) keys = c.convert(keys, DataType.INT32);
        var result = NativeIndexing.scatterFlat(c, base, keys, values, reduction, uniqueStores, scratch);
        var narrowed = representedExtrema
                ? c.reshape(NativeIndexing.representedFloat(c, result, x.dataType()), out.shape())
                : c.finish(c.reshape(result, out.shape()), out);
        if (base.dataType() != x.dataType()) {
            var touched = NativeIndexing.scatterFlat(c, c.zero(DataType.INT32, Shape.of(size)),
                    keys, c.one(DataType.INT32, updates.shape()), ScatterReduction.MAX, false, scratch);
            narrowed = NativeIndexing.selectStored(c,
                    c.reshape(c.compare("NE", touched, c.zero(DataType.INT32, Shape.scalar())), out.shape()), narrowed, x);
        }
        return narrowed;
    }

    /** Parallel segmented scan followed by one replacement write per live destination. */
    private static MlirContext.Value groupedScatter(MlirContext c, MlirContext.Value original, MlirContext.Value base,
            MlirContext.Value keys, MlirContext.Value values, MlirContext.Value active,
            TensorDescriptor out, ScatterReduction reduction) {
        long n = count(keys.shape()), size = count(base.shape());
        if (active != null) keys = c.select(active, keys, c.integer(size));
        var sorted = NativeIndexing.sort(c, List.of(keys, values));
        keys = sorted.get(0);
        MlirContext.Value reduced = sorted.get(1);
        MlirContext.Value ordinal = c.iota(Shape.of(n), 0, DataType.INT64);
        for (long distance = 1; distance < n; distance = distance > n / 2 ? n : distance * 2) {
            MlirContext.Value priorKeys = c.concatenate(List.of(c.zero(DataType.INT64, Shape.of(distance)),
                    interval(c, keys, 0, n - distance)), 0);
            MlirContext.Value priorValues = c.concatenate(List.of(c.zero(values.dataType(), Shape.of(distance)),
                    interval(c, reduced, 0, n - distance)), 0);
            MlirContext.Value same = c.binary("and", c.compare("GE", ordinal, c.integer(distance)), c.compare("EQ", keys, priorKeys));
            reduced = c.select(same, c.binary(NativeIndexing.reducer(reduction), priorValues, reduced), reduced);
        }
        MlirContext.Value write = null;
        if (n > 1) {
            var nextKeys = c.concatenate(List.of(interval(c, keys, 1, n),
                    c.reshape(c.integer(Long.MIN_VALUE), Shape.of(1))), 0);
            write = c.compare("NE", keys, nextKeys);
        }
        MlirContext.Value sources = keys;
        if (active != null) {
            var live = c.compare("LT", keys, c.integer(size));
            write = write == null ? live : c.binary("and", write, live);
            sources = c.select(live, keys, c.integer(0));
        }
        // Every skipped row gets its own scratch address, so replacement stays unique.
        var destinations = write == null ? keys : c.select(write, keys, add(c, ordinal, size));
        MlirContext.Value old = NativeIndexing.gatherFlat(c, base, sources);
        MlirContext.Value merged = c.binary(NativeIndexing.reducer(reduction), old, reduced);
        // Replacement writes each live destination once and leaves every other original bit alone.
        boolean representedExtrema = original.dataType().isFloating()
                && (reduction == ScatterReduction.MIN || reduction == ScatterReduction.MAX);
        MlirContext.Value replacement = representedExtrema
                ? NativeIndexing.representedFloat(c, merged, original.dataType()) : c.convert(merged, original.dataType());
        MlirContext.Value result = NativeIndexing.scatterFlat(c, c.reshape(original, Shape.of(size)), destinations,
                replacement, ScatterReduction.NONE, true, write == null ? 0 : n);
        return c.reshape(result, out.shape());
    }
    private static MlirContext.Value oneHot(MlirContext c, MlirContext.Value x, TensorDescriptor out) {
        MlirContext.Value values = c.convert(x, DataType.INT64);
        c.require(c.binary("and", c.compare("GE", values, c.integer(0)),
                c.compare("LT", values, c.integer(MlirContext.dim(out.shape(), out.shape().rank() - 1)))), "OneHot index is outside depth");
        var axes = new ArrayList<Integer>(x.shape().rank());
        for (int axis = 0; axis < x.shape().rank(); axis++) axes.add(axis);
        MlirContext.Value expanded = c.broadcast(values, out.shape(), axes);
        return c.compare("EQ", expanded, c.iota(out.shape(), out.shape().rank() - 1, DataType.INT64));
    }
    private static MlirContext.Value fourier(MlirContext c, LinearOperation.Fourier fft, MlirContext.Value input,
                                                TensorDescriptor output) {
        if (output.shape().elementCount() == 0) return c.zero(output.dataType(), output.shape());
        int rank = input.shape().rank();
        var plane = Shape.of(Arrays.copyOf(MlirContext.dims(input.shape()), rank - 1));
        var target = Shape.of(Arrays.copyOf(MlirContext.dims(output.shape()), rank - 1));
        var real = select(c, input, input.descriptor().withShape(plane), -1, 0);
        boolean rfft = fft.onesided() && !fft.inverse(), irfft = fft.onesided() && fft.inverse();
        var operand = real;
        if (!rfft) {
            var imag = MlirContext.dim(input.shape(), rank - 1) == 1 ? c.zero(real.dataType(), plane)
                    : select(c, input, real.descriptor(), -1, 1);
            if (irfft) {
                var k = c.iota(plane, rank - 2, DataType.INT64);
                var paired = c.compare("NE", k, c.integer(0));
                if (fft.length() % 2 == 0)
                    paired = c.binary("and", paired, c.compare("NE", k, c.integer(fft.length() / 2)));
                imag = c.select(paired, imag, c.zero(imag.dataType(), plane));
            }
            operand = c.oneRaw("complex", List.of(real, imag), "complex<f64>", plane, "");
        }
        String mode = rfft ? "RFFT" : irfft ? "IRFFT" : fft.inverse() ? "IFFT" : "FFT";
        var value = c.oneRaw("fft", List.of(operand), irfft ? "f64" : "complex<f64>", target,
                "fft_type = #stablehlo<fft_type " + mode + ">, fft_length = array<i64: " + fft.length() + ">");
        if (irfft) return c.reshape(value, output.shape());
        return stack(c, List.of(c.oneRaw("real", List.of(value), "f64", target, ""),
                c.oneRaw("imag", List.of(value), "f64", target, "")), -1);
    }

    private static MlirContext.Value stack(MlirContext c, List<MlirContext.Value> inputs, int rawAxis) {
        Shape shape = inputs.getFirst().shape();
        int axis = rawAxis < 0 ? rawAxis + shape.rank() + 1 : rawAxis;
        long[] dims = new long[shape.rank() + 1];
        for (int i = 0; i < dims.length; i++) dims[i] = i == axis ? 1 : MlirContext.dim(shape, i < axis ? i : i - 1);
        return c.concatenate(inputs.stream().map(v -> c.reshape(v, Shape.of(dims))).toList(), axis);
    }
    private static MlirContext.Value tile(MlirContext c, MlirContext.Value x, TensorDescriptor out) {
        if (out.shape().elementCount() == 0) return c.zero(out.dataType(), out.shape());
        int rank = x.shape().rank();
        long[] expanded = new long[rank * 2];
        var axes = new ArrayList<Integer>();
        for (int axis = 0; axis < rank; axis++) {
            long extent = MlirContext.dim(x.shape(), axis);
            expanded[axis * 2] = MlirContext.dim(out.shape(), axis) / extent;
            expanded[axis * 2 + 1] = extent;
            axes.add(axis * 2 + 1);
        }
        return c.reshape(NativeIndexing.restore(c, c.broadcast(NativeIndexing.storage(c, x), Shape.of(expanded), axes), x), out.shape());
    }

    private static MlirContext.Value matmul(MlirContext c, MlirContext.Value lhs, MlirContext.Value rhs, TensorDescriptor out) {
        long terms = MlirContext.dim(lhs.shape(), lhs.shape().rank() - 1);
        if (terms == 0) return c.zero(out.dataType(), out.shape());
        for (int axis = 0; axis < out.shape().rank(); axis++) {
            if (MlirContext.dim(out.shape(), axis) == 0) return c.zero(out.dataType(), out.shape());
        }
        // Keep half operands in storage precision and narrow only the accumulated dot result.
        var type = out.dataType();
        var accumulation = MlirContext.elementType(type == DataType.FLOAT16 ? DataType.FLOAT32 : type);
        if (lhs.shape().rank() > 2 && rhs.shape().rank() == 2) {
            return c.dotGeneral(c.convert(lhs, type), c.convert(rhs, type),
                    List.of(), List.of(), List.of(lhs.shape().rank() - 1), List.of(0), accumulation);
        }
        int batch = out.shape().rank() - (lhs.shape().rank() > 1 ? 1 : 0) - (rhs.shape().rank() > 1 ? 1 : 0);
        MlirContext.Value left = matmulOperand(c, lhs, out, batch);
        MlirContext.Value right = matmulOperand(c, rhs, out, batch);
        var batchAxes = new ArrayList<Integer>(batch);
        for (int axis = 0; axis < batch; axis++) batchAxes.add(axis);
        return c.dotGeneral(left, right, batchAxes, batchAxes,
                List.of(left.shape().rank() - 1), List.of(batch), accumulation);
    }

    private static MlirContext.Value matmulOperand(MlirContext c, MlirContext.Value value, TensorDescriptor out, int batch) {
        int matrixRank = Math.min(2, value.shape().rank());
        long[] dimensions = new long[batch + matrixRank];
        for (int axis = 0; axis < batch; axis++) dimensions[axis] = MlirContext.dim(out.shape(), axis);
        for (int axis = 0; axis < matrixRank; axis++)
            dimensions[batch + axis] = MlirContext.dim(value.shape(), value.shape().rank() - matrixRank + axis);
        return c.broadcast(c.convert(value, out.dataType()), Shape.of(dimensions));
    }

}
