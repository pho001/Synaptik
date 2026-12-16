package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Crops first, then pads in storage space so that floating encodings survive data movement. */
final class PadLowering {
    private PadLowering() {}

    static MlirContext.Value lower(MlirContext c, List<MlirContext.Value> inputs, TensorDescriptor output,
            IndexOperation.BoundaryPad pad) {
        var input = inputs.getFirst();
        int rank = input.shape().rank();
        var starts = new long[rank];
        var limits = MlirContext.dims(input.shape());
        var low = new long[rank];
        var high = new long[rank];
        boolean crop = false, extend = false, emptyCrop = false, emptyOutput = false;
        boolean constant = pad.mode() == IndexOperation.PadMode.CONSTANT;
        for (int axis = 0; axis < rank; axis++) {
            long before = pad.before().get(axis), after = pad.after().get(axis);
            long extent = limits[axis];
            if (before < -extent) throw new IllegalArgumentException("Pad crops beyond axis " + axis);
            starts[axis] = -Math.min(before, 0);
            limits[axis] = extent + Math.min(after, 0);
            if (limits[axis] < starts[axis]) throw new IllegalArgumentException("Pad crops beyond axis " + axis);
            long remaining = limits[axis] - starts[axis];
            low[axis] = Math.max(before, 0);
            high[axis] = Math.max(after, 0);
            boolean positive = low[axis] != 0 || high[axis] != 0;
            if (positive && remaining == 0 && !constant) {
                throw new IllegalArgumentException("Pad needs samples from empty axis " + axis);
            }
            crop |= starts[axis] != 0 || limits[axis] != extent;
            extend |= positive;
            emptyCrop |= remaining == 0;
            emptyOutput |= remaining == 0 && !positive;
        }
        if (!crop && !extend) return input;
        if (emptyOutput) return c.zero(output.dataType(), output.shape());

        if (emptyCrop) {
            var fill = NativeIndexing.storage(c, inputs.get(1));
            return NativeIndexing.restore(c, c.broadcast(fill, output.shape()), input);
        }
        var stored = NativeIndexing.storage(c, input);
        if (crop) {
            var strides = new long[rank];
            Arrays.fill(strides, 1);
            stored = c.slice(stored, starts, limits, strides);
        }
        if (extend && constant) {
            var fill = NativeIndexing.storage(c, inputs.get(1));
            stored = c.oneRaw("pad", List.of(stored, fill), stored.elementType(), output.shape(),
                    "edge_padding_low = " + MlirContext.i64Array(low) + ", edge_padding_high = "
                            + MlirContext.i64Array(high) + ", interior_padding = " + MlirContext.i64Array(new long[rank]));
        } else if (extend) {
            for (int axis = 0; axis < rank; axis++) {
                if (low[axis] == 0 && high[axis] == 0) continue;
                stored = padAxis(c, stored, axis, low[axis], high[axis], output.shape(), pad.mode());
            }
        }
        return NativeIndexing.restore(c, stored, input);
    }

    private static MlirContext.Value padAxis(MlirContext c, MlirContext.Value data, int axis, long low, long high,
            Shape output, IndexOperation.PadMode mode) {
        long[] sizes = MlirContext.dims(data.shape());
        long extent = sizes[axis];
        sizes[axis] = MlirContext.dim(output, axis);
        var target = Shape.of(sizes);
        if (extent == 1) return c.broadcast(data, target);

        var positions = c.iota(Shape.of(sizes[axis]), 0, DataType.INT64);
        if (low != 0) positions = c.binary("subtract", positions, c.integer(low));
        var indices = switch (mode) {
            case EDGE -> c.binary("minimum", c.binary("maximum", positions, c.integer(0)), c.integer(extent - 1));
            case WRAP -> wrap(c, positions, extent, low);
            case REFLECT -> reflect(c, positions, extent, low, high);
            case CONSTANT -> throw new IllegalArgumentException("Constant Pad does not use boundary coordinates");
        };
        sizes[axis] = 1;
        var offsets = new ArrayList<Integer>(sizes.length - 1);
        for (int i = 0; i < sizes.length; i++) if (i != axis) offsets.add(i);
        var indexed = List.of(axis);
        return NativeIndexing.gather(c, data, indices, target, offsets, indexed, indexed, sizes);
    }

    private static MlirContext.Value wrap(MlirContext c, MlirContext.Value positions, long extent, long low) {
        var period = c.integer(extent);
        var remainder = c.binary("remainder", positions, period);
        if (low == 0) return remainder;
        var zero = c.integer(0);
        return c.binary("add", remainder, c.select(c.compare("LT", remainder, zero), period, zero));
    }

    private static MlirContext.Value reflect(MlirContext c, MlirContext.Value positions, long extent, long low, long high) {
        var distance = low == 0 ? positions : c.unary("abs", positions);
        long last = extent - 1;
        long farthest = Math.max(low, last + high);
        if (farthest <= last) return distance;
        // Avoid doubling the period unless the range actually spans more than one reflection cycle.
        if (farthest - last > last) distance = c.binary("remainder", distance, c.integer(2 * last));
        var endpoint = c.integer(last);
        return c.binary("subtract", endpoint, c.unary("abs", c.binary("subtract", distance, endpoint)));
    }
}
