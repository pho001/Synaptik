package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;

final class ReverseSequenceLowering {
    private ReverseSequenceLowering() {}

    static MlirContext.Value lower(MlirContext c, MlirContext.Value data, MlirContext.Value lengths,
            TensorDescriptor out, IndexOperation.ReverseSequence op) {
        Shape shape = data.shape();
        int batchAxis = shape.normalizeAxis(op.batchAxis());
        int timeAxis = shape.normalizeAxis(op.timeAxis());
        long batch = MlirContext.dim(shape, batchAxis);
        long time = MlirContext.dim(shape, timeAxis);
        if (batch == 0) return data; // There are no sequence lengths to validate.

        MlirContext.Value sizes = c.convert(lengths, DataType.INT64);
        c.require(c.binary("and", c.compare("GE", sizes, c.integer(0)),
                c.compare("LE", sizes, c.integer(time))), "ReverseSequence lengths must be between zero and the time extent");
        long[] slices = MlirContext.dims(shape);
        for (long extent : slices) if (extent == 0) return data;

        // Keep the two index axes in their original order so the gather writes the final layout.
        int indexBatch = batchAxis < timeAxis ? 0 : 1;
        Shape indexShape = indexBatch == 0 ? Shape.of(batch, time) : Shape.of(time, batch);
        MlirContext.Value length = c.broadcast(sizes, indexShape, List.of(indexBatch));
        MlirContext.Value position = c.iota(indexShape, 1 - indexBatch, DataType.INT64);
        MlirContext.Value reversed = c.binary("subtract", c.binary("subtract", length, c.integer(1)), position);
        MlirContext.Value indices = c.select(c.compare("LT", position, length), reversed, position);

        // Batch coordinates are implicit; one time index addresses an entire slice of the other axes.
        var offsets = new ArrayList<Integer>(shape.rank() - 2);
        for (int axis = 0; axis < shape.rank(); axis++) {
            if (axis != batchAxis && axis != timeAxis) offsets.add(axis);
        }
        slices[batchAxis] = slices[timeAxis] = 1;
        String attributes = "dimension_numbers = #stablehlo.gather<offset_dims = " + offsets
                + ", collapsed_slice_dims = [" + timeAxis + "], operand_batching_dims = [" + batchAxis
                + "], start_indices_batching_dims = [" + indexBatch + "], start_index_map = [" + timeAxis
                + "], index_vector_dim = 2>, slice_sizes = " + MlirContext.i64Array(slices)
                + ", indices_are_sorted = false";
        MlirContext.Value stored = NativeIndexing.storage(c, data);
        MlirContext.Value result = NativeIndexing.restore(c, c.oneRaw("gather", List.of(stored, indices),
                stored.elementType(), out.shape(), attributes), data);

        MlirContext.Value mask = c.activityMask(data);
        if (mask != null) mask = c.oneRaw("gather", List.of(mask, indices), "i1", out.shape(), attributes);
        MlirContext.Value lengthMask = c.activityMask(lengths);
        if (lengthMask != null) {
            lengthMask = c.broadcast(lengthMask, out.shape(), List.of(batchAxis));
            mask = mask == null ? lengthMask : c.binary("and", mask, lengthMask);
        }
        if (mask != null) c.recordActivity(result, mask);
        return result;
    }
}
