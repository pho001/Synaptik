package io.github.pho001.synaptik.tensor.ops;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.NarrowInteger;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.internal.ExtentChecks;
import io.github.pho001.synaptik.tensor.operation.ElementwiseOperation;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.OperationInference;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.operation.SliceSpec;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.stream.IntStream;

/**
 * Constructs logical indexing expressions through the shared producer boundary.
 * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSelect"}
 */
public final class IndexOps {
    private IndexOps() {}

    /**
     * Selects one coordinate and removes that axis; negative axes and indices are normalized against the input. Only descriptor compatibility is checked during construction, not index tensor values. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opSelect"}
     * @param input source tensor; must satisfy the operation dtype and rank requirements
     * @param axis selected axis; negative values count from the end
     * @param index coordinate selected on the axis; negative coordinates count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor select(Tensor input, int axis, long index) {
        Objects.requireNonNull(input, "input");
        return new TensorProducer(new IndexOperation.Select(axis, index), List.of(input)).output(0);
    }

    /**
     * Replaces the selected data axis with the entire indices shape, preserving the data dtype. Only descriptor compatibility is checked during construction, not index tensor values. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGather"}
     * @param data source/base tensor whose dtype is retained
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor gather(Tensor data, Tensor indices, int axis) {
        operands(data, indices);
        return new TensorProducer(new IndexOperation.Gather(axis), List.of(data, indices)).output(0);
    }

    /**
     * Looks up rows of a rank-two floating weight table; the output shape is indices shape followed by embedding width. Only descriptor compatibility is checked during construction, not index tensor values. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opEmbedding"}
     * @param weights rank-two floating table [vocabularySize, embeddingWidth]
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor embedding(Tensor weights, Tensor indices) {
        Objects.requireNonNull(weights, "weights");
        Objects.requireNonNull(indices, "indices");
        int rank = weights.descriptor().shape().rank();
        if (rank != 2) throw new IllegalArgumentException("embedding weights rank must be 2: actual=" + rank);
        if (!weights.descriptor().dataType().isFloating()) throw new IllegalArgumentException("embedding weights data type must be BFLOAT16, FLOAT16, FLOAT32, or FLOAT64: " + weights.descriptor().dataType());
        var type = indices.descriptor().dataType();
        if (type != io.github.pho001.synaptik.tensor.dtype.DataType.INT32 && type != io.github.pho001.synaptik.tensor.dtype.DataType.INT64) throw new IllegalArgumentException("embedding indices data type must be INT32 or INT64: " + type);
        return gather(weights, indices, 0);
    }

    /**
     * Gathers elements along one axis. Indices have data rank, with each nonselected extent no larger than
     * the corresponding data extent; output shape equals indices shape. Symbolic extent constraints are
     * checked at specialization. At execution index values must be nonnegative and below the selected
     * data extent. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGatherElements"}
     * @param data source/base tensor whose dtype is retained
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor gatherElements(Tensor data, Tensor indices, int axis) {
        operands(data, indices);
        return new TensorProducer(new IndexOperation.GatherElements(axis), List.of(data, indices)).output(0);
    }

    /**
     * Gathers coordinate tuples stored in the last indices dimension. Output consists of the indices prefix and unindexed data suffix, with shared batch dimensions included once. Only descriptor compatibility is checked during construction, not index tensor values. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGatherNd"}
     * @param data source/base tensor whose dtype is retained
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor gatherNd(Tensor data, Tensor indices) {
        return gatherNd(data, indices, 0);
    }

    /**
     * Gathers coordinate tuples stored in the last indices dimension. Tuple depth is statically known and
     * positive, at most data rank minus the batch count. Output consists of the indices prefix and unindexed
     * data suffix, with equal leading batch extents included once. Symbolic batch equality is checked at
     * specialization. Runtime coordinates must be nonnegative and in bounds. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opGatherNd"}
     * @param data source/base tensor whose dtype is retained
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @param batchDimensions number of leading shared batch axes in data and indices
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor gatherNd(Tensor data, Tensor indices, int batchDimensions) {
        operands(data, indices);
        return new TensorProducer(new IndexOperation.GatherNd(batchDimensions), List.of(data, indices)).output(0);
    }

    /** A scalar violation bit for native indexing: coordinates must be in [0, extent), even for empty results. */
    public static Tensor axisIndexViolation(Tensor indices, Tensor extent) {
        var values = indices.cast(DataType.INT64);
        var zero = Tensor.scalar(ScalarValue.int64(0));
        if (indices.descriptor().shape().equals(Shape.scalar()))
            return values.lessThan(zero).logicalOr(values.greaterOrEqual(extent));
        return values.min().lessThan(zero).logicalOr(values.max().greaterOrEqual(extent));
    }

    /** Widens signed coordinates and replaces negative values with an impossible positive index. */
    public static Tensor nonnegativeOrOutOfBounds(Tensor indices) {
        var wide = indices.cast(DataType.INT64);
        return Tensor.where(wide.lessThan(Tensor.scalar(ScalarValue.int64(0))),
                Tensor.scalar(ScalarValue.int64(Long.MAX_VALUE)), wide);
    }

    /**
     * Translates coordinates in {@code [-extent, 0)} to nonnegative indices. Values outside the range
     * stay invalid so a following indexing operation still rejects them. Extents are nonnegative
     * INT64 values broadcastable to the coordinate shape; the result is INT64.
     */
    public static Tensor normalizeNegativeIndices(Tensor indices, Tensor extents) {
        var descriptor = indices.descriptor();
        var type = descriptor.dataType();
        if (descriptor.hasLogicalFormat() || type != DataType.INT32 && type != DataType.INT64
                || extents.descriptor().dataType() != DataType.INT64 || extents.descriptor().hasLogicalFormat())
            throw new IllegalArgumentException("Indices must be signed INT32/INT64 and extents must be INT64");
        var wide = type == DataType.INT32 ? indices.cast(DataType.INT64) : indices;
        var relative = wide.lessThan(Tensor.scalar(ScalarValue.int64(0))).logicalAnd(wide.greaterOrEqual(extents.neg()));
        return Tensor.where(relative, wide.add(extents), wide);
    }

    /**
     * Normalizes each coordinate in the last indices axis against its corresponding data axis,
     * skipping leading batch axes. An empty tuple indexes the entire remaining slice unchanged.
     */
    public static Tensor normalizeNegativeTuples(Tensor data, Tensor indices, int batchDimensions) {
        var source = data.descriptor().shape();
        var coordinates = indices.descriptor().shape();
        if (batchDimensions < 0 || source.isRanked() && batchDimensions >= source.rank()
                || coordinates.isRanked() && batchDimensions >= coordinates.rank())
            throw new IllegalArgumentException("Tuple batch axes must be smaller than both ranks");
        if (coordinates.isRanked()) {
            var depth = coordinates.dimension(-1).staticSize();
            if (depth.isPresent()) {
                if (depth.getAsLong() == 0) return indices;
                int end = Math.addExact(batchDimensions, Math.toIntExact(depth.getAsLong()));
                if (source.isRanked() && end > source.rank())
                    throw new IllegalArgumentException("Tuple width exceeds the indexed rank");
                return normalizeNegativeIndices(indices, RuntimeShapeOps.shape(data, batchDimensions, end));
            }
        }
        var start = Tensor.scalar(ScalarValue.int64(batchDimensions)).expandDims(0);
        var end = RuntimeShapeOps.shape(indices, -1, Integer.MAX_VALUE).add(start);
        var extents = RuntimeShapeOps.slice(RuntimeShapeOps.shape(data), start, end, null, null);
        return normalizeNegativeIndices(indices, extents);
    }

    /**
     * Adds updates into data at gathered coordinates. Updates have the corresponding gather output shape; repeated destinations accumulate. Only descriptor compatibility is checked during construction, not index tensor values. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterAdd"}
     * @param data source/base tensor whose dtype is retained
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @param updates replacement or accumulated values with the required indexing result shape and data dtype
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor scatterAdd(Tensor data, Tensor indices, Tensor updates, int axis) {
        operands(data, indices, updates);
        return new TensorProducer(new IndexOperation.ScatterAdd(axis), List.of(data, indices, updates)).output(0);
    }

    /**
     * Decomposes axis-slice addition into tuple scatter and movement operations. The decomposition
     * preserves nonnegative indexing, whole-slice updates, and duplicate accumulation.
     */
    public static Tensor scatterAddSlices(Tensor data, Tensor indices, Tensor updates, int rawAxis) {
        OperationInference.infer(new IndexOperation.ScatterAdd(rawAxis),
                List.of(data.descriptor(), indices.descriptor(), updates.descriptor()));
        var shape = data.descriptor().shape();
        int axis = shape.normalizeAxis(rawAxis);
        int rank = shape.rank();
        var indexShape = indices.descriptor().shape();
        var wide = indices.descriptor().dataType() == DataType.INT64 ? indices : indices.cast(DataType.INT64);
        var extent = RuntimeShapeOps.extent(data, axis);
        // A tuple scatter exported to a signed-index format must still reject negative input.
        wide = Tensor.where(wide.lessThan(Tensor.scalar(ScalarValue.int64(0))), extent, wide);
        var tuples = wide.expandDims(-1);
        int[] inverse = null;
        if (axis != 0) {
            if (!indexShape.isRanked())
                throw new IllegalArgumentException("ScatterAdd on a nonleading axis requires ranked indices for slice decomposition");
            var baseOrder = IntStream.concat(IntStream.of(axis), IntStream.range(0, rank).filter(i -> i != axis)).toArray();
            data = data.permute(baseOrder);
            int indexRank = indexShape.rank();
            if (indexRank != 0) {
                updates = updates.permute(IntStream.concat(IntStream.range(axis, axis + indexRank), IntStream.concat(
                        IntStream.range(0, axis), IntStream.range(axis + indexRank, rank - 1 + indexRank))).toArray());
            }
            inverse = new int[rank];
            for (int i = 0; i < rank; i++) inverse[baseOrder[i]] = i;
        }
        var type = data.descriptor().dataType();
        Tensor result;
        if (type == DataType.FLOAT16 || type == DataType.BFLOAT16) {
            var sum = scatterNd(data.cast(DataType.FLOAT32), tuples, updates.cast(DataType.FLOAT32), ScatterReduction.ADD).cast(type);
            var marks = RuntimeShapeOps.full(extent.expandDims(0), ScalarValue.int32(0));
            var touched = scatterNd(marks, tuples, RuntimeShapeOps.full(RuntimeShapeOps.shape(wide), ScalarValue.int32(1)),
                    ScatterReduction.MAX).greaterThan(Tensor.scalar(ScalarValue.int32(0)));
            for (int i = 1; i < rank; i++) touched = touched.expandDims(-1);
            result = Tensor.where(touched, sum, data);
        } else {
            result = scatterNd(data, tuples, updates, ScatterReduction.ADD);
        }
        return inverse == null ? result : result.permute(inverse);
    }

    /**
     * Returns the original data with an exact-coordinate slice's bounds enforced at runtime.
     * The check remains live even when a subsequent read or update has zero lanes.
     */
    public static Tensor checkedSliceOperand(Tensor data, SliceSpec slice) {
        OperationInference.infer(new IndexOperation.Slice(slice), List.of(data.descriptor()));
        return enforceSliceCoordinates(data, slice);
    }

    private static Tensor enforceSliceCoordinates(Tensor data, SliceSpec slice) {
        var shape = data.descriptor().shape();
        Tensor invalid = null;
        for (int i = 0; i < slice.axes().size(); i++) {
            int axis = slice.axes().get(i);
            long length = slice.lengths().get(i);
            if (length == 0 || shape.isRanked() && shape.dimension(axis).isStatic()) continue;
            long first = slice.starts().get(i);
            long last = Math.addExact(first, Math.multiplyExact(length - 1, slice.steps().get(i)));
            var outside = RuntimeShapeOps.extent(data, axis)
                    .lessOrEqual(Tensor.scalar(ScalarValue.int64(Math.max(first, last))));
            invalid = invalid == null ? outside : invalid.logicalOr(outside);
        }
        return checkedOperand(data, invalid);
    }

    static Tensor checkedOperand(Tensor data, Tensor invalid) {
        if (invalid == null) return data;
        return RuntimeShapeOps.reshape(data, RuntimeShapeOps.shape(data).add(checkedZero(invalid)), true, data.descriptor().shape());
    }

    static Tensor checkedZero(Tensor invalid) {
        return ExtentChecks.checkedIndexZero(invalid);
    }

    /**
     * Decomposes a strided slice replacement into a scatter of whole unselected-axis slices.
     * The destination coordinates are unique and remain checked independently of whether the
     * update has any data lanes. The native slice-update primitive can use a more direct kernel.
     */
    public static Tensor scatterUpdateSlices(Tensor data, Tensor update, SliceSpec slice) {
        OperationInference.infer(new IndexOperation.SliceUpdate(slice), List.of(data.descriptor(), update.descriptor()));
        int count = slice.axes().size();
        if (count == 0) return update;
        var shape = data.descriptor().shape();
        int rank = shape.rank();
        var lengths = new long[count];
        var selected = new boolean[rank];
        var order = new int[rank];
        for (int i = 0; i < count; i++) {
            int axis = slice.axes().get(i);
            order[i] = axis;
            selected[axis] = true;
            lengths[i] = slice.lengths().get(i);
        }
        data = enforceSliceCoordinates(data, slice);
        var grid = Shape.of(lengths);
        long sliceCount = grid.elementCount();
        if (sliceCount == 0) return data;
        for (int axis = 0, next = count; axis < rank; axis++) if (!selected[axis]) order[next++] = axis;
        boolean move = false;
        for (int axis = 0; axis < rank; axis++) move |= order[axis] != axis;
        var columns = new Tensor[count];
        for (int i = 0; i < count; i++) {
            var coordinate = Tensor.iota(grid, i, DataType.INT64);
            long step = slice.steps().get(i), first = slice.starts().get(i);
            if (step != 1) coordinate = coordinate.mul(ScalarValue.int64(step));
            if (first != 0) coordinate = coordinate.add(ScalarValue.int64(first));
            columns[i] = count == 1 ? coordinate : coordinate.reshape(sliceCount);
        }
        var tuples = Tensor.stack(-1, columns);
        int[] inverse = null;
        if (move) {
            data = data.permute(order);
            update = update.permute(order);
            inverse = new int[rank];
            for (int axis = 0; axis < rank; axis++) inverse[order[axis]] = axis;
        }
        if (count > 1) {
            var dimensions = new Dimension[rank - count + 1];
            dimensions[0] = new StaticDimension(sliceCount);
            for (int i = count; i < rank; i++) dimensions[i - count + 1] = update.descriptor().shape().dimension(i);
            update = update.reshape(Shape.ofDimensions(dimensions));
        }
        var result = scatterNd(data, tuples, update);
        return inverse == null ? result : result.permute(inverse);
    }

    /**
     * Scatters element updates along one axis with replacement, preserving data shape and dtype.
     * Indices and updates have identical shapes and data rank, with nonselected extents no larger than
     * the corresponding data extents. Index values must be nonnegative and in bounds at execution.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterElements"}
     * @param data source/base tensor whose dtype is retained
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @param updates replacement or accumulated values with the required indexing result shape and data dtype
     * @param axis selected axis; negative values count from the end
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor scatterElements(Tensor data, Tensor indices, Tensor updates, int axis) {
        return scatterElements(data, indices, updates, axis, ScatterReduction.NONE);
    }

    /**
     * Scatters element updates along one axis, preserving data shape and dtype. Indices and updates
     * have identical shapes and data rank, with nonselected extents no larger than the corresponding
     * data extents. Symbolic extent constraints are checked at specialization. At execution index values
     * must be nonnegative and below the selected data extent. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterElements"}
     * @param data source/base tensor whose dtype is retained
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @param updates replacement or accumulated values with the required indexing result shape and data dtype
     * @param axis selected axis; negative values count from the end
     * @param reduction combination or loss reduction policy; NONE is the default for scatter overloads without this argument
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @throws IndexOutOfBoundsException if a selected axis is outside the supported range
     * @see Tensor
     */
    public static Tensor scatterElements(Tensor data, Tensor indices, Tensor updates, int axis, ScatterReduction reduction) {
        operands(data, indices, updates);
        return new TensorProducer(new IndexOperation.ScatterElements(axis, reduction), List.of(data, indices, updates)).output(0);
    }

    /**
     * Scatters coordinate-tuple updates, preserving data shape and dtype. Update shape must equal the corresponding gatherNd result shape. Only descriptor compatibility is checked during construction, not index tensor values. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterNd"}
     * @param data source/base tensor whose dtype is retained
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @param updates replacement or accumulated values with the required indexing result shape and data dtype
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor scatterNd(Tensor data, Tensor indices, Tensor updates) {
        return scatterNd(data, indices, updates, ScatterReduction.NONE, 0);
    }

    /**
     * Scatters coordinate-tuple updates, preserving data shape and dtype. Update shape must equal the corresponding gatherNd result shape. Only descriptor compatibility is checked during construction, not index tensor values. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterNd"}
     * @param data source/base tensor whose dtype is retained
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @param updates replacement or accumulated values with the required indexing result shape and data dtype
     * @param reduction combination or loss reduction policy; NONE is the default for scatter overloads without this argument
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor scatterNd(Tensor data, Tensor indices, Tensor updates, ScatterReduction reduction) {
        return scatterNd(data, indices, updates, reduction, 0);
    }

    /**
     * Scatters coordinate-tuple updates, preserving data shape and dtype. Updates must have exactly the
     * corresponding {@link #gatherNd(Tensor, Tensor, int) gatherNd} shape, extended to allow width-zero
     * tuples that address an entire batch slice. Symbolic extent equality is checked at specialization.
     * Runtime coordinates must be nonnegative and in bounds. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opScatterNd"}
     * @param data source/base tensor whose dtype is retained
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @param updates replacement or accumulated values with the required indexing result shape and data dtype
     * @param reduction combination or loss reduction policy; NONE is the default for scatter overloads without this argument
     * @param batchDimensions number of leading shared batch axes in data and indices
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor scatterNd(Tensor data, Tensor indices, Tensor updates, ScatterReduction reduction, int batchDimensions) {
        operands(data, indices, updates);
        return new TensorProducer(new IndexOperation.ScatterNd(batchDimensions, reduction), List.of(data, indices, updates)).output(0);
    }

    /**
     * Writes a contiguous cache update along a nonbatch axis at one INT64 start per batch, or at
     * zero when starts are omitted. Circular writes normalize signed starts before adding offsets;
     * linear writes reject any window extending beyond the cache. The update cannot exceed capacity.
     * Only whole lanes move: logical encodings and the payloads of floating values are preserved.
     */
    public static Tensor updateCache(Tensor cache, Tensor update, Optional<Tensor> starts, long axis, boolean circular) {
        var shape = cache.descriptor().shape();
        var changes = update.descriptor().shape();
        if (!cache.descriptor().hasSameElementType(update.descriptor()))
            throw new IllegalArgumentException("Cache and update element types must match");
        if (!shape.isRanked() || !changes.isRanked() || shape.rank() != changes.rank())
            throw new IllegalArgumentException("Cache update requires matching known ranks");
        if (axis < -shape.rank() || axis >= shape.rank())
            throw new IllegalArgumentException("Cache update axis is out of range");
        int along = shape.normalizeAxis((int) axis);
        if (along == 0) throw new IllegalArgumentException("Cache update cannot write along the batch axis");
        Tensor invalid = null;
        for (int i = 0; i < shape.rank(); i++) {
            if (i == along || shape.dimension(i).equals(changes.dimension(i))) continue;
            if (differentStaticExtents(shape.dimension(i), changes.dimension(i)))
                throw new IllegalArgumentException("Cache update extent differs outside the sequence axis");
            // Check each axis even when no lanes are written.
            var mismatch = RuntimeShapeOps.extent(update, i).notEqualTo(RuntimeShapeOps.extent(cache, i));
            invalid = invalid == null ? mismatch : invalid.logicalOr(mismatch);
        }
        var batch = shape.dimension(0);
        var capacity = shape.dimension(along);
        var length = changes.dimension(along);
        var limit = RuntimeShapeOps.extent(cache, along);
        var count = RuntimeShapeOps.extent(update, along);
        if (length.isStatic() && capacity.isStatic()) {
            if (length.staticSize().orElseThrow() > capacity.staticSize().orElseThrow())
                throw new IllegalArgumentException("Update length exceeds cache capacity");
        } else if (!length.equals(capacity)) {
            var tooLong = count.greaterThan(limit);
            invalid = invalid == null ? tooLong : invalid.logicalOr(tooLong);
        }
        var start = starts.orElse(null);
        if (start == null) return updateCachePrefix(cache, update, along, count, limit, invalid);

        var type = start.descriptor();
        if (type.dataType() != DataType.INT64 || type.hasLogicalFormat() || !type.shape().isRanked() || type.shape().rank() != 1)
            throw new IllegalArgumentException("Cache starts require an INT64 vector");
        var startBatch = type.shape().dimension(0);
        if (differentStaticExtents(batch, startBatch)) throw new IllegalArgumentException("Cache needs one start per batch");
        if (!batch.equals(startBatch)) {
            var mismatch = RuntimeShapeOps.extent(start, 0).notEqualTo(RuntimeShapeOps.extent(cache, 0));
            invalid = invalid == null ? mismatch : invalid.logicalOr(mismatch);
        }
        var offsets = Tensor.iota(Shape.ofDimensions(length), 0, DataType.INT64);
        if (invalid != null) offsets = offsets.add(checkedZero(invalid));
        var positions = offsets.expandDims(0);
        if (circular) {
            var divisor = limit.maximum(Tensor.scalar(ScalarValue.int64(1)));
            var normalized = new TensorProducer(ElementwiseOperation.NumericBinary.MOD, List.of(start, divisor)).output(0).expandDims(1);
            var tail = limit.sub(normalized);
            positions = Tensor.where(positions.lessThan(tail), normalized.add(positions), positions.sub(tail));
        } else {
            var outside = start.lessThan(Tensor.scalar(ScalarValue.int64(0))).logicalOr(start.greaterThan(limit.sub(count)));
            positions = start.add(checkedZero(outside)).expandDims(1).add(positions);
        }
        var grid = Shape.ofDimensions(batch, length);
        var batchOffsets = Tensor.iota(Shape.ofDimensions(batch), 0, DataType.INT64).mul(limit).expandDims(1);
        if (!positions.descriptor().shape().equals(grid)) positions = positions.expand(grid);
        // Address whole slices in the collapsed cache with one coordinate. Interleaved
        // batch/position tuples become strided column views when lowering index checks.
        var keys = batchOffsets.add(positions)
                .reshape(Shape.ofDimensions(DimensionExpressions.multiply(batch, length), new StaticDimension(1)));
        if (along == 1) return updateCacheRows(cache, keys, update);
        var order = new int[shape.rank()];
        for (int i = 0; i < order.length; i++) order[i] = i;
        order[1] = along;
        order[along] = 1;
        return updateCacheRows(cache.permute(order), keys, update.permute(order)).permute(order);
    }

    private static Tensor updateCachePrefix(Tensor cache, Tensor update, int axis, Tensor count, Tensor limit, Tensor invalid) {
        var shape = cache.descriptor().shape();
        var capacity = shape.dimension(axis);
        var length = update.descriptor().shape().dimension(axis);
        if (invalid == null) {
            if (length.equals(capacity)) return update;
            if (length.isStatic() && capacity.isStatic()) {
                long first = length.staticSize().orElseThrow();
                if (first == 0) return cache;
                var suffix = cache.slice(new long[]{first}, new long[]{capacity.staticSize().orElseThrow()},
                        new int[]{axis}, new long[]{1});
                return Tensor.concat(axis, update, suffix);
            }
        }
        var dimensions = shape.dimensions().toArray(Dimension[]::new);
        dimensions[axis] = DimensionExpressions.rangeLength(length, 0, capacity, 0, 1);
        var first = invalid == null ? count : count.add(checkedZero(invalid));
        var suffix = RuntimeShapeOps.slice(cache, first.expandDims(0), limit.expandDims(0),
                Tensor.full(Shape.of(1), ScalarValue.int64(axis)), null, Shape.ofDimensions(dimensions));
        var joined = Tensor.concat(axis, update, suffix);
        return joined.descriptor().shape().equals(shape) ? joined
                : RuntimeShapeOps.reshape(joined, RuntimeShapeOps.shape(cache), true, shape);
    }

    private static Tensor updateCacheRows(Tensor cache, Tensor keys, Tensor update) {
        var shape = cache.descriptor().shape();
        return scatterNd(cache.reshape(cacheRows(shape)), keys, update.reshape(cacheRows(update.descriptor().shape())))
                .reshape(shape);
    }

    private static Shape cacheRows(Shape shape) {
        var dimensions = new Dimension[shape.rank() - 1];
        dimensions[0] = DimensionExpressions.multiply(shape.dimension(0), shape.dimension(1));
        for (int i = 1; i < dimensions.length; i++) dimensions[i] = shape.dimension(i + 1);
        return Shape.ofDimensions(dimensions);
    }

    private static boolean differentStaticExtents(Dimension left, Dimension right) {
        return left.isStatic() && right.isStatic() && left.staticSize().orElseThrow() != right.staticSize().orElseThrow();
    }

    /**
     * Decomposes batched tuple updates into ordinary ScatterND with explicit batch coordinates.
     * Checks real batch extents, nonnegative coordinate bounds, and uniqueness for replacement even
     * if the selected data slices contain no lanes. The native batched primitive remains available.
     */
    public static Tensor scatterNdBatches(Tensor data, Tensor indices, Tensor updates, ScatterReduction reduction,
                                          int batchDimensions) {
        if (batchDimensions == 0) return scatterNd(data, indices, updates, reduction);
        OperationInference.infer(new IndexOperation.ScatterNd(batchDimensions, reduction),
                List.of(data.descriptor(), indices.descriptor(), updates.descriptor()));
        var shape = indices.descriptor().shape();
        var base = data.descriptor().shape();
        if (!shape.isRanked() || !base.isRanked())
            throw new IllegalArgumentException("Batched ScatterND decomposition requires ranked data and indices");
        int last = shape.rank() - 1;
        int depth = Math.toIntExact(shape.dimension(last).staticSize().orElseThrow());
        var grid = Shape.ofDimensions(shape.dimensions().subList(0, last).toArray(Dimension[]::new));
        var columns = new Tensor[batchDimensions + (depth == 0 ? 0 : 1)];
        Tensor invalid = null;
        for (int axis = 0; axis < batchDimensions; axis++) {
            if (!base.dimension(axis).isStatic() || !shape.dimension(axis).isStatic()) {
                invalid = RuntimeShapeOps.shape(indices, 0, batchDimensions)
                        .notEqualTo(RuntimeShapeOps.shape(data, 0, batchDimensions)).any();
                break;
            }
        }
        for (int axis = 0; axis < batchDimensions; axis++) {
            columns[axis] = Tensor.iota(grid, axis, DataType.INT64).expandDims(-1);
        }
        if (depth != 0) {
            var wide = indices.descriptor().dataType() == DataType.INT64 ? indices : indices.cast(DataType.INT64);
            columns[batchDimensions] = wide;
            var extents = RuntimeShapeOps.shape(data, batchDimensions, batchDimensions + depth);
            var outside = wide.lessThan(Tensor.scalar(ScalarValue.int64(0))).logicalOr(wide.greaterOrEqual(extents)).any();
            invalid = invalid == null ? outside : invalid.logicalOr(outside);
        }
        var tuples = columns.length == 1 ? columns[0] : Tensor.concat(-1, columns);
        if (invalid != null) tuples = tuples.add(checkedZero(invalid));
        return scatterNd(data, tuples, updates, reduction);
    }

    /** Rejects repeated replacement coordinates within one ScatterElements axis slice. */
    public static Tensor checkedScatterElementsReplacementTarget(Tensor data, Tensor indices, int axis) {
        var shape = plainCoordinateShape(indices);
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var one = Tensor.scalar(ScalarValue.int64(1));
        Tensor rows = indices, positions;
        if (shape.isRanked()) {
            axis = shape.normalizeAxis(axis);
            var extent = shape.dimension(axis);
            if (extent.staticSize().orElse(Long.MAX_VALUE) <= 1) return data;
            positions = Tensor.iota(Shape.ofDimensions(extent), 0, DataType.INT64);
        } else {
            // Preserve the coordinates of every independent slice without needing its concrete rank.
            var count = RuntimeShapeOps.extent(indices, axis);
            var left = RuntimeShapeOps.shape(indices, 0, axis).prod();
            var right = axis == -1 ? one : RuntimeShapeOps.shape(indices, Math.incrementExact(axis), Integer.MAX_VALUE).prod();
            var middle = DimensionExpressions.unknown(0, Optional.empty());
            var view = Shape.ofDimensions(DimensionExpressions.unknown(0, Optional.empty()), middle,
                    DimensionExpressions.unknown(0, Optional.empty()));
            rows = RuntimeShapeOps.reshape(indices, Tensor.stack(0, left, count, right), true, view);
            positions = RuntimeShapeOps.iota(count, Shape.ofDimensions(middle));
            axis = 1;
        }
        var sorted = rows.sort(axis);
        var previous = sorted.gather(positions.sub(one).maximum(zero), axis);
        var test = positions.greaterThan(zero);
        for (int i = 0; i < rows.descriptor().shape().rank(); i++) if (i != axis) test = test.expandDims(i);
        var repeated = sorted.equalTo(previous).logicalAnd(test).cast(DataType.INT64).sum().greaterThan(zero);
        return checkedOperand(data, repeated);
    }

    /**
     * Retains replacement ScatterND's unique-destination contract in a portable graph, even
     * when the updated slices have no lanes. Reduction scatters deliberately do not use this check.
     */
    public static Tensor checkedScatterNdReplacementTarget(Tensor data, Tensor indices) {
        var shape = plainCoordinateShape(indices);
        Dimension queries = new StaticDimension(1);
        Dimension width;
        if (shape.isRanked()) {
            int last = shape.rank() - 1;
            if (last < 0) throw new IllegalArgumentException("ScatterND indices must have rank at least one");
            for (int axis = 0; axis < last; axis++) queries = DimensionExpressions.multiply(queries, shape.dimension(axis));
            width = shape.dimension(last);
        } else {
            queries = DimensionExpressions.unknown(0, Optional.empty());
            width = DimensionExpressions.unknown(0, Optional.empty());
        }
        var knownCount = queries.staticSize();
        if (knownCount.isPresent() && knownCount.getAsLong() <= 1) return data;
        var count = knownCount.isPresent() ? Tensor.scalar(ScalarValue.int64(knownCount.getAsLong()))
                : RuntimeShapeOps.shape(indices, 0, -1).prod();
        var zero = Tensor.scalar(ScalarValue.int64(0));
        var one = Tensor.scalar(ScalarValue.int64(1));
        var fixedWidth = width.staticSize();
        if (fixedWidth.orElse(-1) == 0) return checkedOperand(data, count.greaterThan(one));
        var rows = shape.isRanked() && shape.rank() == 2 ? indices
                : RuntimeShapeOps.reshape(indices, Tensor.stack(0, count, RuntimeShapeOps.extent(indices, -1)), true,
                        Shape.ofDimensions(queries, width));
        var orderShape = Shape.ofDimensions(queries);
        var positions = shape.isRanked() ? Tensor.iota(orderShape, 0, DataType.INT64) : RuntimeShapeOps.iota(count, orderShape);
        Tensor order;
        if (fixedWidth.isPresent() && fixedWidth.getAsLong() > 1) {
            // Tuple width is bounded by tensor rank. Specialize short fixed tuples without a loop ABI.
            order = positions;
            for (int column = Math.toIntExact(fixedWidth.getAsLong()) - 1; column >= 0; column--)
                order = UniqueOps.orderColumn(rows.select(1, column), order);
        } else order = UniqueOps.rowOrder(rows, positions);
        var ordered = rows.gather(order, 0);
        var preceding = ordered.gather(positions.sub(one).maximum(zero), 0);
        var sameRow = ordered.notEqualTo(preceding).cast(DataType.INT64).sum(1, false).equalTo(zero);
        var repeated = positions.greaterThan(zero).logicalAnd(sameRow).cast(DataType.INT64).sum().greaterThan(zero);
        return checkedOperand(data, repeated);
    }

    private static Shape plainCoordinateShape(Tensor indices) {
        var descriptor = indices.descriptor();
        if (descriptor.hasLogicalFormat() || descriptor.dataType() != DataType.INT32 && descriptor.dataType() != DataType.INT64)
            throw new IllegalArgumentException("Scatter indices must be plain INT32 or INT64");
        return descriptor.shape();
    }

    /**
     * Portable form of native floating minimum/maximum scatter. Compares represented
     * values (including signed zero and subnormals) and only canonicalizes a NaN at a written destination.
     */
    public static Tensor floatingScatterExtrema(Tensor data, Tensor indices, Tensor updates, IndexOperation operation) {
        var reduction = switch (operation) {
            case IndexOperation.ScatterElements scatter -> scatter.reduction();
            case IndexOperation.ScatterNd scatter -> scatter.reduction();
            default -> throw new IllegalArgumentException("Expected ScatterElements or ScatterND");
        };
        var type = data.descriptor().dataType();
        if (!type.isFloating() || (reduction != ScatterReduction.MIN && reduction != ScatterReduction.MAX))
            throw new IllegalArgumentException("Expected floating Scatter MIN or MAX");
        OperationInference.infer(operation, List.of(data.descriptor(), indices.descriptor(), updates.descriptor()));
        var integer = type == DataType.FLOAT64 ? DataType.INT64 : DataType.INT32;
        var narrow = type.bitWidth() == 16 ? NarrowInteger.INT16 : type.bitWidth() == 8 ? NarrowInteger.INT8 : null;
        var word = narrow == null ? new TensorDescriptor(integer, Shape.scalar()) : new TensorDescriptor(narrow, Shape.scalar());
        var lowMask = scalarKey(integer, type == DataType.FLOAT64 ? Long.MAX_VALUE : (1L << (type.bitWidth() - 1)) - 1);
        var maxMagnitude = scalarKey(integer, type.floatingOrderedMagnitudeLimit());
        var nan = Tensor.scalar(ReductionOps.keyLimit(integer, reduction == ScatterReduction.MAX));
        var original = scatterStorageWord(data, word);
        var base = scatterFloatKey(original, lowMask, maxMagnitude, nan);
        var changed = scatterFloatKey(scatterStorageWord(updates, word), lowMask, maxMagnitude, nan);
        var result = new TensorProducer(operation, List.of(base, indices, changed)).output(0);

        // Select before decoding: floating selection may quiet or canonicalize low-format NaNs.
        var maskOperation = switch (operation) {
            case IndexOperation.ScatterElements scatter -> new IndexOperation.ScatterElements(scatter.axis(), ScatterReduction.MAX);
            case IndexOperation.ScatterNd scatter -> new IndexOperation.ScatterNd(scatter.batchDimensions(), ScatterReduction.MAX);
            default -> throw new AssertionError(operation);
        };
        var untouched = scatterMask(data, 0);
        var written = scatterMask(updates, 1);
        var touched = new TensorProducer(maskOperation, List.of(untouched, indices, written)).output(0);
        var bits = Tensor.where(touched.notEqualTo(scalarKey(DataType.INT32, 0)), flipNegativeWord(result, lowMask), original);
        if (narrow != null) bits = new TensorProducer(new IndexOperation.NarrowIntegerCast(narrow), List.of(bits)).output(0);
        return scatterBitCast(bits, data.descriptor());
    }

    private static Tensor scatterStorageWord(Tensor value, TensorDescriptor word) {
        var bits = scatterBitCast(value, word);
        return word.hasLogicalFormat() ? bits.cast(DataType.INT32) : bits;
    }

    private static Tensor scatterFloatKey(Tensor bits, Tensor mask, Tensor limit, Tensor nan) {
        var magnitude = new TensorProducer(ElementwiseOperation.Bitwise.AND, List.of(bits, mask)).output(0);
        return Tensor.where(magnitude.greaterThan(limit), nan, flipNegativeWord(bits, mask));
    }

    private static Tensor flipNegativeWord(Tensor word, Tensor mask) {
        var flipped = new TensorProducer(ElementwiseOperation.Bitwise.XOR, List.of(word, mask)).output(0);
        return Tensor.where(word.lessThan(scalarKey(word.descriptor().dataType(), 0)), flipped, word);
    }

    private static Tensor scatterBitCast(Tensor input, TensorDescriptor type) {
        if (!input.descriptor().hasLogicalFormat() && !type.hasLogicalFormat())
            return new TensorProducer(new ElementwiseOperation.BitCast(type.dataType()), List.of(input)).output(0);
        return new TensorProducer(new IndexOperation.LogicalBitCast(input.descriptor().withShape(Shape.scalar()),
                type.withShape(Shape.scalar())), List.of(input)).output(0);
    }

    private static Tensor scatterMask(Tensor like, int value) {
        var shape = like.descriptor().shape();
        var scalar = ScalarValue.int32(value);
        return shape.isFullyStatic() ? Tensor.full(shape, scalar) : RuntimeShapeOps.full(RuntimeShapeOps.shape(like), scalar, shape);
    }

    private static Tensor scalarKey(DataType integer, long value) {
        return Tensor.scalar(integer == DataType.INT64 ? ScalarValue.int64(value) : ScalarValue.int32(Math.toIntExact(value)));
    }

    /** Checks the count and range of the prefix lengths consumed by sequence reversal. */
    public static Tensor checkedReverseLengths(Tensor data, Tensor lengths, int batchAxis, int timeAxis) {
        var source = data.descriptor();
        var counts = lengths.descriptor();
        OperationInference.infer(new IndexOperation.ReverseSequence(batchAxis, timeAxis), List.of(source, counts));
        int batch = source.shape().normalizeAxis(batchAxis);
        var time = RuntimeShapeOps.extent(data, timeAxis);
        if (!source.shape().dimension(batch).isStatic() || !counts.shape().dimension(0).isStatic()) {
            var actual = RuntimeShapeOps.shape(lengths);
            var expected = RuntimeShapeOps.shape(data, batch, batch + 1);
            lengths = RuntimeShapeOps.reshape(lengths, RuntimeShapeOps.requireMatchingExtents(actual, expected), true, counts.shape());
        }
        var invalid = lengths.lessThan(Tensor.scalar(ScalarValue.int64(0))).logicalOr(lengths.greaterThan(time));
        return lengths.add(checkedZero(invalid));
    }

    /**
     * Appends a positive-depth class axis to integer indices and produces a Boolean one-hot mask. Only descriptor compatibility is checked during construction, not index tensor values. Integer indices do not receive gradients.
     *
     * {@snippet class="io.github.pho001.synaptik.examples.docs.FrontendExamples" region="opOneHot"}
     * @param indices INT32 or INT64 index tensor; values are not read during symbolic construction
     * @param depth positive number of classes in the appended output dimension
     * @return lazy output with the shape and dtype described above
     * @throws NullPointerException if a required reference argument or list element is null
     * @throws IllegalArgumentException if dtype, shape or metadata violates the stated requirements
     * @see Tensor
     */
    public static Tensor oneHot(Tensor indices, long depth) {
        Objects.requireNonNull(indices, "indices");
        return new TensorProducer(new IndexOperation.OneHot(depth), List.of(indices)).output(0);
    }

    /** Portable decomposition of strict one-hot indices. Invalid coordinates must not wrap or become all-off rows. */
    public static Tensor oneHotByComparison(Tensor indices, long depth) {
        OperationInference.infer(new IndexOperation.OneHot(depth), List.of(indices.descriptor()));
        var values = indices.cast(DataType.INT64);
        var invalid = values.lessThan(Tensor.scalar(ScalarValue.int64(0)))
                .logicalOr(values.greaterOrEqual(Tensor.scalar(ScalarValue.int64(depth))));
        var checked = values.add(checkedZero(invalid));
        return matchOneHot(checked, Tensor.iota(Shape.of(depth), 0, DataType.INT64), indices.descriptor().shape().rank());
    }

    /** Selects the two typed off/on values; unmatched or nonfinite indices produce the off value. */
    public static Tensor oneHotValues(Tensor indices, Tensor depth, Tensor labels, Tensor values, int axis, boolean wrapNegative) {
        if (!values.descriptor().shape().equals(Shape.of(2)))
            throw new IllegalArgumentException("OneHot values must be a vector of two elements");
        var coordinates = indices.cast(DataType.INT64);
        if (wrapNegative) coordinates = normalizeNegativeIndices(coordinates, depth);
        var selected = matchOneHot(coordinates, labels, axis);
        if (indices.descriptor().dataType().isFloating())
            selected = selected.logicalAnd(indices.isInf().logicalOr(indices.isNaN()).logicalNot().expandDims(axis));
        return Tensor.where(selected, values.select(0, 1), values.select(0, 0));
    }

    private static Tensor matchOneHot(Tensor indices, Tensor labels, int axis) {
        int rank = indices.descriptor().shape().rank();
        for (int i = 0; i < rank; i++) labels = labels.expandDims(i < axis ? i : i + 1);
        return indices.expandDims(axis).equalTo(labels);
    }

    private static void operands(Tensor data, Tensor indices) {
        Objects.requireNonNull(data, "data");
        Objects.requireNonNull(indices, "indices");
    }

    private static void operands(Tensor data, Tensor indices, Tensor updates) {
        operands(data, indices);
        Objects.requireNonNull(updates, "updates");
    }
}
