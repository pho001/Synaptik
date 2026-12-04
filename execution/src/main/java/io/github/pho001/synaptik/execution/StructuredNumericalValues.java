package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeBroadcast;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Host layout operations for values whose storage cannot enter a provider tensor kernel. */
final class StructuredNumericalValues {
    private static final int MAX_LAYOUT_RANK = 32;

    private StructuredNumericalValues() {}

    static List<? extends Value> execute(ValueOperation step, List<Value> inputs) {
        var parameters = step.integers();
        var first = inputs.getFirst();
        return List.of(switch (step.kind()) {
            case VALUE_TRANSPOSE -> transpose(first, parameters.isEmpty() ? null : parameters.subList(1, parameters.size()));
            case VALUE_WHERE -> where(StructuredTensors.tensor(first, "Where"), inputs.get(1), inputs.get(2));
            case VALUE_RESHAPE -> reshape(first, vector(inputs.get(1), "Reshape shape"), parameters.getFirst() != 0);
            case VALUE_CONCAT -> concat(inputs, parameters.getFirst(), false);
            case VALUE_SHAPE -> shapeValue(shape(first), parameters.getFirst(), parameters.get(1));
            case VALUE_SIZE -> StructuredTensors.index(shape(first).elementCount());
            case VALUE_NONZERO -> nonzero(first);
            case VALUE_GATHER -> gather(first, integers(inputs.get(1), false, "Gather indices"), parameters.getFirst());
            case VALUE_FLATTEN -> flatten(first, parameters.getFirst());
            case VALUE_EXPAND -> expand(first, vector(inputs.get(1), "Expand shape"));
            case VALUE_SQUEEZE, VALUE_UNSQUEEZE -> {
                long[] axes = null;
                if (!parameters.isEmpty()) {
                    axes = new long[parameters.size() - 1];
                    for (int i = 0; i < axes.length; i++) axes[i] = parameters.get(i + 1);
                } else if (inputs.size() > 1 && inputs.get(1) != null) {
                    axes = vector(inputs.get(1), "Squeeze/Unsqueeze axes");
                }
                yield switch (step.kind()) {
                    case VALUE_SQUEEZE -> squeeze(first, axes);
                    default -> unsqueeze(first, axes);
                };
            }
            case VALUE_CENTER_CROP_PAD -> centerCropPad(first, vector(inputs.get(1), true, "CenterCropPad shape"), parameters);
            case VALUE_TENSOR_SCATTER -> tensorScatter(first, inputs.get(1), inputs.size() == 3
                    ? integers(inputs.get(2), true, "TensorScatter indices") : null, parameters);
            case COMPLEX_COL2IM -> col2im((ComplexTensorValue) first, vector(inputs.get(1), "Col2Im image_shape"),
                    vector(inputs.get(2), "Col2Im block_shape"), parameters);
            default -> throw new IllegalArgumentException("Not a native tensor layout operation: " + step.kind());
        });
    }

    private static ComplexTensorValue col2im(ComplexTensorValue source, long[] image, long[] block, List<Long> geometry) {
        int rank = geometry.size() / 4;
        require(source.shape().rank() == 3 && image.length == rank && block.length == rank,
                "Col2Im columns or geometry rank differs");
        long[] grid = new long[rank], starts = new long[rank], strides = new long[rank], dilations = new long[rank];
        long cells = 1, windows = 1, pixels = 1;
        for (int i = 0; i < rank; i++) {
            require(image[i] >= 0 && block[i] > 0, "Col2Im image extents must be nonnegative and block extents positive");
            starts[i] = geometry.get(i);
            strides[i] = geometry.get(2 * rank + i);
            dilations[i] = geometry.get(3 * rank + i);
            long padded = Math.addExact(image[i], Math.addExact(starts[i], geometry.get(rank + i)));
            long receptive = Math.incrementExact(Math.multiplyExact(block[i] - 1, dilations[i]));
            grid[i] = padded < receptive ? 0 : (padded - receptive) / strides[i] + 1;
            windows = Math.multiplyExact(windows, grid[i]);
            cells = Math.multiplyExact(cells, block[i]);
            pixels = Math.multiplyExact(pixels, image[i]);
        }
        long batch = source.shape().dimension(0).staticSize().orElseThrow();
        long packed = source.shape().dimension(1).staticSize().orElseThrow();
        require(packed % cells == 0 && source.shape().dimension(2).staticSize().orElseThrow() == windows,
                "Col2Im columns shape differs from the requested geometry");
        long channels = packed / cells;
        long[] dimensions = new long[rank + 2];
        dimensions[0] = batch;
        dimensions[1] = channels;
        System.arraycopy(image, 0, dimensions, 2, rank);
        var shape = Shape.of(dimensions);
        var precision = source.type().precision();
        var storage = ComplexTensorValue.storage(precision, shape.elementCount());
        byte[] bytes = new byte[HostValue.byteLength(storage)];
        if (bytes.length != 0 && windows != 0) {
            var input = source.interleaved().data();
            var output = MemorySegment.ofArray(bytes);
            var positions = new long[rank];
            boolean wide = storage.dataType() == DataType.FLOAT64;
            long columnPlane = cells * windows, planes = batch * channels;
            for (long cell = 0; cell < cells; cell++) {
                long digits = cell;
                for (int axis = rank - 1; axis >= 0; axis--) {
                    positions[axis] = digits % block[axis] * dilations[axis] - starts[axis];
                    digits /= block[axis];
                }
                window: for (long window = 0; window < windows; window++) {
                    long pixel = 0, pitch = 1;
                    digits = window;
                    for (int axis = rank - 1; axis >= 0; axis--) {
                        long location = positions[axis] + digits % grid[axis] * strides[axis];
                        if (location < 0 || location >= image[axis]) continue window;
                        pixel += location * pitch;
                        pitch *= image[axis];
                        digits /= grid[axis];
                    }
                    long column = cell * windows + window;
                    for (long plane = 0; plane < planes; plane++) {
                        long from = 2 * (plane * columnPlane + column);
                        long to = 2 * (plane * pixels + pixel);
                        if (wide) {
                            var lane = ValueLayout.JAVA_DOUBLE_UNALIGNED;
                            output.setAtIndex(lane, to, output.getAtIndex(lane, to) + input.getAtIndex(lane, from));
                            output.setAtIndex(lane, to + 1, output.getAtIndex(lane, to + 1) + input.getAtIndex(lane, from + 1));
                        } else {
                            var lane = ValueLayout.JAVA_FLOAT_UNALIGNED;
                            output.setAtIndex(lane, to, output.getAtIndex(lane, to) + input.getAtIndex(lane, from));
                            output.setAtIndex(lane, to + 1, output.getAtIndex(lane, to + 1) + input.getAtIndex(lane, from + 1));
                        }
                    }
                }
            }
        }
        return ComplexTensorValue.of(precision, shape, HostValue.adoptCanonical(storage, bytes));
    }

    private static Value transpose(Value input, List<Long> permutation) {
        var in = shape(input).toLongArray();
        int rank = in.length;
        require(permutation == null || permutation.size() == rank, "Transpose permutation must contain every axis");
        var out = new long[rank];
        var seen = new boolean[rank];
        var axes = new int[rank];
        int lastMovingAxis = -1;
        boolean reordered = false;
        for (int i = 0; i < rank; i++) {
            long axis = permutation == null ? rank - 1 - i : permutation.get(i);
            require(axis >= 0 && axis < rank && !seen[(int) axis], "Transpose permutation must contain each axis exactly once");
            int current = (int) axis;
            seen[current] = true;
            axes[i] = current;
            out[i] = in[current];
            if (out[i] > 1) {
                reordered |= current < lastMovingAxis;
                lastMovingAxis = current;
            }
        }
        var target = Shape.of(out);
        if (!reordered || target.elementCount() == 0) return view(input, target);
        var source = strides(in);
        var mapping = new long[rank];
        for (int i = 0; i < rank; i++) mapping[i] = source[axes[i]];
        var result = new Remap(input, target);
        var divisor = strides(out);
        for (int i = 0; i < result.count; i++) result.copy(input, offset(i, divisor, mapping), i, 1);
        return result.finish();
    }

    private static Value where(HostValue condition, Value yes, Value no) {
        require(condition.descriptor().dataType() == DataType.BOOL, "Where condition must be BOOL");
        sameElement(yes, no, "Where");
        var when = condition.descriptor().shape();
        var left = shape(yes);
        var right = shape(no);
        var target = ShapeBroadcast.broadcast(ShapeBroadcast.broadcast(when, left), right);
        if (when.rank() == 0) {
            var selected = condition.data().get(ValueLayout.JAVA_BYTE, 0) != 0 ? yes : no;
            return broadcast(selected, target);
        }
        var result = new Remap(yes, target);
        if (result.count == 0) return result.finish();
        var predicate = when.equals(target) ? null : broadcastStrides(when, target.rank());
        var a = left.equals(target) ? null : broadcastStrides(left, target.rank());
        var b = right.equals(target) ? null : broadcastStrides(right, target.rank());
        var divisor = predicate == null && a == null && b == null ? null : strides(target.toLongArray());
        var truth = condition.data();
        for (int i = 0; i < result.count; i++) {
            if (truth.get(ValueLayout.JAVA_BYTE, offset(i, divisor, predicate)) != 0)
                result.copy(yes, offset(i, divisor, a), i, 1);
            else result.copy(no, offset(i, divisor, b), i, 1);
        }
        return result.finish();
    }

    private static Value reshape(Value input, long[] target, boolean allowZero) {
        var source = shape(input);
        int inferred = -1;
        for (int i = 0; i < target.length; i++) {
            long size = target[i];
            require(size >= -1, "Invalid Reshape extent: " + size);
            if (size == -1) {
                require(inferred < 0, "Reshape allows only one inferred extent");
                inferred = i;
                target[i] = 1;
            } else if (size == 0 && !allowZero) {
                require(i < source.rank(), "Reshape zero cannot copy a missing input axis");
                target[i] = extent(source, i);
            }
        }
        long elements = source.elementCount();
        long known = product(target, 0, target.length);
        if (inferred >= 0) {
            require(known != 0 && elements % known == 0, "Reshape inferred extent is ambiguous or inexact");
            target[inferred] = elements / known;
        } else require(known == elements, "Reshape changes the element count");
        return view(input, Shape.of(target));
    }

    static Value concat(SequenceValue source, int axis, boolean newAxis) {
        return concat(source.elements(), axis, newAxis);
    }

    static Value concat(List<Value> inputs, long axis, boolean newAxis) {
        require(!inputs.isEmpty(), "Concatenation requires at least one input");
        var first = inputs.getFirst();
        var sample = shape(first);
        int rank = sample.rank();
        int joined = axis(axis, rank + (newAxis ? 1 : 0), "Concat");
        var dims = new long[rank + (newAxis ? 1 : 0)];
        for (int i = 0; i < rank; i++) {
            if (newAxis) dims[i < joined ? i : i + 1] = extent(sample, i);
            else if (i != joined) dims[i] = extent(sample, i);
        }
        if (newAxis) dims[joined] = inputs.size();
        for (var value : inputs) {
            sameElement(first, value, "Concat");
            var current = shape(value);
            require(current.rank() == rank, "Concat ranks differ");
            for (int i = 0; i < rank; i++) {
                long size = extent(current, i);
                if (!newAxis && i == joined) dims[joined] = Math.addExact(dims[joined], size);
                else require(size == extent(sample, i), "Concat non-joined dimensions differ");
            }
        }
        var target = Shape.of(dims);
        if (inputs.size() == 1) return view(first, target);
        var result = new Remap(first, target);
        if (result.count != 0) {
            int inner = Math.toIntExact(product(dims, joined + 1, dims.length));
            int row = Math.toIntExact(inner * dims[joined]);
            int outer = result.count / row;
            int offset = 0;
            for (var input : inputs) {
                int width = newAxis ? inner : Math.toIntExact(inner * extent(shape(input), joined));
                if (width != 0) for (int x = 0; x < outer; x++) {
                    result.copy(input, x * width, x * row + offset, width);
                }
                offset += width;
            }
        }
        return result.finish();
    }

    static SequenceValue split(Value input, HostValue split, int axis, boolean keepdims, ValueType element) {
        var dims = shape(input).toLongArray();
        int along = axis(axis, dims.length, "SplitToSequence");
        long extent = dims[along];
        long uniform = 1;
        Integers sizes = null;
        if (split != null) {
            var specified = integers(split, false, "SplitToSequence split sizes");
            switch (specified.shape.rank()) {
                case 0 -> uniform = specified.at(0);
                case 1 -> sizes = specified;
                default -> throw new IllegalArgumentException("SplitToSequence split sizes must be scalar or rank one");
            }
        }
        int count;
        if (sizes == null) {
            require(uniform > 0, "SplitToSequence scalar split must be positive");
            count = Math.toIntExact(extent / uniform + (extent % uniform == 0 ? 0 : 1));
        } else {
            count = Math.toIntExact(sizes.shape.elementCount());
            long remaining = extent;
            for (int i = 0; i < count; i++) {
                long size = sizes.at(i);
                require(size >= 0 && size <= remaining, "SplitToSequence split sizes must sum to the axis extent");
                remaining -= size;
            }
            require(remaining == 0, "SplitToSequence split sizes must sum to the axis extent");
        }
        if (count == 0) return SequenceValue.of(element, List.of());
        boolean squeeze = split == null && !keepdims;
        if (count == 1) return SequenceValue.of(element, List.of(squeeze ? squeeze(input, new long[]{along}) : input));
        var chunk = new long[dims.length - (squeeze ? 1 : 0)];
        System.arraycopy(dims, 0, chunk, 0, along);
        System.arraycopy(dims, along + 1, chunk, along + (squeeze ? 0 : 1), dims.length - along - 1);
        boolean empty = shape(input).elementCount() == 0;
        int inner = empty ? 0 : Math.toIntExact(product(dims, along + 1, dims.length));
        int row = Math.toIntExact(inner * extent);
        long offset = 0;
        var values = new ArrayList<Value>(count);
        for (int i = 0; i < count; i++) {
            long size = sizes == null ? Math.min(uniform, extent - offset) : sizes.at(i);
            if (!squeeze) chunk[along] = size;
            var result = new Remap(input, Shape.of(chunk));
            if (result.count != 0) {
                int width = Math.toIntExact(inner * size);
                int start = Math.toIntExact(inner * offset);
                int outer = result.count / width;
                for (int x = 0; x < outer; x++) result.copy(input, x * row + start, x * width, width);
            }
            values.add(result.finish());
            offset += size;
        }
        return SequenceValue.of(element, values);
    }

    private static HostValue shapeValue(Shape shape, long start, long end) {
        int first = boundary(start, shape.rank());
        int count = Math.max(0, boundary(end, shape.rank()) - first);
        var result = new IndexOutput(Shape.of(count));
        for (int i = 0; i < count; i++) result.set(i, extent(shape, first + i));
        return result.finish();
    }

    private static HostValue nonzero(Value input) {
        var shape = shape(input);
        int rank = shape.rank();
        int elements = Math.toIntExact(shape.elementCount());
        var nonzero = switch (input) {
            case StringTensorValue text -> (java.util.function.IntPredicate) i -> !text.strings().get(i).isEmpty();
            case ComplexTensorValue complex -> {
                var data = complex.interleaved().data();
                yield switch (complex.type().precision()) {
                    case COMPLEX64 -> (java.util.function.IntPredicate) i ->
                            (data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i) & 0x7fff_ffff_7fff_ffffL) != 0;
                    case COMPLEX128 -> (java.util.function.IntPredicate) i ->
                            ((data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, 2L * i)
                                    | data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, 2L * i + 1)) & Long.MAX_VALUE) != 0;
                };
            }
            default -> throw new IllegalArgumentException("NonZero requires a complex or string tensor");
        };
        int count = 0;
        for (int i = 0; i < elements; i++) if (nonzero.test(i)) count++;
        var result = new IndexOutput(Shape.of(rank, count));
        if (rank != 0 && count != 0) {
            var divisor = strides(shape.toLongArray());
            int column = 0;
            for (int i = 0; i < elements; i++) if (nonzero.test(i)) {
                int remaining = i;
                for (int axis = 0; axis < rank; axis++) {
                    int coordinate = (int) (remaining / divisor[axis]);
                    result.set(axis * count + column, coordinate);
                    remaining -= (int) (coordinate * divisor[axis]);
                }
                column++;
            }
        }
        return result.finish();
    }

    private static Value gather(Value input, Integers indices, long axis) {
        var in = shape(input).toLongArray();
        int along = axis(axis, in.length, "Gather");
        int indexRank = indices.shape.rank();
        var out = new long[in.length + indexRank - 1];
        System.arraycopy(in, 0, out, 0, along);
        for (int i = 0; i < indexRank; i++) out[along + i] = extent(indices.shape, i);
        System.arraycopy(in, along + 1, out, along + indexRank, in.length - along - 1);
        var result = new Remap(input, Shape.of(out));
        int count = Math.toIntExact(indices.shape.elementCount());
        long extent = in[along];
        int inner = result.count == 0 ? 0 : Math.toIntExact(product(in, along + 1, in.length));
        int width = Math.toIntExact(inner * extent);
        int row = inner * count;
        int outer = result.count == 0 ? 0 : result.count / row;
        for (int i = 0; i < count; i++) {
            long coordinate = indices.at(i);
            if (coordinate < 0) coordinate += extent;
            require(coordinate >= 0 && coordinate < extent, "Gather index is outside the input axis");
            int source = Math.toIntExact(coordinate * inner);
            for (int x = 0; x < outer; x++) result.copy(input, x * width + source, x * row + i * inner, inner);
        }
        return result.finish();
    }

    private static Value flatten(Value input, long axis) {
        var dims = shape(input).toLongArray();
        long split = axis < 0 ? axis + dims.length : axis;
        require(split >= 0 && split <= dims.length, "Flatten axis is outside the input rank");
        return view(input, Shape.of(product(dims, 0, (int) split), product(dims, (int) split, dims.length)));
    }

    private static Value expand(Value input, long[] dims) {
        return broadcast(input, ShapeBroadcast.broadcast(shape(input), Shape.of(dims)));
    }

    private static Value broadcast(Value input, Shape target) {
        var source = shape(input);
        if (source.elementCount() == target.elementCount()) return view(input, target);
        var result = new Remap(input, target);
        if (result.count != 0) {
            var divisor = strides(target.toLongArray());
            var mapping = broadcastStrides(source, target.rank());
            for (int i = 0; i < result.count; i++) result.copy(input, offset(i, divisor, mapping), i, 1);
        }
        return result.finish();
    }

    private static Value centerCropPad(Value input, long[] sizes, List<Long> axes) {
        var from = shape(input).toLongArray();
        require(sizes.length == (axes.isEmpty() ? from.length : axes.size() - 1), "CenterCropPad shape length differs");
        var target = from.clone();
        var selected = new boolean[from.length];
        for (int i = 0; i < sizes.length; i++) {
            int axis = axes.isEmpty() ? i : axis(axes.get(i + 1), from.length, "CenterCropPad");
            require(!selected[axis] && sizes[i] >= 0, "Invalid CenterCropPad axes or target shape");
            selected[axis] = true;
            target[axis] = sizes[i];
        }
        if (Arrays.equals(from, target)) return input;
        var output = new Remap(input, Shape.of(target));
        if (output.count == 0) return output.finish();
        output.initializeZeros();
        if (shape(input).elementCount() == 0) return output.finish();
        var inputStride = strides(from);
        var outputStride = strides(target);
        var delta = new long[from.length];
        for (int i = 0; i < delta.length; i++) delta[i] = (from[i] - target[i]) / 2;
        for (int i = 0; i < output.count; i++) {
            long at = 0, offset = i;
            boolean valid = true;
            for (int axis = 0; axis < delta.length; axis++) {
                long coordinate = offset / outputStride[axis] + delta[axis];
                if (coordinate < 0 || coordinate >= from[axis]) {
                    valid = false;
                    break;
                }
                at += coordinate * inputStride[axis];
                offset %= outputStride[axis];
            }
            if (valid) output.copy(input, (int) at, i, 1);
        }
        return output.finish();
    }

    private static Value tensorScatter(Value cache, Value update, Integers indices, List<Long> parameters) {
        sameElement(cache, update, "TensorScatter");
        var target = shape(cache);
        var dims = target.toLongArray();
        var changes = shape(update).toLongArray();
        int along = axis(parameters.getFirst(), dims.length, "TensorScatter");
        require(along != 0 && dims.length == changes.length, "TensorScatter needs a nonbatch axis and matching tensor ranks");
        long max = dims[along];
        long count = changes[along];
        require(count <= max, "TensorScatter update length exceeds cache length");
        for (int i = 0; i < dims.length; i++)
            require(i == along || dims[i] == changes[i], "TensorScatter extent differs outside the sequence axis");
        require(indices == null || indices.shape.equals(Shape.of(dims[0])), "TensorScatter requires one index per batch");
        boolean circular = parameters.get(1) != 0;
        boolean empty = shape(update).elementCount() == 0;
        if (empty) {
            if (!circular && indices != null)
                for (int i = 0; i < dims[0]; i++) {
                    long start = indices.at(i);
                    require(start >= 0 && start <= max - count, "TensorScatter write outside the cache");
                }
            return cache;
        }
        var result = new Remap(cache, target);
        result.copy(cache, 0, 0, result.count);
        int inner = Math.toIntExact(product(dims, along + 1, dims.length));
        int prefixes = Math.toIntExact(product(dims, 1, along));
        int sourceRow = Math.toIntExact(count * inner);
        int targetRow = Math.toIntExact(max * inner);
        for (int batch = 0; batch < dims[0]; batch++) {
            long start = indices == null ? 0 : indices.at(batch);
            if (circular) start = Math.floorMod(start, max);
            else require(start >= 0 && start <= max - count, "TensorScatter write outside the cache");
            int first = Math.toIntExact(Math.min(max - start, count) * inner);
            for (int prefix = 0; prefix < prefixes; prefix++) {
                int row = batch * prefixes + prefix;
                int source = row * sourceRow;
                int targetStart = row * targetRow;
                result.copy(update, source, targetStart + (int) (start * inner), first);
                if (first != sourceRow) result.copy(update, source + first, targetStart, sourceRow - first);
            }
        }
        return result.finish();
    }

    private static Value squeeze(Value input, long[] axes) {
        var source = shape(input);
        boolean[] selected = axes == null ? null : axes(axes, source.rank(), "Squeeze");
        var dims = new long[source.rank()];
        int count = 0;
        for (int i = 0; i < dims.length; i++) {
            long size = extent(source, i);
            if (selected == null ? size == 1 : selected[i]) require(size == 1, "Squeeze axis must have extent one");
            else dims[count++] = size;
        }
        return view(input, Shape.of(Arrays.copyOf(dims, count)));
    }

    private static Value unsqueeze(Value input, long[] axes) {
        require(axes != null, "Unsqueeze requires axes");
        var source = shape(input);
        int rank = Math.addExact(source.rank(), axes.length);
        var selected = axes(axes, rank, "Unsqueeze");
        var dims = new long[rank];
        int j = 0;
        for (int i = 0; i < rank; i++) dims[i] = selected[i] ? 1 : extent(source, j++);
        return view(input, Shape.of(dims));
    }

    private static boolean[] axes(long[] axes, int rank, String operation) {
        var selected = new boolean[rank];
        for (long position : axes) {
            int index = axis(position, rank, operation);
            require(!selected[index], operation + " axes must be unique");
            selected[index] = true;
        }
        return selected;
    }

    static int axis(long axis, int rank, String operation) {
        long normalized = axis < 0 ? axis + rank : axis;
        require(normalized >= 0 && normalized < rank, operation + " axis is outside rank " + rank);
        return (int) normalized;
    }

    private static int boundary(long coordinate, int rank) {
        return Math.clamp(coordinate < 0 ? coordinate + rank : coordinate, 0, rank);
    }

    private static long extent(Shape shape, int axis) {
        return ((StaticDimension) shape.dimension(axis)).size();
    }

    private static long product(long[] dims, int begin, int end) {
        for (int i = begin; i < end; i++) if (dims[i] == 0) return 0;
        long result = 1;
        for (int i = begin; i < end; i++) result = Math.multiplyExact(result, dims[i]);
        return result;
    }

    static long[] strides(long[] dims) {
        var result = new long[dims.length];
        long stride = 1;
        for (int i = dims.length - 1; i >= 0; i--) {
            result[i] = stride;
            stride = Math.multiplyExact(stride, dims[i]);
        }
        return result;
    }

    private static long[] broadcastStrides(Shape shape, int rank) {
        var result = new long[rank];
        long stride = 1;
        int skip = rank - shape.rank();
        for (int i = rank - 1; i >= skip; i--) {
            long extent = extent(shape, i - skip);
            if (extent != 1) {
                result[i] = stride;
                stride = Math.multiplyExact(stride, extent);
            }
        }
        return result;
    }

    private static int offset(int index, long[] divisor, long[] mapping) {
        if (mapping == null) return index;
        long source = 0;
        long remainder = index;
        for (int i = 0; i < mapping.length && remainder != 0; i++) {
            long coordinate = remainder / divisor[i];
            remainder -= coordinate * divisor[i];
            source += coordinate * mapping[i];
        }
        return Math.toIntExact(source);
    }

    static Shape shape(Value value) {
        return switch (value) {
            case ComplexTensorValue complex -> complex.shape();
            case StringTensorValue text -> text.shape();
            case SparseTensorValue sparse -> sparse.shape();
            case HostValue dense -> dense.descriptor().shape();
            default -> throw new IllegalArgumentException("Expected a native structured tensor, got " + value.type());
        };
    }

    private static void sameElement(Value first, Value other, String operation) {
        require(first instanceof StringTensorValue && other instanceof StringTensorValue
                        || first instanceof ComplexTensorValue a && other instanceof ComplexTensorValue b
                                && a.type().precision() == b.type().precision(),
                operation + " requires matching string or complex element types");
    }

    static Value view(Value input, Shape target) {
        return switch (input) {
            case ComplexTensorValue complex -> complex.reshape(target);
            case StringTensorValue text -> text.reshape(target);
            case HostValue dense -> dense.reshape(target);
            default -> throw new IllegalArgumentException("Expected a complex or string tensor");
        };
    }

    private static long[] vector(Value input, String operation) {
        return vector(input, false, operation);
    }

    private static long[] vector(Value input, boolean int32, String operation) {
        var source = integers(input, !int32, operation);
        require(source.shape.rank() == 1, operation + " must be rank one");
        require(source.shape.elementCount() <= MAX_LAYOUT_RANK, operation + " exceeds the maximum layout rank");
        if (source.int32) {
            var values = new long[(int) source.shape.elementCount()];
            for (int i = 0; i < values.length; i++) values[i] = source.at(i);
            return values;
        }
        return source.data.toArray(ValueLayout.JAVA_LONG_UNALIGNED);
    }

    static Integers integers(Value value, boolean longOnly, String operation) {
        var input = StructuredTensors.tensor(value, operation);
        var descriptor = input.descriptor();
        var kind = descriptor.dataType();
        require(!descriptor.hasLogicalFormat() && (kind == DataType.INT64 || !longOnly && kind == DataType.INT32),
                operation + (longOnly ? " requires INT64" : " requires INT32 or INT64"));
        return new Integers(descriptor.shape(), input.data(), kind == DataType.INT32);
    }

    record Integers(Shape shape, MemorySegment data, boolean int32) {
        long at(int i) {
            return int32 ? data.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, i)
                    : data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i);
        }
    }

    static final class Remap {
        private final Shape shape;
        private final int count;
        private final ValueType.ComplexPrecision precision;
        private final TensorDescriptor storage;
        private final int width;
        private final byte[] bytes;
        private final String[] strings;

        Remap(Value input, Shape shape) {
            this(input.type(), shape);
        }

        Remap(ValueType input, Shape shape) {
            this.shape = shape;
            long elements = shape.elementCount();
            if (input instanceof ValueType.Complex complex) {
                precision = complex.precision();
                storage = ComplexTensorValue.storage(precision, elements);
                width = storage.dataType().bitWidth() / Byte.SIZE * 2;
                bytes = new byte[HostValue.byteLength(storage)];
                strings = null;
            } else if (input instanceof ValueType.Tensor tensor) {
                precision = null;
                storage = tensor.descriptor().withShape(shape);
                width = storage.dataType().bitWidth() / Byte.SIZE;
                bytes = new byte[HostValue.byteLength(storage)];
                strings = null;
            } else if (input instanceof ValueType.Text) {
                require(elements <= Integer.MAX_VALUE - 8, "String tensor exceeds the host array limit");
                precision = null;
                storage = null;
                width = 0;
                bytes = null;
                strings = new String[(int) elements];
            } else throw new IllegalArgumentException("Expected a dense tensor");
            count = Math.toIntExact(elements);
        }

        int count() { return count; }

        MemorySegment complexData() { return MemorySegment.ofArray(bytes); }

        String[] textData() { return strings; }

        void initializeZeros() {
            if (strings != null) Arrays.fill(strings, "");
        }

        void fill(Value input, int element) {
            if (strings == null) {
                if (count != 0) {
                    copy(input, element, 0, 1);
                    for (int filled = width; filled < bytes.length;) {
                        int next = Math.min(filled, bytes.length - filled);
                        System.arraycopy(bytes, 0, bytes, filled, next);
                        filled += next;
                    }
                }
            } else Arrays.fill(strings, ((StringTensorValue) input).strings().get(element));
        }

        void copy(Value input, int first, int last, int length) {
            if (bytes != null) {
                var data = precision == null ? (HostValue) input : ((ComplexTensorValue) input).interleaved();
                data.copyBytes(first * width, bytes, last * width, length * width);
            } else {
                var values = ((StringTensorValue) input).strings();
                for (int i = 0; i < length; i++) strings[last + i] = values.get(first + i);
            }
        }

        Value finish() {
            if (bytes == null) return StringTensorValue.adoptCanonical(shape, strings);
            var buffer = HostValue.adoptCanonical(storage, bytes);
            return precision == null ? buffer : ComplexTensorValue.of(precision, shape, buffer);
        }
    }

    private static final class IndexOutput {
        private final TensorDescriptor descriptor;
        private final byte[] bytes;
        private final MemorySegment data;

        IndexOutput(Shape shape) {
            descriptor = new TensorDescriptor(DataType.INT64, shape);
            bytes = new byte[HostValue.byteLength(descriptor)];
            data = MemorySegment.ofArray(bytes);
        }

        void set(int index, long value) { data.setAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, index, value); }
        HostValue finish() { return HostValue.adoptCanonical(descriptor, bytes); }
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
