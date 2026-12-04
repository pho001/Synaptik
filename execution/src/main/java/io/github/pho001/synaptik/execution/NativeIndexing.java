package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.lang.foreign.ValueLayout;
import java.util.Arrays;
import java.util.List;

import static io.github.pho001.synaptik.execution.StructuredNumericalValues.axis;
import static io.github.pho001.synaptik.execution.StructuredNumericalValues.integers;
import static io.github.pho001.synaptik.execution.StructuredNumericalValues.shape;
import static io.github.pho001.synaptik.execution.StructuredNumericalValues.strides;
import static io.github.pho001.synaptik.execution.StructuredNumericalValues.view;

/** Row-major indexing over host-owned string and bit-exact complex storage. */
final class NativeIndexing {
    private NativeIndexing() {}

    static List<? extends Value> execute(ValueOperation step, List<Value> inputs) {
        var data = inputs.getFirst();
        var dims = shape(data).toLongArray();
        var p = step.integers();
        return List.of(switch (step.kind()) {
            case VALUE_SLICE -> slice(data, dims, inputs, p);
            case VALUE_GATHER_ELEMENTS -> gatherElements(data, dims, inputs.get(1), p.getFirst());
            case VALUE_GATHER_ND -> gatherND(data, dims, inputs.get(1), p.getFirst());
            case VALUE_TILE -> tile(data, dims, inputs.get(1));
            case VALUE_COMPRESS -> compress(data, dims, inputs.get(1), p);
            case VALUE_REVERSE_SEQUENCE -> reverseSequence(data, dims, inputs.get(1), p.getFirst().intValue(), p.get(1).intValue());
            case VALUE_DEPTH_TO_SPACE -> spatial(data, dims, p.getFirst(), p.get(1) == 1, true);
            case VALUE_SPACE_TO_DEPTH -> spatial(data, dims, p.getFirst(), p.get(1) == 1, false);
            default -> throw new IllegalArgumentException("Not a native indexing operator: " + step.kind());
        });
    }

    private static Value slice(Value data, long[] dims, List<Value> inputs, List<Long> p) {
        long[] starts, ends, axes = null, steps = null;
        if (inputs.size() == 1) {
            int n = Math.toIntExact(p.getFirst());
            starts = parameterVector(p, 1, n);
            ends = parameterVector(p, 1 + n, n);
            if (p.size() > 1 + 2 * n) axes = parameterVector(p, 1 + 2 * n, n);
        } else {
            long mask = p.getFirst();
            var startInput = integerVector(inputs.get(1), false, "Slice starts");
            starts = vector(startInput, dims.length, "Slice starts");
            ends = sliceVector(inputs.get(2), startInput.int32(), starts.length, "Slice ends");
            if ((mask & 1) != 0) axes = sliceVector(inputs.get(3), startInput.int32(), starts.length, "Slice axes");
            if ((mask & 2) != 0) steps = sliceVector(inputs.getLast(), startInput.int32(), starts.length, "Slice steps");
        }
        var out = dims.clone();
        var offsets = new long[dims.length];
        var increments = new long[dims.length];
        Arrays.fill(increments, 1);
        var seen = new boolean[dims.length];
        boolean identity = true;
        for (int i = 0; i < starts.length; i++) {
            int a = axis(axes == null ? i : axes[i], dims.length, "Slice");
            require(!seen[a], "Slice axes must be unique");
            seen[a] = true;
            long step = steps == null ? 1 : steps[i];
            require(step != 0, "Slice step cannot be zero");
            increments[a] = step;
            long extent = dims[a];
            if (extent == 0) continue;
            long start = starts[i] < 0 ? starts[i] + extent : starts[i];
            long end = ends[i] < 0 ? ends[i] + extent : ends[i];
            if (step > 0) {
                start = Math.clamp(start, 0, extent);
                end = Math.clamp(end, 0, extent);
                out[a] = end <= start ? 0 : 1 + (end - start - 1) / step;
            } else {
                start = Math.clamp(start, 0, extent - 1);
                end = Math.clamp(end, -1, extent - 1);
                out[a] = start <= end ? 0 : 1 + (end - start + 1) / step;
            }
            offsets[a] = start;
            identity &= out[a] == extent && start == 0 && (step == 1 || extent == 1);
        }
        if (identity) return data;
        var remap = new StructuredNumericalValues.Remap(data, Shape.of(out));
        if (remap.count() == 0) return remap.finish();
        var source = strides(dims);
        var target = strides(out);
        long base = 0;
        for (int a = 0; a < dims.length; a++) base += offsets[a] * source[a];
        int outerRank = dims.length;
        // Full trailing dimensions and one contiguous partial dimension can use one bulk copy.
        while (outerRank > 0) {
            int a = outerRank - 1;
            if (out[a] > 1 && increments[a] != 1) break;
            outerRank--;
            if (out[a] != dims[a] || offsets[a] != 0) break;
        }
        int width = outerRank == 0 ? remap.count() : Math.toIntExact(target[outerRank - 1]);
        for (int i = 0; i < remap.count(); i += width) {
            long index = base;
            for (int a = 0; a < outerRank; a++) {
                index += coordinate(i, target[a], out[a]) * increments[a] * source[a];
            }
            remap.copy(data, Math.toIntExact(index), i, width);
        }
        return remap.finish();
    }

    private static long[] sliceVector(Value value, boolean int32, int length, String name) {
        var source = integerVector(value, false, name);
        require(source.int32() == int32, "Slice indices must share an element type");
        require(source.shape().elementCount() == length, "Slice index vector lengths differ");
        return vector(source, length, name);
    }

    private static long[] parameterVector(List<Long> p, int start, int length) {
        var result = new long[length];
        for (int i = 0; i < length; i++) result[i] = p.get(start + i);
        return result;
    }

    private static Value gatherElements(Value data, long[] dims, Value input, long position) {
        var indices = integers(input, false, "GatherElements indices");
        int a = axis(position, dims.length, "GatherElements");
        var out = indices.shape().toLongArray();
        require(out.length == dims.length, "GatherElements indices and data ranks differ");
        for (int i = 0; i < dims.length; i++) {
            require(i == a || out[i] <= dims[i], "GatherElements indices exceed the data extent off the gather axis");
        }
        var remap = new StructuredNumericalValues.Remap(data, indices.shape());
        if (remap.count() == 0) return remap.finish();
        require(dims[a] != 0, "GatherElements index is outside the data extent");
        var source = strides(dims);
        var target = strides(out);
        for (int i = 0; i < remap.count(); i++) {
            long index = subscript(indices.at(i), dims[a], "GatherElements") * source[a];
            for (int j = 0; j < dims.length; j++) {
                if (j != a) index += coordinate(i, target[j], out[j]) * source[j];
            }
            remap.copy(data, Math.toIntExact(index), i, 1);
        }
        return remap.finish();
    }

    private static Value gatherND(Value data, long[] dims, Value input, long batchDims) {
        var indices = integers(input, true, "GatherND indices");
        var ix = indices.shape().toLongArray();
        require(batchDims >= 0 && batchDims < Math.min(dims.length, ix.length), "GatherND batch_dims exceeds the input ranks");
        int batch = (int) batchDims;
        int prefix = ix.length - 1;
        require(ix[prefix] >= 1 && ix[prefix] <= dims.length - batch, "Invalid GatherND index tuple length");
        int tupleLength = (int) ix[prefix];
        int tail = batch + tupleLength;
        for (int i = 0; i < batch; i++) require(ix[i] == dims[i], "GatherND batch extents differ");
        var out = Arrays.copyOf(ix, prefix + dims.length - tail);
        System.arraycopy(dims, tail, out, prefix, dims.length - tail);
        var remap = new StructuredNumericalValues.Remap(data, Shape.of(out));
        int tuples = Math.toIntExact(indices.shape().elementCount() / tupleLength);
        if (tuples == 0) return remap.finish();
        if (remap.count() == 0) {
            // Even a tuple selecting an empty slice must contain valid coordinates.
            for (int i = 0; i < tuples; i++) {
                for (int j = 0; j < tupleLength; j++) subscript(indices.at(i * tupleLength + j), dims[batch + j], "GatherND");
            }
            return remap.finish();
        }
        var source = strides(dims);
        long tuplesPerBatch = product(ix, batch, prefix);
        long batchStride = product(dims, batch, dims.length);
        int width = remap.count() / tuples;
        for (int i = 0; i < tuples; i++) {
            long index = i / tuplesPerBatch * batchStride;
            for (int j = 0; j < tupleLength; j++) {
                index += subscript(indices.at(i * tupleLength + j), dims[batch + j], "GatherND") * source[batch + j];
            }
            remap.copy(data, Math.toIntExact(index), i * width, width);
        }
        return remap.finish();
    }

    private static Value tile(Value data, long[] dims, Value input) {
        var repeats = integerVector(input, true, "Tile repeats");
        require(repeats.shape().elementCount() == dims.length, "Tile requires one repeat per dimension");
        var out = new long[dims.length];
        for (int i = 0; i < dims.length; i++) {
            long repeat = repeats.at(i);
            require(repeat >= 0, "Tile repeats must be nonnegative");
            out[i] = Math.multiplyExact(dims[i], repeat);
        }
        if (Arrays.equals(dims, out)) return data;
        var remap = new StructuredNumericalValues.Remap(data, Shape.of(out));
        if (remap.count() == 0) return remap.finish();
        var source = strides(dims);
        var target = strides(out);
        int inner = Math.toIntExact(dims[dims.length - 1]);
        for (int i = 0; i < remap.count(); i += inner) {
            long index = 0;
            for (int j = 0; j < dims.length - 1; j++) {
                index += (coordinate(i, target[j], out[j]) % dims[j]) * source[j];
            }
            remap.copy(data, Math.toIntExact(index), i, inner);
        }
        return remap.finish();
    }

    private static Value compress(Value data, long[] dims, Value input, List<Long> p) {
        require(dims.length >= 1, "Compress data must have rank at least one");
        var mask = StructuredTensors.tensor(input, "Compress condition");
        var descriptor = mask.descriptor();
        require(descriptor.dataType() == DataType.BOOL && !descriptor.hasLogicalFormat() && descriptor.shape().rank() == 1,
                "Compress condition must be a rank-one BOOL tensor");
        boolean flat = p.isEmpty();
        int a = flat ? 0 : axis(p.getFirst(), dims.length, "Compress");
        long extent = flat ? shape(data).elementCount() : dims[a];
        int limit = Math.toIntExact(Math.min(extent, descriptor.shape().elementCount()));
        var condition = mask.data();
        int selected = 0;
        for (int i = 0; i < limit; i++) if (condition.get(ValueLayout.JAVA_BYTE, i) != 0) selected++;
        if (selected == extent) return flat ? view(data, Shape.of(extent)) : data;
        var out = flat ? new long[] {selected} : dims.clone();
        out[a] = selected;
        var remap = new StructuredNumericalValues.Remap(data, Shape.of(out));
        if (remap.count() == 0) return remap.finish();
        int inner = flat ? 1 : Math.toIntExact(product(dims, a + 1, dims.length));
        int outer = remap.count() / inner / selected;
        for (int i = 0, written = 0; i < limit; i++) {
            if (condition.get(ValueLayout.JAVA_BYTE, i) == 0) continue;
            for (int j = 0; j < outer; j++) {
                remap.copy(data, Math.toIntExact((j * extent + i) * inner), (j * selected + written) * inner, inner);
            }
            written++;
        }
        return remap.finish();
    }

    private static Value reverseSequence(Value data, long[] dims, Value input, int batch, int time) {
        require(dims.length >= 2, "ReverseSequence data must have rank at least two");
        var lengths = integerVector(input, true, "ReverseSequence sequence_lens");
        require(lengths.shape().elementCount() == dims[batch], "ReverseSequence batch extent differs from sequence_lens length");
        boolean identity = true;
        for (int i = 0; i < dims[batch]; i++) {
            long size = lengths.at(i);
            require(size >= 0 && size <= dims[time], "ReverseSequence length is outside the time extent");
            identity &= size <= 1;
        }
        if (identity || shape(data).elementCount() == 0) return data;
        var remap = new StructuredNumericalValues.Remap(data, shape(data));
        var stride = strides(dims);
        int width = Math.toIntExact(stride[1]);
        for (int i = 0; i < remap.count(); i += width) {
            long length = lengths.at((int) coordinate(i, stride[batch], dims[batch]));
            long t = coordinate(i, stride[time], dims[time]);
            long index = t < length ? i + (length - 1 - 2 * t) * stride[time] : i;
            remap.copy(data, Math.toIntExact(index), i, width);
        }
        return remap.finish();
    }

    private static Value spatial(Value data, long[] dims, long block, boolean crd, boolean depthToSpace) {
        require(dims.length == 4 && block > 0, "Spatial rearrangement requires rank four and positive blocksize");
        long area = Math.multiplyExact(block, block);
        long n = dims[0], c = dims[1], h = dims[2], w = dims[3];
        long[] out;
        if (depthToSpace) {
            require(c % area == 0, "DepthToSpace channels must be divisible by blocksize squared");
            out = new long[] {n, c / area, Math.multiplyExact(h, block), Math.multiplyExact(w, block)};
        } else {
            require(h % block == 0 && w % block == 0, "SpaceToDepth height and width must be divisible by blocksize");
            out = new long[] {n, Math.multiplyExact(c, area), h / block, w / block};
        }
        if (block == 1) return data;
        var remap = new StructuredNumericalValues.Remap(data, Shape.of(out));
        for (int i = 0; i < remap.count(); i++) {
            long rowIndex = i / out[3];
            long channelIndex = rowIndex / out[2];
            long col = i - rowIndex * out[3], row = rowIndex - channelIndex * out[2];
            long channel = channelIndex % out[1], sample = channelIndex / out[1];
            if (depthToSpace) {
                long offset = (row % block) * block + col % block;
                channel = crd ? channel * area + offset : offset * out[1] + channel;
                row /= block;
                col /= block;
            } else {
                long offset = crd ? channel % area : channel / c;
                channel = crd ? channel / area : channel % c;
                row = row * block + offset / block;
                col = col * block + offset % block;
            }
            remap.copy(data, Math.toIntExact(((sample * c + channel) * h + row) * w + col), i, 1);
        }
        return remap.finish();
    }

    private static StructuredNumericalValues.Integers integerVector(Value value, boolean longOnly, String name) {
        var result = integers(value, longOnly, name);
        require(result.shape().rank() == 1, name + " must be rank one");
        return result;
    }

    private static long[] vector(StructuredNumericalValues.Integers source, int maximum, String name) {
        long length = source.shape().elementCount();
        require(length <= maximum, name + " has more elements than the input rank");
        var values = new long[(int) length];
        for (int i = 0; i < values.length; i++) values[i] = source.at(i);
        return values;
    }

    private static long coordinate(long flat, long stride, long extent) { return flat / stride % extent; }

    private static long subscript(long value, long extent, String operation) {
        long index = value < 0 ? value + extent : value;
        require(index >= 0 && index < extent, operation + " index is outside the data extent");
        return index;
    }

    private static long product(long[] dims, int start, int end) {
        long result = 1;
        for (int i = start; i < end; i++) result = Math.multiplyExact(result, dims[i]);
        return result;
    }

    private static void require(boolean predicate, String message) {
        if (!predicate) throw new IllegalArgumentException(message);
    }
}
