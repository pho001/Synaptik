package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.dtype.EncodedDataType;
import io.github.pho001.synaptik.tensor.dtype.Float16Bits;
import io.github.pho001.synaptik.tensor.shape.Shape;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.BitSet;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;

import static io.github.pho001.synaptik.execution.StructuredNumericalValues.Remap;
import static io.github.pho001.synaptik.execution.StructuredNumericalValues.shape;
import static io.github.pho001.synaptik.execution.StructuredNumericalValues.strides;
import static io.github.pho001.synaptik.execution.StructuredNumericalValues.view;

/** Native shape-changing and indexed operators over string and complex tensors. */
final class NativeUpdates {
    private static final int SPLIT_EQUAL = 0, SPLIT_INPUT = 1, SPLIT_COUNT = 2, SPLIT_ATTRIBUTE = 3;
    private static final int PAD_VALUE = 1, PAD_AXES = 2;
    private static final StringTensorValue EMPTY_TEXT = StringTensorValue.of(Shape.scalar(), List.of(""));

    private NativeUpdates() {}

    static List<? extends Value> execute(ValueOperation step, List<Value> inputs) {
        var integers = step.integers();
        var first = inputs.getFirst();
        return switch (step.kind()) {
            case VALUE_SPLIT -> split(first, inputs, integers, step.outputs().size());
            case VALUE_PAD -> List.of(pad(first, inputs, integers.getFirst(), step.text().getFirst()));
            case VALUE_SCATTER_ELEMENTS -> List.of(scatterElements(first, inputs.get(1), inputs.get(2), integers.getFirst(), step.text().getFirst()));
            case VALUE_SCATTER_ND -> List.of(scatterNd(first, inputs.get(1), inputs.get(2), step.text().getFirst()));
            case VALUE_TRILU -> List.of(trilu(first, inputs.size() == 1 ? 0 : diagonal(inputs.get(1)), integers.getFirst() != 0));
            case VALUE_ONE_HOT -> List.of(oneHot(first, inputs.get(1), inputs.get(2), integers.getFirst()));
            default -> throw new IllegalArgumentException("Not a native tensor update: " + step.kind());
        };
    }

    private static List<Value> split(Value data, List<Value> inputs, List<Long> parameters, int outputs) {
        var shape = shape(data);
        var dims = shape.toLongArray();
        int along = axis(parameters.getFirst(), dims.length, "Split");
        long extent = dims[along];
        int form = Math.toIntExact(parameters.get(1));
        var lengths = new long[outputs];
        switch (form) {
            case SPLIT_EQUAL, SPLIT_COUNT -> {
                require(form != SPLIT_EQUAL || extent % outputs == 0, "Split axis is not evenly divisible by output count");
                long length = Math.ceilDiv(extent, outputs);
                long last = extent - Math.multiplyExact(length, outputs - 1L);
                require(last >= 0, "Split num_outputs cannot form the requested chunks");
                Arrays.fill(lengths, 0, outputs - 1, length);
                lengths[outputs - 1] = last;
            }
            case SPLIT_INPUT, SPLIT_ATTRIBUTE -> {
                var supplied = form == SPLIT_INPUT ? vector(inputs.get(1), false, "Split lengths") : null;
                require(supplied == null || supplied.shape().elementCount() == outputs, "Split lengths must match output count");
                long remaining = extent;
                for (int i = 0; i < outputs; i++) {
                    long length = supplied == null ? parameters.get(i + 2) : supplied.at(i);
                    require(length >= 0 && length <= remaining, "Split lengths must be nonnegative and sum to the axis extent");
                    lengths[i] = length;
                    remaining -= length;
                }
                require(remaining == 0, "Split lengths must sum to the axis extent");
            }
            default -> throw new IllegalArgumentException("Unknown Split form: " + form);
        }
        if (outputs == 1) return List.of(data);
        var result = new ArrayList<Value>(outputs);
        long count = shape.elementCount();
        int inner = count == 0 ? 0 : Math.toIntExact(product(dims, along + 1, dims.length));
        int rowSize = count == 0 ? 0 : Math.toIntExact(extent * inner);
        int start = 0;
        for (long length : lengths) {
            if (length == extent) {
                result.add(data);
            } else {
                dims[along] = length;
                var target = Shape.of(dims);
                if (count == 0) {
                    result.add(view(data, target));
                } else {
                    var mapped = new Remap(data, target);
                    int width = Math.toIntExact(length * inner);
                    if (width != 0) {
                        for (int i = 0, j = start; i < mapped.count(); i += width, j += rowSize) mapped.copy(data, j, i, width);
                    }
                    result.add(mapped.finish());
                }
            }
            if (count != 0) start += Math.toIntExact(length * inner);
        }
        return result;
    }

    private static Value pad(Value data, List<Value> inputs, long mask, String mode) {
        var pads = vector(inputs.get(1), false, "Pad pads");
        Value constant = (mask & PAD_VALUE) == 0 ? null : inputs.get(2);
        if (constant != null) {
            sameElement(data, constant, "Pad constant_value");
            require(shape(constant).rank() == 0, "Pad constant_value must be scalar");
        }
        var axes = (mask & PAD_AXES) == 0 ? null : vector(inputs.getLast(), true, "Pad axes");
        var original = shape(data);
        var dims = original.toLongArray();
        int rank = dims.length;
        long axesCount = axes == null ? rank : axes.shape().elementCount();
        require(axesCount <= rank && pads.shape().elementCount() == 2 * axesCount,
                "Pad pads must have twice as many elements as the selected axes");
        if (axesCount == 0) return data;
        var before = new long[rank];
        var cropped = dims.clone();
        var start = new long[rank];
        var out = dims.clone();
        var used = axes == null ? null : new boolean[rank];
        boolean changed = false;
        for (int i = 0; i < axesCount; i++) {
            int along = axes == null ? i : axis(axes.at(i), rank, "Pad");
            if (used != null) {
                require(!used[along], "Pad axes must be unique");
                used[along] = true;
            }
            long left = pads.at(i), right = pads.at(i + (int) axesCount);
            if (left == 0 && right == 0) continue;
            changed = true;
            require(left >= -dims[along], "Pad crops more elements than the input extent");
            start[along] = left < 0 ? -left : 0;
            long available = dims[along] - start[along];
            require(right >= -available, "Pad crops more elements than the input extent");
            cropped[along] = available + Math.min(right, 0);
            before[along] = Math.max(left, 0);
            out[along] = Math.addExact(Math.addExact(cropped[along], before[along]), Math.max(right, 0));
        }
        if (!changed) return data;
        var target = Shape.of(out);
        if (target.elementCount() == 0 && original.elementCount() == 0) return view(data, target);
        var result = new Remap(data, target);
        if (result.count() == 0) return result.finish();
        boolean constantMode = mode.equals("constant");
        Value fill = constant != null ? constant : data instanceof StringTensorValue ? EMPTY_TEXT : null;
        for (long length : cropped) {
            if (length == 0) {
                require(constantMode, "Pad " + mode + " mode requires nonempty retained axes");
                if (fill != null) result.fill(fill, 0);
                return result.finish();
            }
        }
        var source = strides(dims);
        var divisor = strides(out);
        int width = Math.toIntExact(out[rank - 1]);
        int left = Math.toIntExact(before[rank - 1]);
        int center = Math.toIntExact(cropped[rank - 1]);
        long shift = start[rank - 1];
        for (int row = 0; row < result.count(); row += width) {
            long remaining = row, offset = 0;
            boolean interior = true;
            for (int i = 0; i < rank - 1; i++) {
                long coordinate = remaining / divisor[i];
                remaining -= coordinate * divisor[i];
                long index = coordinate - before[i];
                if (index < 0 || index >= cropped[i]) {
                    if (constantMode) {
                        interior = false;
                        break;
                    }
                    index = padIndex(index, cropped[i], mode);
                }
                offset += (index + start[i]) * source[i];
            }
            if (!interior) {
                if (fill != null) for (int i = 0; i < width; i++) result.copy(fill, 0, row + i, 1);
                continue;
            }
            if (constantMode) {
                if (fill != null) {
                    for (int i = 0; i < left; i++) result.copy(fill, 0, row + i, 1);
                    for (int i = left + center; i < width; i++) result.copy(fill, 0, row + i, 1);
                }
            } else {
                for (int i = 0; i < left; i++) {
                    int src = Math.toIntExact(offset + shift + padIndex(i - left, center, mode));
                    result.copy(data, src, row + i, 1);
                }
                for (int i = left + center; i < width; i++) {
                    int src = Math.toIntExact(offset + shift + padIndex(i - left, center, mode));
                    result.copy(data, src, row + i, 1);
                }
            }
            result.copy(data, Math.toIntExact(offset + shift), row + left, center);
        }
        return result.finish();
    }

    private static long padIndex(long coordinate, long extent, String mode) {
        return switch (mode) {
            case "edge" -> Math.clamp(coordinate, 0, extent - 1);
            case "wrap" -> Math.floorMod(coordinate, extent);
            case "reflect" -> {
                if (extent == 1) yield 0;
                long period = 2 * (extent - 1);
                long index = Math.floorMod(coordinate, period);
                yield index < extent ? index : period - index;
            }
            default -> throw new IllegalArgumentException("Unsupported Pad mode: " + mode);
        };
    }

    private static Value scatterElements(Value data, Value positions, Value updates, long position, String reduction) {
        String operation = "ScatterElements";
        var inputShape = shape(data);
        var dims = inputShape.toLongArray();
        int along = axis(position, dims.length, operation);
        var indices = integral(positions, true, operation + " indices");
        var indexShape = indices.shape();
        var inc = indexShape.toLongArray();
        validateReduction(data, updates, reduction, operation);
        require(inc.length == dims.length && indexShape.equals(shape(updates)), "ScatterElements indices and updates must agree in shape and match the data rank");
        for (int i = 0; i < dims.length; i++) {
            require(i == along || inc[i] <= dims[i], "ScatterElements indices extent exceeds data on a non-scatter axis");
        }
        int count = Math.toIntExact(indexShape.elementCount());
        if (count == 0) return data;
        require(dims[along] != 0, "ScatterElements index is out of bounds for an empty axis");
        var source = strides(inc);
        var target = strides(dims);
        var output = new ScatterTarget(data, updates, inputShape, reduction, operation);
        for (int i = 0; i < count; i++) {
            long offset = index(indices.at(i), dims[along], operation) * target[along];
            long remaining = i;
            for (int j = 0; remaining != 0 && j < dims.length; j++) {
                long coordinate = remaining / source[j];
                remaining -= coordinate * source[j];
                if (j != along) offset += coordinate * target[j];
            }
            int destination = Math.toIntExact(offset);
            output.put(i, destination, 1, destination);
        }
        return output.finish();
    }

    private static Value scatterNd(Value data, Value positions, Value updates, String reduction) {
        String operation = "ScatterND";
        var inputShape = shape(data);
        var dims = inputShape.toLongArray();
        var indices = integral(positions, false, operation + " indices");
        var inc = indices.shape().toLongArray();
        var upd = shape(updates).toLongArray();
        validateReduction(data, updates, reduction, operation);
        require(dims.length >= 1 && inc.length >= 1, "ScatterND data and indices must have rank at least one");
        int leading = inc.length - 1;
        require(inc[leading] <= dims.length, "ScatterND index tuple exceeds data rank");
        int tuple = (int) inc[leading];
        require(upd.length == leading + dims.length - tuple, "ScatterND updates rank differs from the indexed data slices");
        for (int i = 0; i < leading; i++) require(upd[i] == inc[i], "ScatterND updates do not match indices prefix");
        for (int i = tuple; i < dims.length; i++) require(upd[leading + i - tuple] == dims[i], "ScatterND updates do not match data slice shape");
        if (tuple == 0 && inputShape.elementCount() == 0) {
            for (int i = 0; i < leading; i++) if (inc[i] == 0) return data;
            if (reduction.equals("none")) {
                for (int i = 0; i < leading; i++) require(inc[i] == 1, "ScatterND indices contain duplicate targets with reduction 'none'");
            }
            return data;
        }
        long tuples = product(inc, 0, leading);
        if (tuples == 0) return data;
        long width = product(dims, tuple, dims.length);
        if (tuple == 0 && reduction.equals("none")) require(tuples == 1, "ScatterND indices contain duplicate targets with reduction 'none'");
        if (width == 0) {
            if (tuple != 0) validateEmptySlices(indices, dims, tuple, Math.toIntExact(tuples), reduction);
            return data;
        }
        int length = Math.toIntExact(width);
        int count = Math.toIntExact(tuples);
        var output = new ScatterTarget(data, updates, inputShape, reduction, operation);
        for (int i = 0, lane = 0; i < count; i++) {
            long prefix = 0;
            for (int j = 0; j < tuple; j++) prefix = prefix * dims[j] + index(indices.at(lane++), dims[j], operation);
            output.put(i * length, Math.toIntExact(prefix * length), length, Math.toIntExact(prefix));
        }
        return output.finish();
    }

    private static void validateEmptySlices(Integral indices, long[] dims, int tuple, int count, String reduction) {
        var seen = reduction.equals("none") && count > 1 ? new HashSet<EmptySlice>() : null;
        for (int i = 0, lane = 0; i < count; i++) {
            var values = seen == null ? null : new long[tuple];
            for (int j = 0; j < tuple; j++) {
                long normalized = index(indices.at(lane++), dims[j], "ScatterND");
                if (values != null) values[j] = normalized;
            }
            require(seen == null || seen.add(new EmptySlice(values)), "ScatterND indices contain duplicate targets with reduction 'none'");
        }
    }

    private record EmptySlice(long[] indices) {
        @Override public boolean equals(Object other) { return other instanceof EmptySlice slice && Arrays.equals(indices, slice.indices); }
        @Override public int hashCode() { return Arrays.hashCode(indices); }
    }

    private static void validateReduction(Value data, Value updates, String reduction, String operation) {
        sameElement(data, updates, operation + " updates");
        boolean valid = switch (reduction) {
            case "none", "add", "min", "max" -> true;
            case "mul" -> data instanceof ComplexTensorValue;
            default -> false;
        };
        require(valid, operation + " reduction '" + reduction + "' is not defined for " + data.type());
    }

    private static final class ScatterTarget {
        private final Value updates;
        private final Remap output;
        private final BitSet seen;
        private final boolean add;
        private final boolean minimum;
        private final boolean extrema;
        private final boolean propagateNaN;
        private final boolean wide;
        private final MemorySegment source;
        private final MemorySegment target;
        private final String[] text;
        private final List<String> textUpdates;
        private final HashMap<Integer, StringBuilder> concatenated;
        private final String duplicate;

        ScatterTarget(Value data, Value updates, Shape shape, String reduction, String operation) {
            this.updates = updates;
            output = new Remap(data, shape);
            output.copy(data, 0, 0, output.count());
            seen = reduction.equals("none") ? new BitSet() : null;
            duplicate = operation + " indices contain duplicate targets with reduction 'none'";
            add = reduction.equals("add");
            minimum = reduction.equals("min");
            extrema = minimum || reduction.equals("max");
            // The ND reference applies NumPy extrema; element scatter uses ordered comparisons.
            propagateNaN = operation.equals("ScatterND");
            text = seen == null ? output.textData() : null;
            textUpdates = text == null ? null : ((StringTensorValue) updates).strings();
            concatenated = text != null && add ? new HashMap<>() : null;
            if (seen == null && updates instanceof ComplexTensorValue complex) {
                var lanes = complex.interleaved();
                wide = lanes.descriptor().dataType() == DataType.FLOAT64;
                source = lanes.data();
                target = output.complexData();
            } else {
                wide = false;
                source = target = null;
            }
        }

        void put(int src, int dst, int length, int key) {
            if (seen != null) {
                require(!seen.get(key), duplicate);
                seen.set(key);
                output.copy(updates, src, dst, length);
            } else if (text != null) {
                for (int end = src + length; src < end; src++, dst++) {
                    var next = textUpdates.get(src);
                    if (add) {
                        if (next.isEmpty()) continue;
                        var builder = concatenated.get(dst);
                        if (builder == null) {
                            builder = new StringBuilder(text[dst].length() + next.length()).append(text[dst]);
                            concatenated.put(dst, builder);
                        }
                        builder.append(next);
                    } else {
                        int order = compareText(next, text[dst]);
                        if (minimum ? order < 0 : order > 0) text[dst] = next;
                    }
                }
            } else if (wide) {
                var lane = ValueLayout.JAVA_DOUBLE_UNALIGNED;
                for (int s = src * 2, d = dst * 2, end = s + length * 2; s < end; s += 2, d += 2) {
                    double a = target.getAtIndex(lane, d), b = target.getAtIndex(lane, d + 1);
                    double c = source.getAtIndex(lane, s), e = source.getAtIndex(lane, s + 1);
                    if (extrema) {
                        if (takeComplex(a, b, c, e))
                            MemorySegment.copy(source, (long) s * Double.BYTES, target, (long) d * Double.BYTES, 2L * Double.BYTES);
                    } else {
                        target.setAtIndex(lane, d, add ? a + c : a * c - b * e);
                        target.setAtIndex(lane, d + 1, add ? b + e : a * e + b * c);
                    }
                }
            } else {
                var lane = ValueLayout.JAVA_FLOAT_UNALIGNED;
                for (int s = src * 2, d = dst * 2, end = s + length * 2; s < end; s += 2, d += 2) {
                    float a = target.getAtIndex(lane, d), b = target.getAtIndex(lane, d + 1);
                    float c = source.getAtIndex(lane, s), e = source.getAtIndex(lane, s + 1);
                    if (extrema) {
                        if (takeComplex(a, b, c, e))
                            MemorySegment.copy(source, (long) s * Float.BYTES, target, (long) d * Float.BYTES, 2L * Float.BYTES);
                    } else {
                        target.setAtIndex(lane, d, add ? a + c : a * c - b * e);
                        target.setAtIndex(lane, d + 1, add ? b + e : a * e + b * c);
                    }
                }
            }
        }

        private boolean takeComplex(double real, double imaginary, double nextReal, double nextImaginary) {
            if (propagateNaN) {
                if (Double.isNaN(real) || Double.isNaN(imaginary)) return false;
                if (Double.isNaN(nextReal) || Double.isNaN(nextImaginary)) return true;
            }
            return minimum ? nextReal < real || nextReal == real && nextImaginary < imaginary
                    : nextReal > real || nextReal == real && nextImaginary > imaginary;
        }

        Value finish() {
            if (concatenated != null) concatenated.forEach((index, builder) -> text[index] = builder.toString());
            return output.finish();
        }
    }

    private static int compareText(String left, String right) {
        for (int i = 0; i < Math.min(left.length(), right.length());) {
            int a = left.codePointAt(i), b = right.codePointAt(i);
            if (a != b) return Integer.compare(a, b);
            i += Character.charCount(a);
        }
        return Integer.compare(left.length(), right.length());
    }

    private static long diagonal(Value value) {
        var k = integral(value, false, "Trilu k");
        require(k.shape().rank() == 0, "Trilu k must be scalar");
        return k.at(0);
    }

    private static Value trilu(Value data, long k, boolean upper) {
        var shape = shape(data);
        int rank = shape.rank();
        require(rank >= 2, "Trilu data must have rank at least two");
        if (shape.elementCount() == 0) return data;
        var dims = shape.toLongArray();
        int rows = Math.toIntExact(dims[rank - 2]), columns = Math.toIntExact(dims[rank - 1]);
        if (upper ? k <= 1L - rows : k >= columns - 1L) return data;
        var result = new Remap(data, shape);
        result.initializeZeros();
        if (upper ? k >= columns : k <= -rows) return result.finish();
        int row = 0;
        for (int i = 0; i < result.count(); i += columns) {
            if (upper) {
                int begin = (int) Math.clamp(row + k, 0, columns);
                if (begin != columns) result.copy(data, i + begin, i + begin, columns - begin);
            } else {
                int end = (int) Math.clamp(row + k + 1, 0, columns);
                if (end != 0) result.copy(data, i, i, end);
            }
            row++;
            if (row == rows) row = 0;
        }
        return result.finish();
    }

    private static Value oneHot(Value positions, Value size, Value values, long position) {
        var indices = numeric(positions, "OneHot indices");
        var depth = numeric(size, "OneHot depth");
        var depthShape = depth.shape();
        require(depthShape.rank() == 0 || depthShape.rank() == 1 && depthShape.elementCount() == 1,
                "OneHot depth must be a scalar or one-element vector");
        var valueShape = shape(values);
        require(valueShape.rank() == 1 && valueShape.elementCount() == 2, "OneHot values must contain exactly two elements");
        long classes = depth.at(0);
        require(classes >= 0, "OneHot depth must be nonnegative and fit INT64");
        var indexShape = indices.shape();
        var dims = indexShape.toLongArray();
        int along = axis(position, dims.length + 1, "OneHot");
        var out = new long[dims.length + 1];
        System.arraycopy(dims, 0, out, 0, along);
        out[along] = classes;
        System.arraycopy(dims, along, out, along + 1, dims.length - along);
        var result = new Remap(values, Shape.of(out));
        if (result.count() == 0) return result.finish();
        result.fill(values, 0);
        int inner = Math.toIntExact(product(dims, along, dims.length));
        int count = Math.toIntExact(indexShape.elementCount());
        for (int i = 0; i < count; i++) {
            long category = indices.at(i);
            if (category < 0) category += classes;
            if (category >= 0 && category < classes) {
                int target = Math.toIntExact((i / inner * classes + category) * inner + i % inner);
                result.copy(values, 1, target, 1);
            }
        }
        return result.finish();
    }

    private static Numeric numeric(Value value, String operation) {
        var host = StructuredTensors.tensor(value, operation);
        var descriptor = host.descriptor();
        var encoding = descriptor.encodedDataType().orElse(null);
        var narrow = descriptor.narrowInteger().orElse(null);
        boolean supported = encoding != null ? encoding == EncodedDataType.UINT32 || encoding == EncodedDataType.UINT64
                : narrow != null ? narrow.bitWidth() == 8 || narrow.bitWidth() == 16
                : switch (descriptor.dataType()) {
                    case INT32, INT64, FLOAT16, FLOAT32, FLOAT64 -> true;
                    default -> false;
                };
        require(supported, operation + " requires an ONNX integer, FLOAT16, FLOAT or DOUBLE tensor");
        return new Numeric(descriptor.shape(), host.data(), descriptor.dataType(), encoding == EncodedDataType.UINT64);
    }

    private record Numeric(Shape shape, MemorySegment data, DataType type, boolean unsigned64) {
        long at(int index) {
            return switch (type) {
                case INT32 -> data.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, index);
                case INT64 -> {
                    long value = data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, index);
                    yield unsigned64 && value < 0 ? Long.MIN_VALUE : value;
                }
                case FLOAT16 -> truncate(Float16Bits.toFloat(data.getAtIndex(ValueLayout.JAVA_SHORT_UNALIGNED, index)));
                case FLOAT32 -> truncate(data.getAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, index));
                case FLOAT64 -> truncate(data.getAtIndex(ValueLayout.JAVA_DOUBLE_UNALIGNED, index));
                default -> throw new AssertionError(type);
            };
        }

        private static long truncate(double value) { return value >= -0x1p63 && value < 0x1p63 ? (long) value : Long.MIN_VALUE; }
    }

    private static Integral vector(Value value, boolean int32, String operation) {
        var input = integral(value, int32, operation);
        require(input.shape().rank() == 1, operation + " must be rank one");
        return input;
    }

    private static Integral integral(Value value, boolean int32, String operation) {
        var host = StructuredTensors.tensor(value, operation);
        var descriptor = host.descriptor();
        var type = descriptor.dataType();
        require(!descriptor.hasLogicalFormat() && (type == DataType.INT64 || int32 && type == DataType.INT32),
                operation + (int32 ? " requires INT32 or INT64" : " requires INT64"));
        return new Integral(descriptor.shape(), host.data(), type == DataType.INT32);
    }

    private record Integral(Shape shape, MemorySegment data, boolean int32) {
        long at(int index) {
            return int32 ? data.getAtIndex(ValueLayout.JAVA_INT_UNALIGNED, index) : data.getAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, index);
        }
    }

    private static long index(long value, long extent, String operation) {
        long normalized = value < 0 ? value + extent : value;
        if (normalized < 0 || normalized >= extent) {
            throw new IllegalArgumentException(operation + " index out of bounds: " + value + " for extent " + extent);
        }
        return normalized;
    }

    private static int axis(long value, int rank, String operation) {
        long normalized = value < 0 ? value + rank : value;
        require(normalized >= 0 && normalized < rank, operation + " axis is outside rank " + rank);
        return (int) normalized;
    }

    private static long product(long[] dims, int from, int to) {
        for (int i = from; i < to; i++) if (dims[i] == 0) return 0;
        long count = 1;
        for (int i = from; i < to; i++) count = Math.multiplyExact(count, dims[i]);
        return count;
    }

    private static void sameElement(Value data, Value updates, String operation) {
        require(data instanceof StringTensorValue && updates instanceof StringTensorValue
                        || data instanceof ComplexTensorValue a && updates instanceof ComplexTensorValue b
                        && a.type().precision() == b.type().precision(),
                operation + " must match the data element type");
    }

    private static void require(boolean condition, String message) {
        if (!condition) throw new IllegalArgumentException(message);
    }
}
