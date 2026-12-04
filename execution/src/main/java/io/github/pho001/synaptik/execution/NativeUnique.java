package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType.ComplexPrecision;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/** Stable scalar or lexicographic slice grouping without converting the selected elements. */
final class NativeUnique {
    private NativeUnique() {}

    static List<? extends Value> execute(ValueOperation operation, List<Value> inputs) {
        var input = inputs.getFirst();
        var parameters = operation.integers();
        int mask = Math.toIntExact(parameters.getFirst());
        boolean sorted = parameters.get(1) == 1;
        var shape = StructuredNumericalValues.shape(input);
        int axis = parameters.size() == 3 ? StructuredNumericalValues.axis(parameters.get(2), shape.rank(), "Unique") : -1;
        long elements = shape.elementCount();
        long length = axis < 0 ? elements : extent(shape, axis);
        if (elements == 0 || length == 1) {
            long groups = Math.min(length, 1);
            var result = reshape(input, outputShape(shape, axis, groups));
            if (mask == 1) return List.of(result);
            var auxiliary = new Auxiliary(mask, length, groups);
            if (groups == 1 && auxiliary.counts != null) auxiliary.counts.set(0, length);
            return auxiliary.finish(result);
        }

        int size = Math.toIntExact(length);
        int inner = 1;
        if (axis >= 0) for (int dim = axis + 1; dim < shape.rank(); dim++) inner *= Math.toIntExact(extent(shape, dim));
        int outer = Math.toIntExact(elements / length) / inner;
        var slices = new Slices(elements(input), size, outer, inner, axis < 0 || shape.rank() == 1);
        var order = new int[size];
        var starts = new int[size]; // Merge scratch, then group starts in sorted order.
        for (int i = 0; i < size; i++) order[i] = i;
        sort(order, starts, 0, size, slices);

        int groups = 1;
        starts[0] = 0;
        boolean increasing = true;
        for (int i = 1; i < size; i++) {
            if (!slices.same(order[i - 1], order[i])) {
                increasing &= order[i] > order[starts[groups - 1]];
                starts[groups++] = i;
            }
        }
        boolean identity = groups == size && (!sorted || increasing);
        long[] bySource = null;
        if (!sorted && !identity && !increasing) {
            bySource = new long[groups];
            for (int group = 0; group < groups; group++) bySource[group] = (long) order[starts[group]] << 32 | group;
            Arrays.sort(bySource);
        }

        var resultShape = outputShape(shape, axis, groups);
        Value result;
        if (identity) result = reshape(input, resultShape);
        else {
            var output = new StructuredNumericalValues.Remap(input, resultShape);
            for (int block = 0; block < outer; block++) {
                int from = block * size * inner;
                int to = block * groups * inner;
                for (int i = 0; i < groups; i++, to += inner) {
                    int group = bySource == null ? i : (int) bySource[i];
                    output.copy(input, from + order[starts[group]] * inner, to, inner);
                }
            }
            result = output.finish();
        }
        if (mask == 1) return List.of(result);

        var auxiliary = new Auxiliary(mask, length, groups);
        for (int i = 0; i < groups; i++) {
            if (identity) {
                if (auxiliary.indices != null) auxiliary.indices.set(i, i);
                if (auxiliary.inverse != null) auxiliary.inverse.set(i, i);
                if (auxiliary.counts != null) auxiliary.counts.set(i, 1);
            } else {
                int group = bySource == null ? i : (int) bySource[i];
                int begin = starts[group];
                int end = group + 1 == groups ? size : starts[group + 1];
                if (auxiliary.indices != null) auxiliary.indices.set(i, order[begin]);
                if (auxiliary.inverse != null) {
                    for (int j = begin; j < end; j++) auxiliary.inverse.set(order[j], i);
                }
                if (auxiliary.counts != null) auxiliary.counts.set(i, end - begin);
            }
        }
        return auxiliary.finish(result);
    }
    private static long extent(Shape shape, int axis) { return ((StaticDimension) shape.dimension(axis)).size(); }

    private static Shape outputShape(Shape shape, int axis, long groups) {
        if (axis < 0) return shape.rank() == 1 && extent(shape, 0) == groups ? shape : Shape.of(groups);
        if (extent(shape, axis) == groups) return shape;
        var dimensions = shape.toLongArray();
        dimensions[axis] = groups;
        return Shape.of(dimensions);
    }

    private static Value reshape(Value input, Shape shape) {
        return input instanceof StringTensorValue text ? text.reshape(shape) : ((ComplexTensorValue) input).reshape(shape);
    }

    private static void sort(int[] order, int[] scratch, int start, int end, Slices slices) {
        if (end - start <= 8) {
            for (int i = start + 1; i < end; i++) {
                int index = order[i];
                int j = i;
                while (j > start && slices.compare(order[j - 1], index) > 0) {
                    order[j] = order[j - 1];
                    j--;
                }
                order[j] = index;
            }
            return;
        }
        int middle = start + ((end - start) >>> 1);
        sort(order, scratch, start, middle, slices);
        sort(order, scratch, middle, end, slices);
        if (slices.compare(order[middle - 1], order[middle]) <= 0) return;
        int leftLength = middle - start;
        System.arraycopy(order, start, scratch, 0, leftLength);
        for (int i = start, left = 0, right = middle; left < leftLength; i++) {
            order[i] = right == end || slices.compare(scratch[left], order[right]) <= 0 ? scratch[left++] : order[right++];
        }
    }

    private record Slices(Elements elements, int length, int outer, int inner, boolean collapseNaN) {
        int compare(int first, int second) {
            for (int block = 0; block < outer; block++) {
                int a = (block * length + first) * inner;
                int b = (block * length + second) * inner;
                for (int end = a + inner; a < end; a++, b++) {
                    int result = elements.compare(a, b);
                    if (result != 0) return result;
                }
            }
            return 0;
        }

        boolean same(int first, int second) {
            for (int block = 0; block < outer; block++) {
                int a = (block * length + first) * inner;
                int b = (block * length + second) * inner;
                for (int end = a + inner; a < end; a++, b++) {
                    if (!elements.same(a, b, collapseNaN)) return false;
                }
            }
            return true;
        }
    }

    private static Elements elements(Value input) {
        if (input instanceof StringTensorValue text) return new TextElements(text.strings());
        var complex = (ComplexTensorValue) input;
        return new ComplexElements(complex.interleaved().data(), complex.type().precision() == ComplexPrecision.COMPLEX64);
    }

    private interface Elements {
        int compare(int a, int b);
        boolean same(int a, int b, boolean collapseNaN);
    }

    private record TextElements(List<String> strings) implements Elements {
        @Override public int compare(int a, int b) {
            String x = strings.get(a);
            String y = strings.get(b);
            if (x == y) return 0;
            int length = Math.min(x.length(), y.length());
            // NumPy orders Unicode code points, not UTF-16 code units.
            for (int i = 0; i < length; i++) {
                if (x.charAt(i) != y.charAt(i)) return Integer.compare(x.codePointAt(i), y.codePointAt(i));
            }
            return Integer.compare(x.length(), y.length());
        }

        @Override public boolean same(int a, int b, boolean collapseNaN) { return strings.get(a).equals(strings.get(b)); }
    }

    private record ComplexElements(MemorySegment data, boolean single) implements Elements {
        @Override public int compare(int a, int b) {
            double ar = lane(2L * a), ai = lane(2L * a + 1);
            double br = lane(2L * b), bi = lane(2L * b + 1);
            // NumPy sorts (number, number), (number, NaN), (NaN, number), (NaN, NaN).
            int ac = category(ar, ai), bc = category(br, bi);
            if (ac != bc) return Integer.compare(ac, bc);
            int real = ac < 2 ? compareNumber(ar, br) : 0;
            return real == 0 && (ac & 1) == 0 ? compareNumber(ai, bi) : real;
        }

        @Override public boolean same(int a, int b, boolean collapseNaN) {
            double ar = lane(2L * a), ai = lane(2L * a + 1);
            double br = lane(2L * b), bi = lane(2L * b + 1);
            // Axis slices of rank > 1 are structured records in NumPy, where NaNs are never equal.
            return ar == br && ai == bi || collapseNaN && category(ar, ai) != 0 && category(br, bi) != 0;
        }

        private double lane(long index) {
            return single ? data.getAtIndex(ValueLayout.JAVA_FLOAT_UNALIGNED, index)
                    : data.getAtIndex(ValueLayout.JAVA_DOUBLE_UNALIGNED, index);
        }

        private static int category(double real, double imaginary) {
            return (Double.isNaN(real) ? 2 : 0) | (Double.isNaN(imaginary) ? 1 : 0);
        }

        private static int compareNumber(double a, double b) { return a < b ? -1 : a > b ? 1 : 0; }
    }

    private record Auxiliary(IndexVector indices, IndexVector inverse, IndexVector counts) {
        Auxiliary(int mask, long length, long groups) {
            this((mask & 2) != 0 ? new IndexVector(groups) : null,
                    (mask & 4) != 0 ? new IndexVector(length) : null,
                    (mask & 8) != 0 ? new IndexVector(groups) : null);
        }

        List<? extends Value> finish(Value result) {
            var values = new ArrayList<Value>(4);
            values.add(result);
            if (indices != null) values.add(indices.finish());
            if (inverse != null) values.add(inverse.finish());
            if (counts != null) values.add(counts.finish());
            return values;
        }
    }

    private static final class IndexVector {
        private final TensorDescriptor descriptor;
        private final byte[] bytes;
        private final MemorySegment data;

        IndexVector(long length) {
            descriptor = new TensorDescriptor(DataType.INT64, Shape.of(length));
            bytes = new byte[HostValue.byteLength(descriptor)];
            data = MemorySegment.ofArray(bytes);
        }

        void set(int index, long value) { data.setAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, index, value); }
        HostValue finish() { return HostValue.adoptCanonical(descriptor, bytes); }
    }
}
