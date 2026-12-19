package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.lang.foreign.MemorySegment;
import java.util.List;
import java.util.function.BiFunction;

/** Concrete shapes and contiguous spans for joining or splitting host tensor values. */
final class SequenceGeometry {
    private SequenceGeometry() {}

    static Join concatenate(List<Value> inputs, long axis, boolean stack, String operation,
                            BiFunction<Value, Value, Shape> checkedShape) {
        if (inputs.isEmpty()) throw new IllegalArgumentException(operation + " requires at least one input");
        var members = inputs.iterator();
        var first = members.next();
        var sample = checkedShape.apply(first, first);
        int rank = sample.rank();
        int joined = StructuredNumericalValues.axis(axis, rank + (stack ? 1 : 0), operation);
        if (!stack && inputs.size() == 1) return new Join(first, sample, joined, false);
        long length = stack ? inputs.size() : extent(sample, joined);
        while (members.hasNext()) {
            var current = checkedShape.apply(first, members.next());
            if (current.rank() != rank) throw new IllegalArgumentException(operation + " ranks differ");
            for (int i = 0; i < rank; i++) {
                if (!stack && i == joined) length = Math.addExact(length, extent(current, i));
                else if (!sample.dimension(i).equals(current.dimension(i))) {
                    throw new IllegalArgumentException(operation + " non-joined dimensions differ");
                }
            }
        }
        var dimensions = new Dimension[rank + (stack ? 1 : 0)];
        for (int i = 0, from = 0; i < dimensions.length; i++) {
            if (i == joined) {
                dimensions[i] = new StaticDimension(length);
                if (!stack) from++;
            } else dimensions[i] = sample.dimension(from++);
        }
        return new Join(first, Shape.ofDimensions(dimensions), joined, stack);
    }

    record Join(Value first, Shape shape, int axis, boolean stack) {
        int innerElements() { return SequenceGeometry.innerElements(shape, axis); }
        int rowWidth(int inner) { return Math.toIntExact(inner * extent(shape, axis)); }
        int memberWidth(int inner, Shape member) {
            return stack ? inner : Math.toIntExact(inner * extent(member, axis));
        }
    }

    static Split split(Shape shape, HostValue sizes, int axis, boolean keepdims) {
        int along = StructuredNumericalValues.axis(axis, shape.rank(), "SplitToSequence");
        long extent = extent(shape, along);
        long uniform = 1;
        int count;
        MemorySegment lengths = null;
        DataType kind = null;
        if (sizes != null) {
            kind = StructuredTensors.integerKind(sizes, "SplitToSequence split input");
            switch (sizes.descriptor().shape().rank()) {
                case 0 -> uniform = StructuredTensors.integerAt(sizes.data(), kind, 0);
                case 1 -> lengths = sizes.data();
                default -> throw new IllegalArgumentException("SplitToSequence split input must be scalar or rank one");
            }
        }
        if (lengths == null) {
            if (uniform <= 0) throw new IllegalArgumentException("SplitToSequence scalar split must be positive");
            count = Math.toIntExact(extent / uniform + (extent % uniform == 0 ? 0 : 1));
        } else {
            count = Math.toIntExact(sizes.descriptor().shape().elementCount());
            long remaining = extent;
            for (int i = 0; i < count; i++) {
                long size = StructuredTensors.integerAt(lengths, kind, i);
                if (size < 0 || size > remaining) {
                    throw new IllegalArgumentException("SplitToSequence chunk lengths must be nonnegative and sum to the axis extent");
                }
                remaining -= size;
            }
            if (remaining != 0) throw new IllegalArgumentException("SplitToSequence chunk lengths do not sum to the axis extent");
        }
        Shape sharedShape = shape;
        Dimension[] chunkDimensions = null;
        if (count != 0 && sizes == null && !keepdims) {
            var squeezed = new Dimension[shape.rank() - 1];
            for (int i = 0, from = 0; i < squeezed.length; i++) {
                if (from == along) from++;
                squeezed[i] = shape.dimension(from++);
            }
            sharedShape = Shape.ofDimensions(squeezed);
        } else if (count > 1) {
            chunkDimensions = shape.dimensions().toArray(Dimension[]::new);
        }
        return new Split(shape, along, extent, count, uniform, lengths, kind, sharedShape, chunkDimensions);
    }

    record Split(Shape input, int axis, long extent, int count, long uniform, MemorySegment lengths,
                 DataType kind, Shape sharedShape, Dimension[] chunkDimensions) {
        long size(int index, long offset) {
            return lengths == null ? Math.min(uniform, extent - offset) : StructuredTensors.integerAt(lengths, kind, index);
        }

        Shape chunkShape(long size) {
            if (chunkDimensions == null) return sharedShape;
            chunkDimensions[axis] = new StaticDimension(size);
            return Shape.ofDimensions(chunkDimensions);
        }

        int innerElements() { return SequenceGeometry.innerElements(input, axis); }
        int rowWidth(int inner) { return Math.toIntExact(inner * extent); }
    }

    private static long extent(Shape shape, int axis) {
        return ((StaticDimension) shape.dimension(axis)).size();
    }

    // Called only for nonempty tensors, where the inner product fits in the element count.
    private static int innerElements(Shape shape, int axis) {
        long result = 1;
        for (int i = axis + 1; i < shape.rank(); i++) result = Math.multiplyExact(result, extent(shape, i));
        return Math.toIntExact(result);
    }
}
