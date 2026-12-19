package io.github.pho001.synaptik.execution;

import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.artifact.ValueType;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Iterator;
import java.util.List;
import java.util.NoSuchElementException;

/** Transports dense sequence data and layout metadata through row-major lane axes. */
final class StructuredSequenceAdjoints {
    private static final TensorDescriptor SCALAR_INT64 = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final byte[] EMPTY = new byte[0];

    private StructuredSequenceAdjoints() {}

    static List<? extends Value> execute(ValueOperation step, SequenceValue sequence, List<Value> inputs) {
        var type = step.outputs().getFirst().type();
        return switch (step.kind()) {
            case SEQUENCE_PACK -> List.of(pack(sequence, ((ValueType.Tensor) type).descriptor()));
            case SEQUENCE_LAYOUT -> layout(sequence, step.outputs().size() - 3);
            case SEQUENCE_ADDRESSES -> List.of(addresses(sequence, ((ValueType.Sequence) type).element(),
                    StructuredTensors.tensor(inputs.get(1), "SequenceAddresses offset")));
            case SEQUENCE_UNPACK_GRADIENT -> List.of(unpack(sequence, ((ValueType.Sequence) type).element(),
                    StructuredTensors.tensor(inputs.get(1), "SequenceUnpackGradient cotangent")));
            default -> throw new AssertionError(step.kind());
        };
    }

    private static HostValue pack(SequenceValue sequence, TensorDescriptor type) {
        var elements = leaves(sequence);
        long count = 0;
        HostValue sole = null;
        for (var value : elements) {
            var member = (HostValue) value;
            long lanes = member.descriptor().shape().elementCount();
            if (lanes == 0) continue;
            sole = count == 0 ? member : null;
            count = Math.addExact(count, lanes);
        }
        var shape = Shape.of(count);
        if (sole != null) return sole.reshape(shape);
        var packed = type.withShape(shape);
        if (count == 0) return HostValue.adoptCanonical(packed, EMPTY);
        var result = new byte[HostValue.byteLength(packed)];
        int offset = 0;
        for (var value : elements) {
            var member = (HostValue) value;
            int size = HostValue.byteLength(member.descriptor());
            if (size == 0) continue;
            member.copyBytes(0, result, offset, size);
            offset += size;
        }
        return HostValue.adoptCanonical(packed, result);
    }

    private static List<HostValue> layout(SequenceValue sequence, int levels) {
        if (levels == 0) return leafLayout(sequence.elements(), sequence.size());
        var counts = new long[levels + 1];
        counts[0] = sequence.size();
        childCounts(sequence, 0, counts, null, null);
        var bytes = new byte[levels][];
        var prefixes = new MemorySegment[levels];
        var index = new long[levels];
        for (int i = 0; i < levels; i++) {
            bytes[i] = new byte[HostValue.byteLength(prefixType(counts[i]))];
            prefixes[i] = MemorySegment.ofArray(bytes[i]);
        }
        long leafCount = counts[levels];
        java.util.Arrays.fill(counts, 0);
        childCounts(sequence, 0, counts, prefixes, index);
        var layout = new ArrayList<HostValue>(levels + 3);
        layout.addAll(leafLayout(leaves(sequence), leafCount));
        for (int i = levels - 1; i >= 0; i--) layout.add(HostValue.adoptCanonical(prefixType(index[i]), bytes[i]));
        return layout;
    }

    private static void childCounts(SequenceValue parent, int level, long[] totals, MemorySegment[] prefixes, long[] indexes) {
        for (var child : parent.elements()) {
            var sequence = (SequenceValue) child;
            totals[level + 1] = Math.addExact(totals[level + 1], sequence.size());
            if (prefixes != null) prefixes[level].setAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, ++indexes[level], totals[level + 1]);
            if (level + 2 < totals.length) childCounts(sequence, level + 1, totals, prefixes, indexes);
        }
    }

    private static TensorDescriptor prefixType(long count) {
        return SCALAR_INT64.withShape(Shape.of(Math.addExact(count, 1)));
    }

    private static Iterable<Value> leaves(SequenceValue sequence) {
        if (!(sequence.type().element() instanceof ValueType.Sequence)) return sequence.elements();
        return () -> new Iterator<>() {
            private final ArrayDeque<Iterator<Value>> levels = new ArrayDeque<>();
            { levels.addLast(sequence.elements().iterator()); }
            private Value next = advance();

            private Value advance() {
                while (!levels.isEmpty()) {
                    var current = levels.getLast();
                    if (!current.hasNext()) {
                        levels.removeLast();
                        continue;
                    }
                    var member = current.next();
                    if (member instanceof SequenceValue nested) levels.addLast(nested.elements().iterator());
                    else return member;
                }
                return null;
            }

            @Override public boolean hasNext() { return next != null; }

            @Override public Value next() {
                if (next == null) throw new NoSuchElementException();
                var result = next;
                next = advance();
                return result;
            }
        };
    }

    private static List<HostValue> leafLayout(Iterable<Value> elements, long count) {
        var prefixType = prefixType(count);
        int prefixBytes = HostValue.byteLength(prefixType);
        var offsets = new byte[prefixBytes];
        var shapeOffsets = new byte[prefixBytes];
        var lanePrefix = MemorySegment.ofArray(offsets);
        var shapePrefix = MemorySegment.ofArray(shapeOffsets);
        long lanes = 0;
        long rankSum = 0;
        int index = 0;
        for (var value : elements) {
            var shape = ((HostValue) value).descriptor().shape();
            lanes = Math.addExact(lanes, shape.elementCount());
            rankSum = Math.addExact(rankSum, shape.rank());
            ++index;
            lanePrefix.setAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, index, lanes);
            shapePrefix.setAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, index, rankSum);
        }

        var dimensionsType = SCALAR_INT64.withShape(Shape.of(rankSum));
        var dimensions = rankSum == 0 ? EMPTY : new byte[HostValue.byteLength(dimensionsType)];
        if (rankSum != 0) {
            var sizes = MemorySegment.ofArray(dimensions);
            int dimension = 0;
            for (var value : elements) {
                var shape = ((HostValue) value).descriptor().shape();
                for (int axis = 0; axis < shape.rank(); axis++)
                    sizes.setAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, dimension++, ((StaticDimension) shape.dimension(axis)).size());
            }
        }
        return List.of(HostValue.adoptCanonical(prefixType, offsets),
                HostValue.adoptCanonical(dimensionsType, dimensions),
                HostValue.adoptCanonical(prefixType, shapeOffsets));
    }

    private static SequenceValue addresses(SequenceValue sequence, ValueType type, HostValue offset) {
        if (!offset.descriptor().equals(SCALAR_INT64))
            throw new IllegalArgumentException("SequenceAddresses requires a scalar INT64 offset");
        long start = offset.data().get(ValueLayout.JAVA_LONG_UNALIGNED, 0);
        if (start < 0) throw new IllegalArgumentException("SequenceAddresses offset must be nonnegative");
        var result = new ArrayList<HostValue>(sequence.size());
        long used = 0;
        for (var value : sequence.elements()) {
            var shape = ((HostValue) value).descriptor().shape();
            var descriptor = SCALAR_INT64.withShape(shape);
            long count = shape.elementCount();
            if (count == 0) {
                result.add(HostValue.adoptCanonical(descriptor, EMPTY));
                continue;
            }
            long end = Math.addExact(used, count);
            if (start > Long.MAX_VALUE - (end - 1))
                throw new IllegalArgumentException("SequenceAddresses lane address exceeds INT64");
            var bytes = new byte[HostValue.byteLength(descriptor)];
            var destination = MemorySegment.ofArray(bytes);
            long first = start + used;
            for (int i = 0; i < count; i++) destination.setAtIndex(ValueLayout.JAVA_LONG_UNALIGNED, i, first + i);
            result.add(HostValue.adoptCanonical(descriptor, bytes));
            used = end;
        }
        return SequenceValue.of(type, result);
    }

    private static SequenceValue unpack(SequenceValue sequence, ValueType type, HostValue dense) {
        var packed = dense.descriptor();
        var shape = packed.shape();
        if (shape.rank() == 0) throw new IllegalArgumentException("SequenceUnpackGradient requires a trailing packed lane axis");
        int targetRank = shape.rank() - 1;
        long lanes = ((StaticDimension) shape.dimension(targetRank)).size();
        var elements = sequence.elements();
        long count = 0;
        for (var value : elements) count = Math.addExact(count, ((HostValue) value).descriptor().shape().elementCount());
        if (lanes != count)
            throw new IllegalArgumentException("SequenceUnpackGradient trailing axis must match the sequence lane count");

        var result = new ArrayList<HostValue>(elements.size());
        // A zero target axis can make storage empty even when the logical lane axis is huge.
        int rowBytes = shape.elementCount() == 0 ? 0
                : Math.toIntExact(lanes * (packed.dataType().bitWidth() / Byte.SIZE));
        int offset = 0;
        for (var value : elements) {
            var member = ((HostValue) value).descriptor();
            var memberShape = unpackedShape(shape, targetRank, member.shape());
            var descriptor = packed.withShape(memberShape);
            int length = HostValue.byteLength(descriptor);
            if (length == 0) {
                result.add(HostValue.adoptCanonical(descriptor, EMPTY));
                continue;
            }
            int block = HostValue.byteLength(member);
            if (block == rowBytes) {
                result.add(dense.reshape(memberShape));
            } else {
                var bytes = new byte[length];
                long source = offset;
                for (int target = 0; target < length; target += block, source += rowBytes)
                    dense.copyBytes((int) source, bytes, target, block);
                result.add(HostValue.adoptCanonical(descriptor, bytes));
            }
            offset += block;
        }
        return SequenceValue.of(type, result);
    }

    private static Shape unpackedShape(Shape dense, int targetRank, Shape member) {
        if (targetRank == 0) return member;
        var dimensions = new Dimension[Math.addExact(targetRank, member.rank())];
        for (int axis = 0; axis < targetRank; axis++) dimensions[axis] = dense.dimension(axis);
        for (int axis = 0; axis < member.rank(); axis++) dimensions[targetRank + axis] = member.dimension(axis);
        return Shape.ofDimensions(dimensions);
    }
}
