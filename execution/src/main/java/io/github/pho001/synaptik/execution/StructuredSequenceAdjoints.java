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
import java.util.ArrayList;
import java.util.List;

/** Transports dense sequence data and layout metadata through row-major lane axes. */
final class StructuredSequenceAdjoints {
    private static final TensorDescriptor SCALAR_INT64 = new TensorDescriptor(DataType.INT64, Shape.scalar());
    private static final byte[] EMPTY = new byte[0];

    private StructuredSequenceAdjoints() {}

    static List<? extends Value> execute(ValueOperation step, SequenceValue sequence, List<Value> inputs) {
        var type = step.outputs().getFirst().type();
        return switch (step.kind()) {
            case SEQUENCE_PACK -> List.of(pack(sequence, ((ValueType.Tensor) type).descriptor()));
            case SEQUENCE_LAYOUT -> layout(sequence);
            case SEQUENCE_ADDRESSES -> List.of(addresses(sequence, ((ValueType.Sequence) type).element(),
                    StructuredTensors.tensor(inputs.get(1), "SequenceAddresses offset")));
            case SEQUENCE_UNPACK_GRADIENT -> List.of(unpack(sequence, ((ValueType.Sequence) type).element(),
                    StructuredTensors.tensor(inputs.get(1), "SequenceUnpackGradient cotangent")));
            default -> throw new AssertionError(step.kind());
        };
    }

    private static HostValue pack(SequenceValue sequence, TensorDescriptor type) {
        var elements = sequence.elements();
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

    private static List<HostValue> layout(SequenceValue sequence) {
        var elements = sequence.elements();
        var prefixType = SCALAR_INT64.withShape(Shape.of((long) elements.size() + 1));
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
