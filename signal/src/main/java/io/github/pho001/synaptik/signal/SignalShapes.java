package io.github.pho001.synaptik.signal;

import io.github.pho001.synaptik.tensor.Tensor;
import io.github.pho001.synaptik.tensor.TensorProducer;
import io.github.pho001.synaptik.tensor.dtype.ScalarValue;
import io.github.pho001.synaptik.tensor.operation.IndexOperation;
import io.github.pho001.synaptik.tensor.operation.Operation;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.List;
import java.util.Optional;

final class SignalShapes {
    private SignalShapes() {}

    static Tensor moveAxis(Tensor input, int source, int destination) {
        var shape = input.descriptor().shape();
        int from = shape.normalizeAxis(source);
        int to = shape.normalizeAxis(destination);
        if (from == to) return input;
        int[] axes = new int[shape.rank()];
        for (int i = 0, j = 0; i < axes.length; i++) {
            if (i == to) axes[i] = from;
            else {
                if (j == from) j++;
                axes[i] = j++;
            }
        }
        return input.permute(axes);
    }

    static Tensor padAxis(Tensor input, int axis, long before, long after) {
        if (before == 0 && after == 0) return input;
        var shape = input.descriptor().shape();
        var left = new long[shape.rank()];
        var right = new long[shape.rank()];
        left[shape.normalizeAxis(axis)] = before;
        right[shape.normalizeAxis(axis)] = after;
        return input.pad(left, right, ScalarValue.zero(input.descriptor().dataType()));
    }

    static Tensor integer(long value) { return Tensor.scalar(ScalarValue.int64(value)); }

    static Long literal(Tensor value) {
        var producer = value.provenance().map(p -> p.producer()).orElse(null);
        if (producer != null && producer.operation() instanceof Operation.Full full && full.shape().rank() == 0) {
            return switch (full.value().dataType()) {
                case INT32 -> (long) full.value().int32Value();
                case INT64 -> full.value().int64Value();
                default -> null;
            };
        }
        return null;
    }

    static Dimension dimension(Tensor value) {
        var literal = literal(value);
        return literal == null ? null : new StaticDimension(literal);
    }

    static void requireIntegerScalar(Tensor value, String role) {
        var descriptor = value.descriptor();
        if (descriptor.hasLogicalFormat() || !descriptor.dataType().isIntegral() || !descriptor.shape().isRanked()
                || descriptor.shape().rank() != 0)
            throw new IllegalArgumentException(role + " must be an INT32 or INT64 scalar");
    }

    static Shape runtimeShape(int rank) {
        var dimensions = new Dimension[rank];
        for (int i = 0; i < rank; i++) dimensions[i] = DimensionExpressions.unknown(0, Optional.empty());
        return Shape.ofDimensions(dimensions);
    }

    static Tensor range(Tensor extent) {
        return new TensorProducer(new Operation.IotaFromSize(runtimeShape(1)), List.of(extent.expandDims(0))).output(0);
    }

    static Tensor extent(Tensor input, int axis) {
        var size = input.descriptor().shape().dimension(axis).staticSize();
        return size.isPresent() ? integer(size.getAsLong()) : extents(input, axis, axis + 1).squeeze(0);
    }

    static Tensor extents(Tensor input, int start, int end) {
        return new TensorProducer(new IndexOperation.ShapeOf(start, end), List.of(input)).output(0);
    }

    static Tensor reshape(Tensor input, Tensor[] sizes, Shape shape) {
        return new TensorProducer(new Operation.ReshapeFromShape(shape, true), List.of(input, Tensor.stack(0, sizes))).output(0);
    }
}
