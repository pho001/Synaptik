package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.DimensionExpressions;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.ShapeBroadcast;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;

/** Layout operations over native dense text and complex values. */
public final class ValueLayoutOps {
    private static final int MAX_RANK = 32;

    private ValueLayoutOps() {}

    /** Permutes the axes, reversing their order if the permutation is omitted. */
    public static ValueOperation transpose(Port input, Optional<List<Long>> permutation, String output) {
        var source = shape(input);
        var perm = permutation.orElse(null);
        if (!source.isRanked() && perm == null) return operation(ValueKind.VALUE_TRANSPOSE, input, output, source, List.of());
        int rank = source.isRanked() ? source.rank() : perm.size();
        require(rank <= MAX_RANK && (perm == null || perm.size() == rank), "Transpose needs a complete permutation");
        var dimensions = new Dimension[rank];
        var seen = new boolean[rank];
        for (int i = 0; i < rank; i++) {
            long axis = perm == null ? rank - 1 - i : perm.get(i);
            require(axis >= 0 && axis < rank && !seen[(int) axis], "Transpose permutation repeats or omits an axis");
            seen[(int) axis] = true;
            dimensions[i] = source.isRanked() ? source.dimension((int) axis) : unknown();
        }
        return operation(ValueKind.VALUE_TRANSPOSE, input, output, Shape.ofDimensions(dimensions), marked(perm));
    }

    /** Reshapes using an INT64 size vector, where a zero is literal unless it copies the corresponding input extent. */
    public static ValueOperation reshape(Port input, Port target, boolean zeroCopiesInput, String output) {
        shape(input);
        int rank = vectorLength(target);
        var result = rank < 0 ? Shape.unranked() : unknownShape(rank);
        return operation(ValueKind.VALUE_RESHAPE, input, target, output, result, List.of(zeroCopiesInput ? 0L : 1L));
    }

    /** Joins axes on each side of the split into a matrix; negative split positions count from the end. */
    public static ValueOperation flatten(Port input, long split, String output) {
        var source = shape(input);
        if (!source.isRanked()) return operation(ValueKind.VALUE_FLATTEN, input, output, unknownShape(2), List.of(split));
        long at = split < 0 ? split + source.rank() : split;
        require(at >= 0 && at <= source.rank(), "Flatten split is outside the input rank");
        var result = Shape.ofDimensions(product(source, 0, (int) at), product(source, (int) at, source.rank()));
        return operation(ValueKind.VALUE_FLATTEN, input, output, result, List.of(split));
    }

    /** Broadcasts with the shape specified by an INT64 shape vector, aligning trailing axes. */
    public static ValueOperation expand(Port input, Port target, String output) {
        var source = shape(input);
        int rank = vectorLength(target);
        var result = rank < 0 || !source.isRanked() ? Shape.unranked()
                : rank == 0 ? source : unknownShape(Math.max(rank, source.rank()));
        return operation(ValueKind.VALUE_EXPAND, input, target, output, result, List.of());
    }

    /** Selects whole values using a broadcastable BOOL predicate. */
    public static ValueOperation select(Port condition, Port whenTrue, Port whenFalse, String output) {
        var mask = controlShape(condition, DataType.BOOL, false);
        sameElement(whenTrue, whenFalse, "Select");
        var result = ShapeBroadcast.broadcast(ShapeBroadcast.broadcast(mask, shape(whenTrue)), shape(whenFalse));
        return operation(ValueKind.VALUE_WHERE, List.of(condition.name(), whenTrue.name(), whenFalse.name()), output,
                ValueTypes.withShape(whenTrue.type(), result), List.of());
    }

    /** Joins matching text or complex tensors along one axis. */
    public static ValueOperation concatenate(List<Port> inputs, long axis, String output) {
        require(!inputs.isEmpty(), "Concatenation requires at least one input");
        var first = inputs.getFirst();
        Dimension[] result = null;
        int along = 0;
        boolean known = true;
        long extent = 0;
        for (var input : inputs) {
            sameElement(first, input, "Concatenation");
            var shape = shape(input);
            if (!shape.isRanked()) {
                known = false;
                continue;
            }
            if (result == null) {
                along = axis(axis, shape.rank());
                result = shape.dimensions().toArray(Dimension[]::new);
            }
            require(result.length == shape.rank(), "Concatenation ranks differ");
            for (int i = 0; i < result.length; i++) {
                var dim = shape.dimension(i);
                if (i == along) {
                    if (known && dim instanceof StaticDimension fixed) extent = Math.addExact(extent, fixed.size());
                    else known = false;
                } else if (dim instanceof StaticDimension fixed) {
                    require(!(result[i] instanceof StaticDimension previous) || previous.size() == fixed.size(),
                            "Concatenation dimensions differ off the joined axis");
                    result[i] = fixed;
                } else if (!(result[i] instanceof StaticDimension) && !result[i].equals(dim)) {
                    result[i] = unknown();
                }
            }
        }
        if (result != null) result[along] = known ? new StaticDimension(extent) : unknown();
        var type = ValueTypes.withShape(first.type(), result == null ? Shape.unranked() : Shape.ofDimensions(result));
        return operation(ValueKind.VALUE_CONCAT, inputs.stream().map(Port::name).toList(), output, type, List.of(axis));
    }

    /** Gathers along one axis; that axis is replaced by the shape of the integer indices. */
    public static ValueOperation gather(Port input, Port indices, long axis, String output) {
        var data = shape(input);
        var subscripts = controlShape(indices, DataType.INT64, true);
        var result = Shape.unranked();
        if (data.isRanked()) {
            int along = axis(axis, data.rank());
            if (subscripts.isRanked()) {
                var dimensions = new Dimension[data.rank() + subscripts.rank() - 1];
                for (int i = 0; i < along; i++) dimensions[i] = data.dimension(i);
                for (int i = 0; i < subscripts.rank(); i++) dimensions[along + i] = subscripts.dimension(i);
                for (int i = along + 1; i < data.rank(); i++) dimensions[i + subscripts.rank() - 1] = data.dimension(i);
                result = Shape.ofDimensions(dimensions);
            }
        }
        return operation(ValueKind.VALUE_GATHER, input, indices, output, result, List.of(axis));
    }

    /** Returns the selected half-open range of logical extents as INT64. */
    public static ValueOperation shapeOf(Port input, long start, long end, String output) {
        var data = queryShape(input);
        Dimension count = data.isRanked() ? new StaticDimension(Math.max(0, boundary(end, data.rank()) - boundary(start, data.rank())))
                : unknown();
        return operation(ValueKind.VALUE_SHAPE, List.of(input.name()), output, indexType(Shape.ofDimensions(count)), List.of(start, end));
    }

    /** Counts logical values rather than the storage lanes of a complex tensor. */
    public static ValueOperation size(Port input, String output) {
        queryShape(input);
        return operation(ValueKind.VALUE_SIZE, List.of(input.name()), output, indexType(Shape.scalar()), List.of());
    }

    /** Returns row-major coordinates of nonempty strings or complex values with a nonzero component. */
    public static ValueOperation nonZero(Port input, String output) {
        var data = shape(input);
        Dimension rank = data.isRanked() ? new StaticDimension(data.rank()) : unknown();
        Dimension count = null;
        if (data.isRanked()) for (var dim : data.dimensions()) {
            if (dim.staticSize().orElse(-1) == 0) { count = new StaticDimension(0); break; }
        }
        var type = indexType(Shape.ofDimensions(rank, count == null ? unknown() : count));
        return operation(ValueKind.VALUE_NONZERO, List.of(input.name()), output, type, List.of());
    }

    /** Removes every singleton axis. */
    public static ValueOperation squeeze(Port input, String output) {
        return group(input, null, false, output);
    }

    /** Removes exactly the selected singleton axes. */
    public static ValueOperation squeeze(Port input, List<Long> axes, String output) {
        return group(input, axes, false, output);
    }

    /** Removes the singleton axes selected by a runtime INT64 vector. */
    public static ValueOperation squeeze(Port input, Port axes, String output) {
        return groupRuntime(input, axes, false, output);
    }

    /** Inserts singleton axes at positions in the resulting rank. */
    public static ValueOperation unsqueeze(Port input, List<Long> axes, String output) {
        return group(input, axes, true, output);
    }

    /** Inserts singleton axes at runtime positions supplied by an INT64 vector. */
    public static ValueOperation unsqueeze(Port input, Port axes, String output) {
        return groupRuntime(input, axes, true, output);
    }

    /** Reapplies an authored layout to replacement operands, inferring their result shape afresh. */
    public static ValueOperation rebind(ValueOperation layout, List<Port> inputs, String output) {
        require(!inputs.isEmpty() && inputs.size() == layout.inputs().size(), "Layout replacement arity differs");
        var data = inputs.getFirst();
        var params = layout.integers();
        return switch (layout.kind()) {
            case VALUE_TRANSPOSE -> transpose(data, params.isEmpty() ? Optional.empty() : Optional.of(params.subList(1, params.size())), output);
            case VALUE_RESHAPE -> reshape(data, inputs.get(1), params.getFirst() == 0, output);
            case VALUE_FLATTEN -> flatten(data, params.getFirst(), output);
            case VALUE_EXPAND -> expand(data, inputs.get(1), output);
            case VALUE_WHERE -> select(data, inputs.get(1), inputs.get(2), output);
            case VALUE_CONCAT -> concatenate(inputs, params.getFirst(), output);
            case VALUE_GATHER -> gather(data, inputs.get(1), params.getFirst(), output);
            case VALUE_SHAPE -> shapeOf(data, params.getFirst(), params.get(1), output);
            case VALUE_SIZE -> size(data, output);
            case VALUE_NONZERO -> nonZero(data, output);
            case VALUE_SQUEEZE, VALUE_UNSQUEEZE -> {
                boolean insert = layout.kind() == ValueKind.VALUE_UNSQUEEZE;
                if (inputs.size() == 2) yield groupRuntime(data, inputs.get(1), insert, output);
                yield group(data, params.isEmpty() ? null : params.subList(1, params.size()), insert, output);
            }
            default -> throw new IllegalArgumentException("Not a native value layout: " + layout.kind());
        };
    }

    private static ValueOperation groupRuntime(Port input, Port axes, boolean insert, String output) {
        var source = shape(input);
        int count = vectorLength(axes);
        var result = !source.isRanked() || count < 0 ? Shape.unranked()
                : count == 0 ? source : unknownShape(insert ? source.rank() + count : source.rank() - count);
        return operation(insert ? ValueKind.VALUE_UNSQUEEZE : ValueKind.VALUE_SQUEEZE, input, axes, output, result, List.of());
    }

    private static ValueOperation group(Port input, List<Long> axes, boolean insert, String output) {
        var source = shape(input);
        var kind = insert ? ValueKind.VALUE_UNSQUEEZE : ValueKind.VALUE_SQUEEZE;
        require(!insert || axes != null, "Inserting axes requires positions");
        if (!source.isRanked()) return operation(kind, input, output, source, marked(axes));
        int rank = source.rank();
        if (axes == null) {
            if (!source.isFullyStatic()) return operation(kind, input, output, Shape.unranked(), List.of());
            var dimensions = new Dimension[rank];
            int count = 0;
            for (var extent : source.dimensions()) if (extent.staticSize().orElseThrow() != 1) dimensions[count++] = extent;
            return operation(kind, input, output, Shape.ofDimensions(Arrays.copyOf(dimensions, count)), List.of());
        }
        int nextRank = insert ? rank + axes.size() : rank - axes.size();
        require(nextRank >= 0 && nextRank <= MAX_RANK, "Invalid singleton-axis transform rank");
        var selected = new boolean[insert ? nextRank : rank];
        for (long position : axes) {
            long axis = position < 0 ? position + selected.length : position;
            require(axis >= 0 && axis < selected.length && !selected[(int) axis], "Invalid or repeated singleton axis: " + position);
            selected[(int) axis] = true;
        }
        var dimensions = new Dimension[nextRank];
        int j = 0;
        for (int i = 0; i < selected.length; i++) {
            if (insert) dimensions[i] = selected[i] ? new StaticDimension(1) : source.dimension(j++);
            else if (!selected[i]) dimensions[j++] = source.dimension(i);
            else require(source.dimension(i).staticSize().orElse(1) == 1, "Squeeze requires singleton axes");
        }
        return operation(kind, input, output, Shape.ofDimensions(dimensions), marked(axes));
    }

    private static Shape queryShape(Port input) {
        return input.type() instanceof ValueType.Tensor tensor ? tensor.descriptor().shape() : shape(input);
    }

    static Shape shape(Port input) {
        var type = input.type();
        require(type instanceof ValueType.Text || type instanceof ValueType.Complex, "Layout requires text or complex values");
        return ValueTypes.shape(type);
    }

    static Shape controlShape(Port control, DataType type, boolean allowInt32) {
        if (control.type() instanceof ValueType.Tensor tensor) {
            var descriptor = tensor.descriptor();
            if (!descriptor.hasLogicalFormat() && (descriptor.dataType() == type || allowInt32 && descriptor.dataType() == DataType.INT32))
                return descriptor.shape();
        }
        throw new IllegalArgumentException("Layout control " + control.name() + " requires " + (allowInt32 ? "INT32 or " : "") + type);
    }

    static void sameElement(Port left, Port right, String what) {
        if (!(left.type() instanceof ValueType.Text && right.type() instanceof ValueType.Text
                || left.type() instanceof ValueType.Complex a && right.type() instanceof ValueType.Complex b
                && a.precision() == b.precision())) throw new IllegalArgumentException(what + " requires matching text or complex element types");
    }

    static int axis(long position, int rank) {
        long axis = position < 0 ? position + rank : position;
        if (axis < 0 || axis >= rank) throw new IllegalArgumentException("Layout axis is outside rank " + rank);
        return (int) axis;
    }

    private static int boundary(long position, int rank) {
        return Math.clamp(position < 0 ? position + rank : position, 0, rank);
    }

    private static ValueType.Tensor indexType(Shape shape) { return new ValueType.Tensor(new TensorDescriptor(DataType.INT64, shape)); }

    private static int vectorLength(Port target) {
        var shape = controlShape(target, DataType.INT64, false);
        if (!shape.isRanked()) return -1;
        require(shape.rank() == 1, "Layout control must be rank one");
        long length = shape.dimension(0).staticSize().orElse(-1);
        require(length <= MAX_RANK, "Layout control exceeds maximum rank " + MAX_RANK);
        return (int) length;
    }

    private static Dimension product(Shape data, int first, int last) {
        boolean known = true;
        for (int i = first; i < last; i++) {
            long size = data.dimension(i).staticSize().orElse(-1);
            if (size == 0) return data.dimension(i);
            known &= size >= 0;
        }
        if (!known) return unknown();
        long count = 1;
        for (int i = first; i < last; i++) count = Math.multiplyExact(count, data.dimension(i).staticSize().orElseThrow());
        return new StaticDimension(count);
    }

    static Dimension unknown() { return DimensionExpressions.unknown(0, Optional.empty()); }

    static Shape unknownShape(int rank) {
        require(rank >= 0 && rank <= MAX_RANK, "Invalid layout rank: " + rank);
        var dimensions = new Dimension[rank];
        for (int i = 0; i < rank; i++) dimensions[i] = unknown();
        return Shape.ofDimensions(dimensions);
    }

    private static List<Long> marked(List<Long> parameters) {
        if (parameters == null) return List.of();
        var encoded = new ArrayList<Long>(parameters.size() + 1);
        encoded.add(1L);
        encoded.addAll(parameters);
        return encoded;
    }

    private static ValueOperation operation(ValueKind kind, Port input, String output, Shape shape, List<Long> parameters) {
        return operation(kind, List.of(input.name()), output, ValueTypes.withShape(input.type(), shape), parameters);
    }

    private static ValueOperation operation(ValueKind kind, Port input, Port control, String output, Shape shape, List<Long> parameters) {
        return operation(kind, List.of(input.name(), control.name()), output, ValueTypes.withShape(input.type(), shape), parameters);
    }

    private static ValueOperation operation(ValueKind kind, List<String> inputs, String output, ValueType type, List<Long> parameters) {
        return new ValueOperation(kind, inputs, List.of(new Port(output, type)), parameters, List.of());
    }

    private static void require(boolean condition, String problem) {
        if (!condition) throw new IllegalArgumentException(problem);
    }
}
