package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexInference;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Optional;
import java.util.OptionalLong;

import static io.github.pho001.synaptik.artifact.ValueLayoutOps.axis;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.controlShape;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.shape;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.unknown;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.unknownShape;

/** Coordinate selection and movement over dense text or complex values. */
public final class ValueIndexingOps {
    private ValueIndexingOps() {}

    /** Slices with clipped starts and ends, in axis order if axes are omitted. */
    public static ValueOperation slice(Port input, List<Long> starts, List<Long> ends, Optional<List<Long>> axes, String output) {
        var data = shape(input);
        var selected = axes.orElse(null);
        int count = starts.size();
        require(count <= 32 && ends.size() == count && (selected == null || selected.size() == count), "Slice bounds and axes differ in length");
        var parameters = new ArrayList<Long>(1 + count * (selected == null ? 2 : 3));
        parameters.add((long) count);
        parameters.addAll(starts);
        parameters.addAll(ends);
        if (selected != null) parameters.addAll(selected);
        var result = data;
        if (data.isRanked() && count != 0) {
            var dimensions = data.dimensions().toArray(Dimension[]::new);
            var positions = new int[count];
            for (int i = 0; i < count; i++) positions[i] = selected == null ? i : Math.toIntExact(selected.get(i));
            var steps = new long[count];
            Arrays.fill(steps, 1);
            // Bounds are independent per axis. Ignore lengths computed for symbolic extents.
            var extents = data.dimensions().stream().mapToLong(dim -> dim.staticSize().orElse(0)).toArray();
            var slice = IndexInference.slice(Shape.of(extents), starts.stream().mapToLong(Long::longValue).toArray(),
                    ends.stream().mapToLong(Long::longValue).toArray(), positions, steps);
            for (int i = 0; i < count; i++) {
                int along = slice.axes().get(i);
                dimensions[along] = extent(dimensions[along]) < 0 ? unknown() : new StaticDimension(slice.lengths().get(i));
            }
            result = Shape.ofDimensions(dimensions);
        }
        return operation(ValueKind.VALUE_SLICE, List.of(input.name()), input, output, result, parameters);
    }

    /** Slices with runtime integer bounds, optional selected axes and optional signed strides. */
    public static ValueOperation slice(Port input, Port starts, Port ends, Optional<Port> axes, Optional<Port> steps, String output) {
        var data = shape(input);
        long count = vectorExtent(starts, DataType.INT64, true);
        var type = ((ValueType.Tensor) starts.type()).descriptor().dataType();
        count = matchingCount(count, vectorExtent(ends, type, false));
        var names = new ArrayList<String>(5);
        names.add(input.name());
        names.add(starts.name());
        names.add(ends.name());
        long mask = 0;
        if (axes.isPresent()) {
            var selected = axes.get();
            count = matchingCount(count, vectorExtent(selected, type, false));
            names.add(selected.name());
            mask |= 1;
        }
        if (steps.isPresent()) {
            var strides = steps.get();
            count = matchingCount(count, vectorExtent(strides, type, false));
            names.add(strides.name());
            mask |= 2;
        }
        var result = data;
        if (data.isRanked()) {
            require(count <= data.rank(), "Slice bounds exceed the data rank");
            if (count < 0 || count != 0 && axes.isPresent()) result = unknownShape(data.rank());
            else if (count != 0) {
                var dimensions = data.dimensions().toArray(Dimension[]::new);
                for (int i = 0; i < count; i++) if (extent(dimensions[i]) != 0) dimensions[i] = unknown();
                result = Shape.ofDimensions(dimensions);
            }
        }
        return operation(ValueKind.VALUE_SLICE, names, input, output, result, List.of(mask));
    }

    /** Picks one source element per index at matching coordinates on the other axes. */
    public static ValueOperation gatherElements(Port input, Port indices, long axis, String output) {
        var data = shape(input);
        var index = controlShape(indices, DataType.INT64, true);
        var result = index;
        if (index.isRanked()) axis(axis, index.rank());
        if (data.isRanked()) {
            int along = axis(axis, data.rank());
            if (!index.isRanked()) result = unknownShape(data.rank());
            else {
                require(data.rank() == index.rank(), "GatherElements indices and data ranks differ");
                for (int i = 0; i < data.rank(); i++) {
                    if (i == along) continue;
                    long source = extent(data.dimension(i)), target = extent(index.dimension(i));
                    require(source < 0 || target < 0 || target <= source, "GatherElements indices exceed a non-gather extent");
                }
            }
        }
        return operation(ValueKind.VALUE_GATHER_ELEMENTS, input, indices, output, result, List.of(axis));
    }

    /** Picks slices addressed by INT64 index tuples after a shared batch prefix. */
    public static ValueOperation gatherND(Port input, Port indices, long batch, String output) {
        var data = shape(input);
        var index = controlShape(indices, DataType.INT64, false);
        require(batch >= 0 && (!data.isRanked() || batch < data.rank()) && (!index.isRanked() || batch < index.rank()),
                "GatherND batch prefix exceeds an input rank");
        var result = Shape.unranked();
        if (index.isRanked()) {
            int prefix = index.rank() - 1;
            long tuple = extent(index.dimension(prefix));
            require(tuple != 0 && (!data.isRanked() || tuple < 0 || tuple <= data.rank() - batch), "Invalid GatherND tuple width");
            if (data.isRanked()) {
                for (int i = 0; i < batch; i++) require(sameExtent(extent(data.dimension(i)), extent(index.dimension(i))),
                        "GatherND batch extents differ");
                if (tuple >= 0) {
                    int tail = (int) (batch + tuple);
                    var dimensions = new Dimension[prefix + data.rank() - tail];
                    for (int i = 0; i < prefix; i++) {
                        var lane = index.dimension(i);
                        dimensions[i] = i < batch && extent(lane) < 0 ? data.dimension(i) : lane;
                    }
                    for (int i = tail; i < data.rank(); i++) dimensions[prefix + i - tail] = data.dimension(i);
                    result = Shape.ofDimensions(dimensions);
                }
            }
        }
        return operation(ValueKind.VALUE_GATHER_ND, input, indices, output, result, List.of(batch));
    }

    /** Repeats each axis by the corresponding INT64 count. */
    public static ValueOperation tile(Port input, Port repeats, String output) {
        var data = shape(input);
        long count = vectorExtent(repeats, DataType.INT64, false);
        require(!data.isRanked() || count < 0 || count == data.rank(), "Tile requires one repeat per axis");
        var result = data.isRanked() ? unknownShape(data.rank()) : count < 0 ? data : unknownShape(Math.toIntExact(count));
        return operation(ValueKind.VALUE_TILE, input, repeats, output, result, List.of());
    }

    /** Retains the lanes selected by a BOOL vector; omit the axis to select from the flattened source. */
    public static ValueOperation compress(Port input, Port condition, OptionalLong axis, String output) {
        var data = shape(input);
        long count = vectorExtent(condition, DataType.BOOL, false);
        require(!data.isRanked() || data.rank() >= 1, "Compress requires nonscalar data");
        Shape result;
        if (axis.isEmpty()) {
            boolean empty = count == 0 || data.isRanked() && data.dimensions().stream().anyMatch(dim -> extent(dim) == 0);
            result = empty ? Shape.of(0) : unknownShape(1);
        } else if (!data.isRanked()) result = data;
        else {
            int along = axis(axis.getAsLong(), data.rank());
            var dimensions = data.dimensions().toArray(Dimension[]::new);
            dimensions[along] = count == 0 || extent(dimensions[along]) == 0 ? new StaticDimension(0) : unknown();
            result = Shape.ofDimensions(dimensions);
        }
        return operation(ValueKind.VALUE_COMPRESS, input, condition, output, result, axis.isEmpty() ? List.of() : List.of(axis.getAsLong()));
    }

    /** Reverses each batch item's prefix on the time axis, leaving its tail unchanged. */
    public static ValueOperation reverseSequence(Port input, Port lengths, int batch, int time, String output) {
        require((batch == 0 || batch == 1) && (time == 0 || time == 1) && batch != time,
                "Sequence reversal requires distinct batch and time axes from {0, 1}");
        var data = shape(input);
        long count = vectorExtent(lengths, DataType.INT64, false);
        if (data.isRanked()) {
            require(data.rank() >= 2, "Sequence reversal requires rank at least two");
            require(sameExtent(count, extent(data.dimension(batch))), "Sequence lengths and batch extent differ");
        }
        return operation(ValueKind.VALUE_REVERSE_SEQUENCE, input, lengths, output, data, List.of((long) batch, (long) time));
    }

    /** Applies a previously authored index operation to replacement typed operands. */
    public static ValueOperation rebind(ValueOperation operation, List<Port> inputs, String output) {
        require(!inputs.isEmpty() && inputs.size() == operation.inputs().size(), "Indexing replacement arity differs");
        var data = inputs.getFirst();
        var parameters = operation.integers();
        return switch (operation.kind()) {
            case VALUE_SLICE -> {
                if (inputs.size() == 1) {
                    int n = Math.toIntExact(parameters.getFirst());
                    yield slice(data, parameters.subList(1, n + 1), parameters.subList(n + 1, 2 * n + 1),
                            parameters.size() > 2 * n + 1 ? Optional.of(parameters.subList(2 * n + 1, parameters.size())) : Optional.empty(), output);
                }
                long mask = parameters.getFirst();
                yield slice(data, inputs.get(1), inputs.get(2), (mask & 1) != 0 ? Optional.of(inputs.get(3)) : Optional.empty(),
                        (mask & 2) != 0 ? Optional.of(inputs.getLast()) : Optional.empty(), output);
            }
            case VALUE_GATHER_ELEMENTS -> gatherElements(data, inputs.get(1), parameters.getFirst(), output);
            case VALUE_GATHER_ND -> gatherND(data, inputs.get(1), parameters.getFirst(), output);
            case VALUE_TILE -> tile(data, inputs.get(1), output);
            case VALUE_COMPRESS -> compress(data, inputs.get(1), parameters.isEmpty() ? OptionalLong.empty() : OptionalLong.of(parameters.getFirst()), output);
            case VALUE_REVERSE_SEQUENCE -> reverseSequence(data, inputs.get(1), parameters.getFirst().intValue(), parameters.getLast().intValue(), output);
            default -> throw new IllegalArgumentException("Not a native indexing operation: " + operation.kind());
        };
    }


    private static long vectorExtent(Port value, DataType type, boolean int32) {
        var shape = controlShape(value, type, int32);
        if (!shape.isRanked()) return -1;
        require(shape.rank() == 1, "Indexing control must be a vector");
        return extent(shape.dimension(0));
    }

    private static long matchingCount(long a, long b) {
        require(sameExtent(a, b), "Slice controls differ in length");
        return Math.max(a, b);
    }

    private static long extent(Dimension dim) { return dim.staticSize().orElse(-1); }

    private static boolean sameExtent(long a, long b) { return a < 0 || b < 0 || a == b; }

    private static ValueOperation operation(ValueKind kind, Port data, Port control, String output, Shape shape, List<Long> parameters) {
        return operation(kind, List.of(data.name(), control.name()), data, output, shape, parameters);
    }

    private static ValueOperation operation(ValueKind kind, List<String> inputs, Port data, String output, Shape shape, List<Long> parameters) {
        return new ValueOperation(kind, inputs, List.of(new Port(output, ValueTypes.withShape(data.type(), shape))), parameters, List.of());
    }

    private static void require(boolean condition, String problem) {
        if (!condition) throw new IllegalArgumentException(problem);
    }
}
