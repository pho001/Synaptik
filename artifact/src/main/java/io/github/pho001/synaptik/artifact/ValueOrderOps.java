package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.TensorDescriptor;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;
import java.util.OptionalLong;

import static io.github.pho001.synaptik.artifact.ValueLayoutOps.axis;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.shape;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.unknown;

/** Value-dependent ordering for text and complex tensors. */
public final class ValueOrderOps {
    private ValueOrderOps() {}

    /**
     * Deduplicates scalars in row-major order, or slices along the selected axis. Unsorted results follow
     * first occurrence. Sorted text uses Unicode code-point order; complex values are ordered by their lanes.
     * Optional INT64 results are the first occurrence, inverse mapping and frequency, in that order.
     */
    public static ValueOperation unique(Port input, OptionalLong axis, boolean sorted, String values,
                                        Optional<String> first, Optional<String> inverse, Optional<String> counts) {
        long mask = 1L | (first.isPresent() ? 2 : 0) | (inverse.isPresent() ? 4 : 0) | (counts.isPresent() ? 8 : 0);
        var names = new ArrayList<String>(Long.bitCount(mask));
        names.add(values);
        first.ifPresent(names::add);
        inverse.ifPresent(names::add);
        counts.ifPresent(names::add);
        return unique(input, axis, sorted, mask, names);
    }

    /** Infers unique result shapes at the replacement input, retaining the requested result slots. */
    public static ValueOperation rebindUnique(ValueOperation original, Port input, List<String> outputs) {
        if (original.kind() != ValueKind.VALUE_UNIQUE || original.outputs().size() != outputs.size())
            throw new IllegalArgumentException("Unique replacement arity or operation differs");
        var parameters = original.integers();
        var axis = parameters.size() == 3 ? OptionalLong.of(parameters.get(2)) : OptionalLong.empty();
        return unique(input, axis, parameters.get(1) != 0, parameters.getFirst(), outputs);
    }

    private static ValueOperation unique(Port input, OptionalLong selected, boolean sorted, long mask, List<String> names) {
        var data = shape(input);
        int along = selected.isPresent() && data.isRanked() ? axis(selected.getAsLong(), data.rank()) : -1;
        Dimension length = selected.isEmpty() ? flatLength(data) : along >= 0 ? data.dimension(along) : unknown();
        Dimension distinct = unknown();
        if (length instanceof StaticDimension size) {
            if (size.size() <= 1) distinct = size;
            else if (along >= 0 && hasZeroExtent(data, along)) distinct = new StaticDimension(1);
        }
        Shape vector = Shape.ofDimensions(distinct);
        Shape result;
        if (selected.isEmpty()) result = vector;
        else if (along < 0) result = Shape.unranked();
        else {
            var dimensions = data.dimensions().toArray(Dimension[]::new);
            dimensions[along] = distinct;
            result = Shape.ofDimensions(dimensions);
        }
        var ports = new ArrayList<Port>(names.size());
        ports.add(new Port(names.getFirst(), ValueTypes.withShape(input.type(), result)));
        for (int slot = 1; slot < 4; slot++) if ((mask & (1L << slot)) != 0) {
            var type = new ValueType.Tensor(new TensorDescriptor(DataType.INT64, slot == 2 ? Shape.ofDimensions(length) : vector));
            ports.add(new Port(names.get(ports.size()), type));
        }
        long order = sorted ? 1 : 0;
        return new ValueOperation(ValueKind.VALUE_UNIQUE, List.of(input.name()), ports,
                selected.isPresent() ? List.of(mask, order, selected.getAsLong()) : List.of(mask, order), List.of());
    }

    private static Dimension flatLength(Shape data) {
        if (data.isRanked() && data.rank() == 1) return data.dimension(0);
        if (hasZeroExtent(data, -1)) return new StaticDimension(0);
        var length = data.knownElementCount();
        return length.isPresent() ? new StaticDimension(length.getAsLong()) : unknown();
    }

    private static boolean hasZeroExtent(Shape data, int skip) {
        if (data.isRanked()) for (int i = 0; i < data.rank(); i++) {
            if (i != skip && data.dimension(i).staticSize().orElse(-1) == 0) return true;
        }
        return false;
    }
}
