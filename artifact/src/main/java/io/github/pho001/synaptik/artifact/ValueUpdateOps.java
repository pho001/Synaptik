package io.github.pho001.synaptik.artifact;

import io.github.pho001.synaptik.artifact.StructuredGraph.Port;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueKind;
import io.github.pho001.synaptik.artifact.StructuredGraph.ValueOperation;
import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.IndexOperation.PadMode;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.shape.Dimension;
import io.github.pho001.synaptik.tensor.shape.Shape;
import io.github.pho001.synaptik.tensor.shape.StaticDimension;

import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Optional;

import static io.github.pho001.synaptik.artifact.ValueLayoutOps.axis;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.controlShape;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.sameElement;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.shape;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.unknown;
import static io.github.pho001.synaptik.artifact.ValueLayoutOps.unknownShape;

/** Typed split, padding and update operations on dense text and complex values. */
public final class ValueUpdateOps {
    private static final long SPLIT_EQUAL = 0, SPLIT_INPUT = 1, SPLIT_COUNT = 2, SPLIT_ATTRIBUTE = 3;
    private static final long PAD_VALUE = 1, PAD_AXES = 2;

    private ValueUpdateOps() {}

    /** Splits into equal parts, or allows only the final part to be shorter. */
    public static ValueOperation split(Port input, long axis, boolean unevenTail, List<String> outputs) {
        return split(input, axis, unevenTail ? SPLIT_COUNT : SPLIT_EQUAL, null, null, outputs);
    }

    /** Splits into the named parts whose lengths come from an INT64 vector. */
    public static ValueOperation split(Port input, Port sizes, long axis, List<String> outputs) {
        long count = vectorLength(controlShape(sizes, DataType.INT64, false));
        require(count < 0 || count == outputs.size(), "Split lengths must match output count");
        return split(input, axis, SPLIT_INPUT, sizes, null, outputs);
    }

    /** Splits into fixed lengths in output order. */
    public static ValueOperation split(Port input, List<Long> sizes, long axis, List<String> outputs) {
        require(sizes.size() == outputs.size(), "Split lengths must match output count");
        return split(input, axis, SPLIT_ATTRIBUTE, null, sizes, outputs);
    }

    private static ValueOperation split(Port input, long axis, long form, Port runtimeSizes, List<Long> sizes, List<String> outputs) {
        require(!outputs.isEmpty(), "Split needs at least one result");
        var source = shape(input);
        int along = source.isRanked() ? axis(axis, source.rank()) : -1;
        long extent = extent(source, along);
        long chunk = -1, tail = -1;
        List<Long> parameters;
        if (sizes != null) {
            long total = 0;
            var encoded = new ArrayList<Long>(sizes.size() + 2);
            encoded.add(axis);
            encoded.add(form);
            for (long length : sizes) {
                require(length >= 0, "Split lengths must be nonnegative");
                total = Math.addExact(total, length);
                encoded.add(length);
            }
            require(extent < 0 || total == extent, "Split lengths must sum to the axis extent");
            parameters = encoded;
        } else {
            if (extent >= 0 && form != SPLIT_INPUT) {
                require(form != SPLIT_EQUAL || extent % outputs.size() == 0, "Split cannot divide the axis evenly");
                chunk = Math.ceilDiv(extent, outputs.size());
                tail = extent - Math.multiplyExact(chunk, outputs.size() - 1L);
                require(tail >= 0, "Split cannot produce that many parts with one shorter tail");
            }
            parameters = List.of(axis, form);
        }
        var results = new ArrayList<Port>(outputs.size());
        Dimension[] dimensions = source.isRanked() && outputs.size() != 1 ? source.dimensions().toArray(Dimension[]::new) : null;
        for (int i = 0; i < outputs.size(); i++) {
            var target = source;
            if (dimensions != null) {
                long length = sizes != null ? sizes.get(i) : i == outputs.size() - 1 ? tail : chunk;
                dimensions[along] = length < 0 ? unknown() : new StaticDimension(length);
                target = Shape.ofDimensions(dimensions);
            }
            results.add(new Port(outputs.get(i), ValueTypes.withShape(input.type(), target)));
        }
        return new ValueOperation(ValueKind.VALUE_SPLIT,
                runtimeSizes == null ? List.of(input.name()) : List.of(input.name(), runtimeSizes.name()), results, parameters, List.of());
    }

    /** Crops negative widths before applying positive padding; omitted axes mean all axes. */
    public static ValueOperation pad(Port input, Port widths, Optional<Port> fill, Optional<Port> axes, PadMode mode, String output) {
        var data = shape(input);
        long count = vectorLength(controlShape(widths, DataType.INT64, false));
        long axisCount = data.isRanked() ? data.rank() : -1;
        if (axes.isPresent()) {
            axisCount = vectorLength(controlShape(axes.get(), DataType.INT64, true));
            require(!data.isRanked() || axisCount <= data.rank(), "Pad axes exceed the data rank");
        }
        require(count < 0 || (count & 1) == 0 && (axisCount < 0 || count / 2 == axisCount), "Pad needs two widths per axis");
        var names = new ArrayList<String>(4);
        names.add(input.name());
        names.add(widths.name());
        long mask = 0;
        if (fill.isPresent()) {
            var value = fill.get();
            sameElement(input, value, "Pad fill");
            rank(shape(value), 0, "Pad fill must be scalar");
            names.add(value.name());
            mask |= PAD_VALUE;
        }
        if (axes.isPresent()) {
            names.add(axes.get().name());
            mask |= PAD_AXES;
        }
        var target = !data.isRanked() || axisCount == 0 || count == 0 ? data : unknownShape(data.rank());
        return operation(ValueKind.VALUE_PAD, names, input, target, output, List.of(mask), List.of(mode.name().toLowerCase(Locale.ROOT)));
    }

    /** Applies element updates at one index per coordinate; text addition concatenates in encounter order. */
    public static ValueOperation scatterElements(Port input, Port indices, Port updates, long axis, ScatterReduction reduction, String output) {
        return scatter(input, indices, updates, axis, true, reduction, output);
    }

    /** Applies updates to the slices addressed by INT64 tuples. */
    public static ValueOperation scatterND(Port input, Port indices, Port updates, ScatterReduction reduction, String output) {
        return scatter(input, indices, updates, 0, false, reduction, output);
    }

    private static ValueOperation scatter(Port input, Port indices, Port updates, long axis, boolean elements,
                                          ScatterReduction reduction, String output) {
        require(reduction != ScatterReduction.MUL || input.type() instanceof ValueType.Complex, "Scatter multiplication is not defined for STRING");
        sameElement(input, updates, "Scatter updates");
        var data = shape(input);
        var index = controlShape(indices, DataType.INT64, elements);
        var update = shape(updates);
        minRank(data, 1, "Scatter data needs a positive rank");
        minRank(index, 1, "Scatter indices need a positive rank");
        if (elements) elementShapes(data, index, update, axis);
        else tupleShapes(data, index, update);
        return operation(elements ? ValueKind.VALUE_SCATTER_ELEMENTS : ValueKind.VALUE_SCATTER_ND,
                List.of(input.name(), indices.name(), updates.name()), input, data, output,
                elements ? List.of(axis) : List.of(), List.of(reduction.name().toLowerCase(Locale.ROOT)));
    }

    /** Keeps one triangle of each trailing matrix and fills excluded values with their typed zero. */
    public static ValueOperation triangular(Port input, Optional<Port> diagonal, boolean upper, String output) {
        var data = shape(input);
        minRank(data, 2, "Triangular extraction requires matrices");
        var names = List.of(input.name());
        if (diagonal.isPresent()) {
            var offset = diagonal.get();
            rank(controlShape(offset, DataType.INT64, false), 0, "Diagonal must be scalar");
            names = List.of(input.name(), offset.name());
        }
        return operation(ValueKind.VALUE_TRILU, names, input, data, output, List.of(upper ? 1L : 0L), List.of());
    }

    /** Inserts a class axis, selecting the off/on pair from a text or complex vector. */
    public static ValueOperation oneHot(Port indices, Port depth, Port values, long axis, String output) {
        var index = oneHotControl(indices);
        var classes = oneHotControl(depth);
        if (classes.isRanked() && classes.rank() != 0) {
            long length = vectorLength(classes);
            require(length < 0 || length == 1, "OneHot depth must contain one value");
        }
        long count = vectorLength(shape(values));
        require(count < 0 || count == 2, "OneHot needs one off and one on value");
        var result = index.isRanked() ? ValueTypes.insertAxis(index, axis(axis, index.rank() + 1), unknown()) : index;
        return operation(ValueKind.VALUE_ONE_HOT, List.of(indices.name(), depth.name(), values.name()), values, result, output, List.of(axis), List.of());
    }

    /** Replaces a window of a text or complex cache, using one optional start per batch. */
    public static ValueOperation updateCache(Port cache, Port update, Optional<Port> starts, long axis, boolean circular, String output) {
        sameElement(cache, update, "Cache update");
        var before = shape(cache);
        var changes = shape(update);
        int rank = before.isRanked() ? before.rank() : changes.isRanked() ? changes.rank() : -1;
        require(axis != 0 && (rank < 0 || axis(axis, rank) != 0), "Cache update cannot write along the batch axis");
        if (rank >= 0) {
            rank(changes, rank, "Cache update rank differs");
            int along = axis(axis, rank);
            for (int i = 0; i < rank; i++) {
                long prior = extent(before, i), added = extent(changes, i);
                require(prior < 0 || added < 0 || (i == along ? added <= prior : added == prior),
                        "Cache and update extents are incompatible");
            }
        }
        var names = List.of(cache.name(), update.name());
        if (starts.isPresent()) {
            var control = starts.get();
            long count = vectorLength(controlShape(control, DataType.INT64, false));
            long batches = extent(before, 0);
            require(count < 0 || batches < 0 || count == batches, "Cache needs one start per batch");
            names = List.of(cache.name(), update.name(), control.name());
        }
        return operation(ValueKind.VALUE_TENSOR_SCATTER, names, cache, before, output, List.of(axis, circular ? 1L : 0L), List.of());
    }

    /** Rebinds a typed update, retaining its policies and inferring shapes at the replacement operands. */
    public static ValueOperation rebind(ValueOperation old, List<Port> inputs, List<String> outputs) {
        require(!inputs.isEmpty() && inputs.size() == old.inputs().size() && outputs.size() == old.outputs().size(), "Update replacement arity differs");
        var data = inputs.getFirst();
        var p = old.integers();
        var name = outputs.getFirst();
        return switch (old.kind()) {
            case VALUE_SPLIT -> switch (p.get(1).intValue()) {
                case 0, 2 -> split(data, p.getFirst(), p.get(1) == SPLIT_COUNT, outputs);
                case 1 -> split(data, inputs.get(1), p.getFirst(), outputs);
                case 3 -> split(data, p.subList(2, p.size()), p.getFirst(), outputs);
                default -> throw new IllegalArgumentException("Invalid split policy");
            };
            case VALUE_PAD -> pad(data, inputs.get(1), selected(p.getFirst(), PAD_VALUE, inputs, 2),
                    selected(p.getFirst(), PAD_AXES, inputs, inputs.size() - 1),
                    PadMode.valueOf(old.text().getFirst().toUpperCase(Locale.ROOT)), name);
            case VALUE_SCATTER_ELEMENTS -> scatterElements(data, inputs.get(1), inputs.get(2), p.getFirst(), reduction(old), name);
            case VALUE_SCATTER_ND -> scatterND(data, inputs.get(1), inputs.get(2), reduction(old), name);
            case VALUE_TRILU -> triangular(data, inputs.size() == 2 ? Optional.of(inputs.getLast()) : Optional.empty(), p.getFirst() == 1, name);
            case VALUE_ONE_HOT -> oneHot(data, inputs.get(1), inputs.get(2), p.getFirst(), name);
            case VALUE_TENSOR_SCATTER -> updateCache(data, inputs.get(1), inputs.size() == 3 ? Optional.of(inputs.getLast()) : Optional.empty(),
                    p.getFirst(), p.get(1) != 0, name);
            default -> throw new IllegalArgumentException("Not a native update: " + old.kind());
        };
    }

    private static Optional<Port> selected(long mask, long flag, List<Port> ports, int index) {
        return (mask & flag) != 0 ? Optional.of(ports.get(index)) : Optional.empty();
    }
    private static ScatterReduction reduction(ValueOperation old) {
        return ScatterReduction.valueOf(old.text().getFirst().toUpperCase(Locale.ROOT));
    }

    private static void elementShapes(Shape data, Shape index, Shape update, long axis) {
        int rank = data.isRanked() ? data.rank() : index.isRanked() ? index.rank() : update.isRanked() ? update.rank() : -1;
        if (rank < 0) return;
        rank(index, rank, "ScatterElements indices rank must match data");
        rank(update, rank, "ScatterElements updates rank must match indices");
        int along = axis(axis, rank);
        for (int i = 0; i < rank; i++) {
            long count = extent(index, i), updateCount = extent(update, i), source = extent(data, i);
            require(count < 0 || updateCount < 0 || count == updateCount, "ScatterElements indices and updates must have the same shape");
            require(i == along || source < 0 || Math.max(count, updateCount) <= source, "ScatterElements indices exceed a non-scatter extent");
        }
    }

    private static void tupleShapes(Shape data, Shape index, Shape update) {
        if (!index.isRanked()) return;
        int leading = index.rank() - 1;
        long tuple = extent(index, leading);
        require(!data.isRanked() || tuple <= data.rank(), "ScatterND tuple exceeds data rank");
        minRank(update, leading, "ScatterND updates must include the indices prefix");
        for (int i = 0; i < leading; i++) equalExtent(index, i, update, i);
        if (tuple >= 0 && data.isRanked()) {
            int first = (int) tuple;
            rank(update, leading + data.rank() - first, "ScatterND updates rank must match its indexed slices");
            for (int i = first; i < data.rank(); i++) equalExtent(data, i, update, leading + i - first);
        }
    }

    private static Shape oneHotControl(Port operand) {
        if (operand.type() instanceof ValueType.Tensor value) {
            var descriptor = value.descriptor();
            var encoded = descriptor.encodedDataType().orElse(null);
            var narrow = descriptor.narrowInteger().orElse(null);
            boolean admitted = encoded != null ? encoded.unsigned() : narrow != null ? narrow.bitWidth() >= 8 : switch (descriptor.dataType()) {
                case INT32, INT64, FLOAT16, FLOAT32, FLOAT64 -> true;
                default -> false;
            };
            if (admitted) return descriptor.shape();
        }
        throw new IllegalArgumentException("OneHot control requires an integer, FLOAT16, FLOAT32 or FLOAT64 tensor");
    }

    private static long vectorLength(Shape shape) {
        rank(shape, 1, "Update control must be a vector");
        return extent(shape, 0);
    }
    private static long extent(Shape shape, int axis) { return shape.isRanked() ? shape.dimension(axis).staticSize().orElse(-1) : -1; }
    private static void equalExtent(Shape left, int i, Shape right, int j) {
        long a = extent(left, i), b = extent(right, j);
        require(a < 0 || b < 0 || a == b, "ScatterND updates do not match their indexed data slices");
    }
    private static void rank(Shape shape, int expected, String error) { require(!shape.isRanked() || shape.rank() == expected, error); }
    private static void minRank(Shape shape, int expected, String error) { require(!shape.isRanked() || shape.rank() >= expected, error); }
    private static ValueOperation operation(ValueKind kind, List<String> names, Port data, Shape shape, String output,
                                            List<Long> integers, List<String> text) {
        return new ValueOperation(kind, names, List.of(new Port(output, ValueTypes.withShape(data.type(), shape))), integers, text);
    }
    private static void require(boolean condition, String error) {
        if (!condition) throw new IllegalArgumentException(error);
    }
}
