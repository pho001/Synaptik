package io.github.pho001.synaptik.stablehlo;

import io.github.pho001.synaptik.tensor.dtype.DataType;
import io.github.pho001.synaptik.tensor.operation.ScatterReduction;
import io.github.pho001.synaptik.tensor.shape.Shape;
import java.util.ArrayList;
import java.util.List;

/** Native movement primitives, including the activity metadata used by checked scans. */
final class NativeIndexing {
    private NativeIndexing() {}

    /** Opaque storage movement must not quiet or canonicalize floating encodings. */
    static MlirContext.Value storage(MlirContext c, MlirContext.Value value) {
        String element = value.elementType();
        if (!element.startsWith("f") && !element.equals("bf16")) return value;
        return c.oneRaw("bitcast_convert", List.of(value), "i" + floatWidth(value.dataType()), value.shape(), "");
    }

    static MlirContext.Value restore(MlirContext c, MlirContext.Value value, MlirContext.Value template) {
        if (value.elementType().equals(template.elementType())) return value;
        return c.oneRaw("bitcast_convert", List.of(value), template.elementType(), value.shape(), "");
    }

    static MlirContext.Value selectStored(MlirContext c, MlirContext.Value predicate,
            MlirContext.Value whenTrue, MlirContext.Value whenFalse) {
        return restore(c, c.select(predicate, storage(c, whenTrue), storage(c, whenFalse)), whenTrue);
    }

    static MlirContext.Value gather(MlirContext c, MlirContext.Value data, MlirContext.Value indices,
            Shape output, List<Integer> offsets, List<Integer> collapsed, List<Integer> map,
            long[] sizes) {
        String dimensions = "#stablehlo.gather<offset_dims = " + offsets
                + ", collapsed_slice_dims = " + collapsed + ", start_index_map = " + map
                + ", index_vector_dim = " + indices.shape().rank() + ">";
        String attributes = "dimension_numbers = " + dimensions + ", slice_sizes = "
                + MlirContext.i64Array(sizes) + ", indices_are_sorted = false";
        MlirContext.Value stored = storage(c, data);
        MlirContext.Value result = restore(c,
                c.oneRaw("gather", List.of(stored, indices), stored.elementType(), output, attributes), data);
        MlirContext.Value mask = c.activityMask(data);
        if (mask != null) mask = c.oneRaw("gather", List.of(mask, indices), "i1", output, attributes);
        MlirContext.Value indexMask = c.activityMask(indices);
        if (indexMask != null) {
            var axes = new ArrayList<Integer>();
            for (int axis = 0; axis < output.rank(); axis++) if (!offsets.contains(axis)) axes.add(axis);
            indexMask = c.broadcast(indexMask, output, axes);
            mask = mask == null ? indexMask : c.binary("and", mask, indexMask);
        }
        if (mask != null) c.recordActivity(result, mask);
        return result;
    }

    static MlirContext.Value gatherFlat(MlirContext c, MlirContext.Value data, MlirContext.Value offsets) {
        return gather(c, data, offsets, offsets.shape(), List.of(), List.of(0), List.of(0), new long[]{1});
    }

    static MlirContext.Value scatterFlat(MlirContext c, MlirContext.Value data, MlirContext.Value indices,
            MlirContext.Value updates, ScatterReduction reduction, boolean unique) {
        return scatterFlat(c, data, indices, updates, reduction, unique, 0);
    }

    /** Extra lanes are real scatter destinations, but are not part of the result. */
    static MlirContext.Value scatterFlat(MlirContext c, MlirContext.Value data, MlirContext.Value indices,
            MlirContext.Value updates, ScatterReduction reduction, boolean unique, long scratch) {
        MlirContext.Value original = data;
        if (reduction == ScatterReduction.NONE) {
            data = storage(c, data);
            updates = storage(c, updates);
        }
        long size = MlirContext.dim(data.shape(), 0);
        if (scratch != 0) {
            var zero = c.convertRaw(c.integer(0), data.elementType());
            data = c.concatenate(List.of(data, c.broadcast(zero, Shape.of(scratch))), 0);
        }
        MlirContext.Value result = c.freshRaw(data.elementType(), data.shape());
        var operands = List.of(data, indices, updates);
        c.line(result.name() + " = \"stablehlo.scatter\"(" + c.names(operands) + ") ({");
        c.indent();
        MlirContext.Value left = c.freshRaw(data.elementType(), Shape.scalar());
        MlirContext.Value right = c.freshRaw(data.elementType(), Shape.scalar());
        c.line("^bb0(" + c.bindings(List.of(left, right)) + "):");
        c.indent();
        c.returnValues(List.of(reduction == ScatterReduction.NONE ? right
                : c.binary(reducer(reduction), left, right)));
        c.dedent();
        c.dedent();
        c.line("}) {scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [], "
                + "inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, "
                + "indices_are_sorted = false, unique_indices = " + unique + "} : "
                + c.types(operands) + " -> " + c.type(result));
        if (scratch != 0) result = c.slice(result, new long[]{0}, new long[]{size}, new long[]{1});
        MlirContext.Value mask = c.activityMask(original);
        if (mask != null) c.recordActivity(result, mask);
        return restore(c, result, original);
    }

    static String reducer(ScatterReduction reduction) {
        return switch (reduction) {
            case ADD -> "add";
            case MUL -> "multiply";
            case MIN -> "minimum";
            case MAX -> "maximum";
            case NONE -> throw new IllegalArgumentException("Replacement has no reducer");
        };
    }

    private static int floatWidth(DataType type) {
        if (!type.isFloating()) throw new IllegalArgumentException("Expected floating storage");
        return type.bitWidth();
    }

    private static MlirContext.Value integer(MlirContext c, long value, DataType type) {
        return c.convert(c.integer(value), type);
    }

    /** Integer comparisons retain subnormals and signed zeros even on DAZ/FTZ devices. */
    static MlirContext.Value orderedFloat(MlirContext c, MlirContext.Value value, ScatterReduction reduction) {
        int width = floatWidth(value.dataType());
        DataType keyType = width == 64 ? DataType.INT64 : DataType.INT32;
        MlirContext.Value bits = c.convert(c.oneRaw("bitcast_convert", List.of(value), "i" + width, value.shape(), ""), keyType);
        long lowerMask = width == 64 ? Long.MAX_VALUE : (1L << (width - 1)) - 1;
        long lastOrdered = value.dataType().floatingOrderedMagnitudeLimit();
        MlirContext.Value magnitude = c.binary("and", bits, integer(c, lowerMask, keyType));
        MlirContext.Value negative = c.binary("shift_right_arithmetic", bits, integer(c, width == 64 ? 63 : 31, keyType));
        MlirContext.Value key = c.binary("xor", bits, c.binary("and", negative, integer(c, lowerMask, keyType)));
        long nanKey = reduction == ScatterReduction.MIN
                ? (width == 64 ? Long.MIN_VALUE : Integer.MIN_VALUE)
                : (width == 64 ? Long.MAX_VALUE : Integer.MAX_VALUE);
        return c.select(c.compare("GT", magnitude, integer(c, lastOrdered, keyType)), integer(c, nanKey, keyType), key);
    }

    static MlirContext.Value representedFloat(MlirContext c, MlirContext.Value key, DataType type) {
        int width = floatWidth(type);
        long lowerMask = width == 64 ? Long.MAX_VALUE : (1L << (width - 1)) - 1;
        MlirContext.Value negative = c.binary("shift_right_arithmetic", key, integer(c, width == 64 ? 63 : 31, key.dataType()));
        MlirContext.Value bits = c.binary("xor", key, c.binary("and", negative, integer(c, lowerMask, key.dataType())));
        return c.oneRaw("bitcast_convert", List.of(c.convertRaw(bits, "i" + width)), MlirContext.elementType(type), key.shape(), "");
    }

    /** Sort payloads and their row activity together. */
    static List<MlirContext.Value> sort(MlirContext c, List<MlirContext.Value> inputs) {
        return sort(c, inputs, 1);
    }

    static List<MlirContext.Value> sort(MlirContext c, List<MlirContext.Value> inputs, int keyCount) {
        var operands = new ArrayList<>(inputs);
        var maskIndices = new ArrayList<Integer>();
        for (MlirContext.Value input : inputs) {
            MlirContext.Value mask = c.activityMask(input);
            maskIndices.add(mask == null ? -1 : operands.size());
            if (mask != null) operands.add(mask);
        }
        var results = new ArrayList<MlirContext.Value>();
        var arguments = new ArrayList<MlirContext.Value>();
        for (MlirContext.Value operand : operands) {
            results.add(c.fresh(operand.descriptor()));
            arguments.add(c.freshRaw(operand.elementType(), Shape.scalar()));
            arguments.add(c.freshRaw(operand.elementType(), Shape.scalar()));
        }
        c.line(c.names(results) + " = \"stablehlo.sort\"(" + c.names(operands) + ") ({");
        c.indent();
        c.line("^bb0(" + c.bindings(arguments) + "):");
        c.indent();
        MlirContext.Value less = c.compare("LT", arguments.get(0), arguments.get(1));
        MlirContext.Value equal = keyCount > 1 ? c.compare("EQ", arguments.get(0), arguments.get(1)) : null;
        for (int key = 1; key < keyCount; key++) {
            MlirContext.Value left = arguments.get(key * 2), right = arguments.get(key * 2 + 1);
            less = c.binary("or", less, c.binary("and", equal, c.compare("LT", left, right)));
            if (key + 1 < keyCount) equal = c.binary("and", equal, c.compare("EQ", left, right));
        }
        c.returnValues(List.of(less));
        c.dedent();
        c.dedent();
        c.line("}) {dimension = 0 : i64, is_stable = true} : " + c.types(operands) + " -> " + c.types(results));
        for (int i = 0; i < inputs.size(); i++) {
            if (maskIndices.get(i) >= 0) c.recordActivity(results.get(i), results.get(maskIndices.get(i)));
        }
        return results.subList(0, inputs.size());
    }
}
